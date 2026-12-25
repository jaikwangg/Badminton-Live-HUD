"""Read newest frames, track players, and publish contract v1 messages."""

from __future__ import annotations

import sys
import time
from threading import Event
from typing import Any, Protocol

import numpy as np

from hud.bus.messages import HeartbeatMessage, PlayersMessage
from hud.bus.shm_ring import SharedFrameRing
from hud.config import AppConfig, endpoint, load_config
from hud.models.detector import Det, Detector, create_detector
from hud.models.detector_app import chest_appearance

LEFT_ANKLE, RIGHT_ANKLE = 15, 16  # COCO-17 keypoint indices
# ponytail: fixed constants, not config; move to models.players (T01 owns config) to tune.
ERROR_LOG_INTERVAL_S = 5.0  # at most one skipped-frame log line per interval
MAX_FAILING_S = 5.0  # errors on every frame for longer than this exit so the supervisor restarts us


class Publisher(Protocol):
    def send(self, message: str) -> None: ...


class ZmqPublisher:
    def __init__(self, endpoint: str) -> None:
        try:
            import zmq
        except ImportError as exc:
            raise RuntimeError("Install pyzmq to publish worker messages") from exc
        self._context = zmq.Context.instance()
        self._socket = self._context.socket(zmq.PUB)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.setsockopt(zmq.SNDHWM, 4)
        self._socket.bind(endpoint)

    def send(self, message: str) -> None:
        self._socket.send_string(message)

    def close(self) -> None:
        self._socket.close(linger=0)


class PlayersWorker:
    def __init__(
        self,
        detector: Detector,
        publisher: Publisher,
        *,
        roi: list[float] | None = None,
        ankle_confidence: float | None = None,
        app: dict[str, Any] | None = None,
    ) -> None:
        self.detector = detector
        self.publisher = publisher
        self.roi = roi
        # None: always use the bbox bottom-centre (detect-only model).
        self.ankle_confidence = ankle_confidence
        if app is not None and app.get("method") != "chest_color":
            raise ValueError(f"Unsupported players app method: {app.get('method')}")
        self.app = app
        self._last_heartbeat = 0.0
        self._processed = 0
        self._window_start = time.monotonic()
        self._last_proc_ms: float | None = None
        self._last_ts = 0
        self._failing_since: float | None = None
        self._last_error_log = float("-inf")

    def _heartbeat(self) -> None:
        now = time.monotonic()
        message = HeartbeatMessage(
            worker="players",
            ts=self._last_ts,
            # Rate since the previous heartbeat: an average since start counts model load and
            # the wait for the first frame, and reads ~27 fps while 34.5 frames/s go out.
            fps=self._processed / max(now - self._window_start, 1e-9),
            proc_ms=self._last_proc_ms,
        ).to_json()
        self.publisher.send(message)
        # The supervisor watches heartbeat lines on this worker's stdout.
        print(message, flush=True)
        self._last_heartbeat = now
        self._processed = 0
        self._window_start = now

    def _inside_roi(self, x: float, y: float, width: int, height: int) -> bool:
        if self.roi is None:
            return True
        left, top, right, bottom = self.roi
        return left * width <= x <= right * width and top * height <= y <= bottom * height

    def _foot(self, detection: Det) -> tuple[float, float]:
        # Ankle joints sit above the sole: ~16 px for far players (~2 m on court), so the
        # bbox bottom is the ground contact. Ankles only refine x (and y when the bbox is
        # clipped above them, i.e. the ankles lie below its bottom edge).
        x1, _, x2, y2 = detection.bbox
        if self.ankle_confidence is not None and detection.keypoints is not None:
            ankles = [
                row
                for row in detection.keypoints[LEFT_ANKLE : RIGHT_ANKLE + 1]
                if len(row) > 2 and row[2] >= self.ankle_confidence
            ]
            if ankles:
                return (
                    sum(row[0] for row in ankles) / len(ankles),
                    max(y2, sum(row[1] for row in ankles) / len(ankles)),
                )
        return (x1 + x2) / 2.0, y2

    def process(self, frame_id: int, ts: int, width: int, height: int, image: bytes) -> None:
        started_ns = time.perf_counter_ns()
        image_array = np.frombuffer(image, dtype=np.uint8).reshape(height, width, 3)
        detections = self.detector.infer(image_array)
        players: list[dict[str, Any]] = []
        for detection in detections:
            foot_x, foot_y = self._foot(detection)
            if not self._inside_roi(foot_x, foot_y, width, height):
                continue
            if detection.track_id is None:
                continue
            players.append(
                {
                    "track_id": detection.track_id,
                    "bbox": detection.bbox,
                    "foot_px": [foot_x, foot_y],
                    "conf": detection.conf,
                    "app": chest_appearance(image_array, detection.bbox, self.app)
                    if self.app is not None
                    else None,
                }
            )
        self.publisher.send(PlayersMessage(frame_id=frame_id, ts=ts, players=players).to_json())
        self._processed += 1
        self._last_ts = ts
        self._last_proc_ms = (time.perf_counter_ns() - started_ns) / 1_000_000
        now = time.monotonic()
        if now - self._last_heartbeat >= 1.0:
            self._heartbeat()

    def process_or_skip(
        self, frame_id: int, ts: int, width: int, height: int, image: bytes
    ) -> None:
        """Skip a frame that fails (e.g. a bad bus read); re-raise once failures persist."""
        try:
            self.process(frame_id, ts, width, height, image)
        except Exception as exc:
            now = time.monotonic()
            if self._failing_since is None:
                self._failing_since = now
            if now - self._failing_since > MAX_FAILING_S:
                raise
            if now - self._last_error_log >= ERROR_LOG_INTERVAL_S:
                print(f"players: skipped frame {frame_id}: {exc!r}", file=sys.stderr, flush=True)
                self._last_error_log = now
            if now - self._last_heartbeat >= 1.0:
                self._heartbeat()
        else:
            self._failing_since = None


def run(config: AppConfig) -> None:
    model_config = config.models["players"]
    detector = create_detector(model_config)
    publisher = ZmqPublisher(endpoint(config, "players"))
    bus = SharedFrameRing(
        config.bus.name,
        config.source.width,
        config.source.height,
        config.bus.slots,
        create=False,
    )
    worker = PlayersWorker(
        detector,
        publisher,
        roi=model_config.get("roi"),
        # ponytail: reuses the detection threshold for ankles; add a separate
        # models.players key (T01 owns config) if they need different values.
        ankle_confidence=float(model_config["confidence"]),
        app=model_config.get("app"),
    )
    try:
        idle_wait = Event()
        last_frame_id = 0
        while True:
            frame = bus.read_latest()
            if frame is None or frame.frame_id <= last_frame_id:
                if time.monotonic() - worker._last_heartbeat >= 1.0:
                    worker._heartbeat()
                idle_wait.wait(0.001)
                continue
            last_frame_id = frame.frame_id
            worker.process_or_skip(frame.frame_id, frame.ts, frame.width, frame.height, frame.image)
    finally:
        bus.close()
        publisher.close()


def main() -> None:
    run(load_config())


if __name__ == "__main__":
    main()
