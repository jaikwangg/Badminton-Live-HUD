from __future__ import annotations

import json
from collections.abc import Sequence

import numpy as np
import pytest

from hud.bus.messages import Frame
from hud.models.shuttle import ResizedFrame
from hud.workers import shuttle as shuttle_worker
from hud.workers.shuttle import ShuttleWorker


class NullTracker:
    seq_len = 8
    width = 2
    height = 2

    def warmup(self) -> None:
        pass

    def infer(
        self, frames: Sequence[ResizedFrame], background: np.ndarray
    ) -> tuple[bool, list[float] | None, float | None]:
        return False, None, None

    def infer_at(
        self, frames: Sequence[ResizedFrame], background: np.ndarray, indices: Sequence[int]
    ) -> list[tuple[bool, list[float] | None, float | None]]:
        return [self.infer(frames, background)] * len(indices)


class NullPublisher:
    def send(self, message: str) -> None:
        pass

    def close(self) -> None:
        pass


def test_heartbeat_is_printed_for_supervisor(capsys) -> None:
    worker = ShuttleWorker(NullTracker(), NullPublisher())
    worker.process(Frame(1, 1000, 4, 2, bytes(4 * 2 * 3)))
    line = capsys.readouterr().out.strip()
    assert json.loads(line)["worker"] == "shuttle"


def test_heartbeat_fps_is_the_rate_since_the_last_heartbeat(monkeypatch, capsys) -> None:
    clock = [100.0]
    monkeypatch.setattr(shuttle_worker.time, "monotonic", lambda: clock[0])
    worker = ShuttleWorker(NullTracker(), NullPublisher())
    clock[0], worker.processed = 110.0, 1  # 10 s of model load before the first frame
    worker._heartbeat()
    clock[0], worker.processed = 111.0, 61  # then 60 frames in one second
    worker._heartbeat()
    beats = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert beats[-1]["fps"] == pytest.approx(60.0)
