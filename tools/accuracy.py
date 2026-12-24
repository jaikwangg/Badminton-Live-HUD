"""Shot and rally accuracy against a labelled clip.

record: run the whole system on a clip once and save every worker message (players,
shuttle, audio) to JSONL.
score: replay that JSONL through FusionState offline and score shots and rallies against
a truth file such as prototype/doubles-v2/data/events.json. Fusion tuning can then be
re-scored in seconds without re-running the models.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import time
from bisect import bisect_left
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import ROOT, System, _merge, build_config  # noqa: E402

TAPPED = ("players", "shuttle", "audio")
SHOT_TOL_S = 0.3
RALLY_TOL_S = 1.0


async def _tap(config: dict[str, Any], out: Path, seconds: float, frames: int) -> int:
    import zmq
    import zmq.asyncio

    from hud.config import AppConfig, BusConfig, endpoint

    bus = config.get("bus") or {}
    app_config = AppConfig(bus=BusConfig(**bus))
    context = zmq.asyncio.Context.instance()
    poller = zmq.asyncio.Poller()
    sockets = []
    for name in TAPPED:
        socket = context.socket(zmq.SUB)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.SUBSCRIBE, b"")
        socket.connect(endpoint(app_config, name))
        poller.register(socket, zmq.POLLIN)
        sockets.append(socket)
    count = 0
    end = time.monotonic() + seconds
    with out.open("w", encoding="utf-8") as stream:
        while time.monotonic() < end:
            for socket, _ in await poller.poll(timeout=200):
                payload = (await socket.recv()).decode("utf-8").strip()
                # Capture reopens a non-looping file at its end; stop before the second pass.
                if json.loads(payload).get("frame_id", 0) > frames:
                    end = 0.0
                    break
                stream.write(payload + "\n")
                count += 1
    for socket in sockets:
        socket.close()
    return count


def record(args: argparse.Namespace) -> None:
    import cv2

    capture = cv2.VideoCapture(str(args.replay))
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frames / max(capture.get(cv2.CAP_PROP_FPS), 1e-9)
    capture.release()
    config = build_config(args.replay.resolve(), args.config, loop=False)
    system = System(config)
    system.start()
    try:
        # Models take a few seconds to load; the clip starts with capture, so tap at once.
        count = asyncio.run(_tap(config, args.out, duration + args.warmup_s, frames))
    finally:
        system.stop()
    print(f"recorded {count} messages over {duration:.1f} s of clip to {args.out}")


def _clip_time(frames: list[tuple[int, int]], fps: float, ts: int) -> float:
    """Clip seconds of a capture ts, from the nearest (ts, frame_id) the players worker saw."""
    index = min(bisect_left(frames, (ts, -1)), len(frames) - 1)
    if index > 0 and ts - frames[index - 1][0] < frames[index][0] - ts:
        index -= 1
    frame_ts, frame_id = frames[index]
    return (frame_id - 1) / fps + (ts - frame_ts) / 1e9


def replay(run: Path, fusion: dict[str, Any], corners: list[list[float]], players: list[dict]):
    from hud.fusion.state import FusionState

    lines = run.read_text(encoding="utf-8").splitlines()
    with tempfile.TemporaryDirectory() as tmp:
        state = FusionState(Path(tmp) / "court_calib.json", fusion=fusion)
        state.calibrate(corners)
        state.set_players(players, mode="doubles" if len(players) == 4 else "singles")
        frames: list[tuple[int, int]] = []
        events: list[dict[str, Any]] = []
        for line in lines:
            message = json.loads(line)
            if message.get("type") == "players":
                frames.append((int(message["ts"]), int(message["frame_id"])))
            state.ingest(line)
            snapshot = state.snapshot()
            sides = {p["id"]: p["side"] for p in snapshot["players"]}
            for event in snapshot["events"]:
                event["side_of_by"] = sides.get(event["data"].get("by"))
                events.append(event)
    frames.sort()
    return events, frames


def _match(ours: list[float], truth: list[float], tol: float) -> list[tuple[int, int]]:
    """One-to-one pairs (our index, truth index), closest first, within tol."""
    pairs = sorted(
        (abs(o - t), i, j)
        for i, o in enumerate(ours)
        for j, t in enumerate(truth)
        if abs(o - t) <= tol
    )
    used_o, used_t, out = set(), set(), []
    for _, i, j in pairs:
        if i not in used_o and j not in used_t:
            used_o.add(i)
            used_t.add(j)
            out.append((i, j))
    return out


def score_events(
    events: list[dict[str, Any]], frames: list[tuple[int, int]], truth: dict[str, Any], fps: float
) -> dict[str, Any]:
    shots: dict[int, dict[str, Any]] = {}
    starts, ends = [], []
    for event in events:
        if event["kind"] == "shot":
            shots.pop(event["data"].get("replaces_ts"), None)
            shots[event["ts"]] = event
        elif event["kind"] == "rally_start":
            starts.append(_clip_time(frames, fps, event["ts"]))
        elif event["kind"] == "rally_end":
            ends.append(_clip_time(frames, fps, event["ts"]))
    ours = sorted((_clip_time(frames, fps, ts), e["side_of_by"]) for ts, e in shots.items())
    true_shots = sorted((s["t"], s["side"]) for r in truth["rallies"] for s in r["shots"])
    pairs = _match([t for t, _ in ours], [t for t, _ in true_shots], SHOT_TOL_S)
    side_ok = sum(ours[i][1] == true_shots[j][1] for i, j in pairs)
    rallies = [(r["start"], r["end"]) for r in truth["rallies"]]
    ours_r = list(zip(starts, ends, strict=False))
    start_pairs = _match(starts, [s for s, _ in rallies], RALLY_TOL_S)
    end_pairs = _match(ends, [e for _, e in rallies], RALLY_TOL_S)
    both = {i for i, _ in start_pairs} & {i for i, _ in end_pairs}
    both = {i for i in both if dict(start_pairs)[i] == dict(end_pairs).get(i)}
    return {
        "shots_ours": len(ours),
        "shots_truth": len(true_shots),
        "matched": len(pairs),
        "recall": len(pairs) / len(true_shots) if true_shots else None,
        "precision": len(pairs) / len(ours) if ours else None,
        "side_correct": side_ok,
        "rallies_ours": len(ours_r),
        "rallies_truth": len(rallies),
        "rally_start_ok": len(start_pairs),
        "rally_end_ok": len(end_pairs),
        "rally_both_ok": len(both),
    }


def score(args: argparse.Namespace) -> None:
    with (ROOT / "config" / "default.yaml").open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    for path in args.config or []:
        with path.open(encoding="utf-8") as stream:
            config = _merge(config, yaml.safe_load(stream) or {})
    setup = json.loads(args.setup.read_text(encoding="utf-8"))
    truth = json.loads(args.truth.read_text(encoding="utf-8"))
    events, frames = replay(
        args.run, config.get("fusion", {}), setup["corners_px"], setup["players"]
    )
    result = score_events(events, frames, truth, args.fps)
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("record", help="Run the system on a clip and save worker messages")
    rec.add_argument("--replay", required=True, type=Path)
    rec.add_argument("--config", type=Path, help="YAML merged over config/default.yaml")
    rec.add_argument("--out", required=True, type=Path)
    rec.add_argument("--warmup-s", type=float, default=15.0, help="Extra tap time for startup")
    sc = sub.add_parser("score", help="Replay a recording through FusionState and score it")
    sc.add_argument("--run", required=True, type=Path)
    sc.add_argument("--truth", required=True, type=Path)
    sc.add_argument("--setup", required=True, type=Path, help="JSON: corners_px and players")
    sc.add_argument("--config", type=Path, action="append", help="YAML merged in order")
    sc.add_argument("--fps", type=float, default=30.0, help="Clip fps (frame_id -> seconds)")
    args = parser.parse_args()
    record(args) if args.command == "record" else score(args)


if __name__ == "__main__":
    main()
