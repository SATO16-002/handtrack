#!/usr/bin/env python3
"""Замер производительности: сквозной шаг + отдельные операции.

    python tools/bench.py
    python tools/bench.py --res 640x480
"""
from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

cv2.imshow = lambda *a, **k: None
cv2.namedWindow = lambda *a, **k: None
cv2.resizeWindow = lambda *a, **k: None
cv2.destroyAllWindows = lambda *a, **k: None

import handtrack.app as am                        # noqa: E402
from handtrack.app import Frame, HandTrackerApp   # noqa: E402
from handtrack.config import Config               # noqa: E402
from handtrack.tracking import HandTracker        # noqa: E402
from demo_render import hand_at_tip, synth_pose   # noqa: E402


def timeit(fn, n=30, warmup=3):
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n * 1000.0


def bench_pipeline(W: int, H: int, hands_n: int, frames: int, real: bool,
                   label: str, with_pose: bool = False) -> None:
    scene = np.zeros((H, W, 3), np.uint8)
    rng = np.random.default_rng(0)
    for _ in range(120):
        x, y = int(rng.uniform(0, W)), int(rng.uniform(0, H))
        cv2.rectangle(scene, (x, y), (x + 14, y + 14),
                      tuple(int(v) for v in rng.integers(60, 240, 3)), -1)

    cfg = Config.load("config.yaml")
    cfg.set("tracking.threaded", True)
    cfg.set("gestures.debounce_frames", 2)
    cfg.set("pose.enabled", with_pose)

    class FakeCap:
        flip = True
        def read(self): return True, scene.copy()
        def isOpened(self): return True
        def release(self): pass
        def set(self, *a): pass
        def info(self): return "bench"

    am.HandTrackerApp._open_capture = lambda self: FakeCap()
    app = HandTrackerApp(cfg)
    pose_obj = synth_pose(W * 0.5, H * 0.4) if with_pose else None
    if not real:
        app._fake = []
        app.tracker.process = lambda f, t: app._fake
        app.pose_tracker.process = lambda f, t, hands=None: pose_obj

    times = []
    for i in range(frames):
        t = i / 25
        if not real:
            hs = [hand_at_tip((0, 1, 0, 0, 0),
                              (W * 0.5 + W * 0.3 * math.cos(t), H * 0.5 + H * 0.3 * math.sin(t * 1.3)))]
            if hands_n == 2:
                hs.append(hand_at_tip((1, 1, 1, 1, 1), (W * 0.25, H * 0.4), handedness="Left"))
            app._fake = hs
        t0 = time.perf_counter()
        app.step(Frame(scene.copy(), i * 33, 1 / 30))
        times.append((time.perf_counter() - t0) * 1000)

    app.close()
    warm = times[5:]
    avg = statistics.mean(warm)
    p95 = sorted(warm)[int(len(warm) * 0.95)]
    print(f"{label:34s} avg {avg:6.2f} ms ({1000/avg:6.1f} fps)  p95 {p95:6.2f} ms")


def main() -> int:
    from handtrack import _rust
    print(f"числовой backend: {_rust.native_info()}")
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="1280x720")
    ap.add_argument("--frames", type=int, default=90)
    args = ap.parse_args()
    W, H = (int(v) for v in args.res.split("x"))

    print(f"=== сквозной шаг, {W}x{H} ===")
    bench_pipeline(W, H, 0, args.frames, False, "нет рук")
    bench_pipeline(W, H, 1, args.frames, False, "1 рука")
    bench_pipeline(W, H, 2, args.frames, False, "2 руки")
    bench_pipeline(W, H, 1, args.frames, True, "реальная детекция кистей")
    bench_pipeline(W, H, 1, args.frames, False, "1 рука + корпус", with_pose=True)
    bench_pipeline(W, H, 2, args.frames, False, "2 руки + корпус", with_pose=True)

    print(f"\n=== отдельные операции, {W}x{H} ===")
    from handtrack import ui
    frame = np.random.randint(0, 255, (H, W, 3), np.uint8)
    hand = hand_at_tip((0, 1, 0, 0, 0), (W * 0.5, H * 0.5))
    print(f"draw_landmarks:  {timeit(lambda: ui.draw_landmarks(frame.copy(), [hand])):6.2f} ms")
    print(f"draw_pose:       {timeit(lambda: ui.draw_pose(frame.copy(), synth_pose(W*0.5, H*0.4))):6.2f} ms")
    print(f"draw_hud:        {timeit(lambda: ui.draw_hud(frame.copy(), hands_count=1, gesture='point', fps=30, detect_ms=20, frame_ms=5)):6.2f} ms")
    print(f"draw_telemetry:  {timeit(lambda: ui.draw_telemetry(frame.copy(), hands=[hand], gestures={'Right': 'point'}, events=[], total=0)):6.2f} ms")

    img = cv2.imread(str(ROOT / "tests/fixtures/hand_point.jpg"))
    img = cv2.resize(img, (W, H))
    cfg = Config.load("config.yaml")
    cfg.set("tracking.threaded", False)
    tr = HandTracker(cfg)
    i = [0]

    def det():
        i[0] += 1
        return tr.process(img, i[0] * 33)

    print(f"detect:          {timeit(det, 15):6.2f} ms")
    tr.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
