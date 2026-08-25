#!/usr/bin/env python3
"""Оффлайн-демо без камеры: синтетическая рука прогоняется через приложение,
кадры интерфейса сохраняются в output/. Заодно smoke-тест всего пайплайна.

    python tools/demo_render.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import handtrack.app as app_mod                     # noqa: E402
from handtrack.app import Frame, HandTrackerApp     # noqa: E402
from handtrack.config import Config                 # noqa: E402
from handtrack.pose import (L_ELBOW, L_SHOULDER, L_WRIST, NOSE,  # noqa: E402
                            Pose, R_ELBOW, R_SHOULDER, R_WRIST)
from handtrack.tracking import Hand, fingers_up     # noqa: E402

W, H = 1080, 640


def scene() -> np.ndarray:
    """Фон, похожий на комнату: приложение накладывает поверх только оверлеи."""
    rng = np.random.default_rng(7)
    img = np.zeros((H, W, 3), np.uint8)
    for y in range(H):
        img[y, :] = (38 + y // 14, 30 + y // 20, 46 + y // 12)
    for _ in range(70):
        x, y = int(rng.uniform(0, W)), int(rng.uniform(0, H))
        cv2.circle(img, (x, y), int(rng.uniform(20, 70)), (52, 44, 60), -1, cv2.LINE_AA)
    return img


def synth_hand(fingers, center, scale=110.0, rot=0.0, pinch=False,
               handedness="Right") -> Hand:
    base = np.zeros((21, 3), np.float32)
    mcp = {1: (-0.45, 0.28), 5: (-0.3, 0.55), 9: (0.0, 1.0), 13: (0.28, 0.55), 17: (0.52, 0.5)}
    for i, xy in mcp.items():
        base[i] = (*xy, 0)
    chains = {1: (2, 3, 4), 5: (6, 7, 8), 9: (10, 11, 12), 13: (14, 15, 16), 17: (18, 19, 20)}
    for f, m in enumerate([1, 5, 9, 13, 17]):
        up = fingers[f]
        x0, y0 = base[m][0], base[m][1]
        for j, li in enumerate(chains[m], start=1):
            if f == 0:
                base[li] = (x0 + (-0.30 if up else -0.05) * j, y0 + 0.12 * j, 0)
            else:
                base[li] = (x0, y0 + (0.30 if up else -0.12) * j, 0)
    if pinch:
        base[4] = base[8] + np.array([0.03, 0.03, 0], np.float32)
    a = math.radians(rot)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], np.float32)
    pts = base.copy()
    pts[:, :2] = pts[:, :2] @ R.T
    pts[:, :2] = pts[:, :2] * np.array([scale, -scale], np.float32) + np.array(center, np.float32)
    h = Hand(landmarks=pts.astype(np.float32), handedness=handedness, score=0.97)
    h.fingers = fingers_up(h)
    return h


def hand_at_tip(fingers, tip, **kw) -> Hand:
    """Рука, у которой кончик указательного попадает точно в tip."""
    h = synth_hand(fingers, tip, **kw)
    tx, ty = h.index_tip
    h.landmarks[:, 0] += tip[0] - tx
    h.landmarks[:, 1] += tip[1] - ty
    return h


def synth_pose(cx=W * 0.5, cy=H * 0.42, span=210.0, raise_arms=True) -> Pose:
    """Синтетический корпус: плечи, локти, запястья, бёдра."""
    pts = np.zeros((33, 3), np.float32)
    vis = np.zeros(33, np.float32)
    lx, rx = cx + span / 2, cx - span / 2
    dy = -70 if raise_arms else 90
    coords = {
        NOSE: (cx, cy - 120),
        L_SHOULDER: (lx, cy), R_SHOULDER: (rx, cy),
        L_ELBOW: (lx + 95, cy + 95), R_ELBOW: (rx - 95, cy + 95),
        L_WRIST: (lx + 120, cy + 95 + dy), R_WRIST: (rx - 120, cy + 95 + dy),
    }
    for i, (x, y) in coords.items():
        pts[i] = (x, y, 0)
        vis[i] = 1.0
    return Pose(landmarks=pts, visibility=vis, mirrored=True)


def main() -> int:
    cv2.imshow = lambda *a, **k: None
    cv2.namedWindow = lambda *a, **k: None
    cv2.resizeWindow = lambda *a, **k: None
    cv2.destroyAllWindows = lambda *a, **k: None

    cfg = Config.load("config.yaml")
    cfg.set("tracking.threaded", False)
    cfg.set("gestures.debounce_frames", 2)

    class FakeCap:
        flip = True
        def read(self): return True, scene()
        def isOpened(self): return True
        def release(self): pass
        def set(self, *a): pass
        def info(self): return "synthetic"

    app_mod.HandTrackerApp._open_capture = lambda self: FakeCap()
    app = HandTrackerApp(cfg)
    app._fake = []
    app._fake_pose = None
    app.tracker.process = lambda f, t: app._fake
    app.pose_tracker.process = lambda f, t, hands=None: app._fake_pose
    app.pose_tracker.available = True

    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    n = [0]

    def tick(hands, pose=None):
        n[0] += 1
        app._fake = hands
        app._fake_pose = pose
        return app.step(Frame(scene(), n[0] * 33, 1 / 30))

    # 1) указательный палец: скелет, рамка, прицел и след движения
    frame = None
    for i in range(70):
        t = i / 70 * 2.6
        pos = (W * 0.42 + 190 * math.cos(t), H * 0.52 + 130 * math.sin(t))
        frame = tick([hand_at_tip((0, 1, 0, 0, 0), pos)])
    cv2.imwrite(str(out_dir / "demo_1_point.png"), frame)

    # 2) щипок: линия между пальцами и числовое значение
    for i in range(12):
        frame = tick([hand_at_tip((1, 1, 0, 0, 0), (W * 0.45, H * 0.5), pinch=True)])
    cv2.imwrite(str(out_dir / "demo_2_pinch.png"), frame)

    # 3) две руки одновременно, разные жесты
    for i in range(12):
        frame = tick([
            hand_at_tip((0, 1, 1, 0, 0), (W * 0.30, H * 0.45), handedness="Left"),
            hand_at_tip((1, 1, 1, 1, 1), (W * 0.70, H * 0.45), handedness="Right"),
        ])
    cv2.imwrite(str(out_dir / "demo_3_two_hands.png"), frame)

    # 4) журнал событий: перебираем жесты
    for g in ((0, 0, 0, 0, 0), (0, 1, 0, 0, 1), (1, 0, 0, 0, 1), (0, 1, 1, 1, 0)):
        for _ in range(6):
            frame = tick([hand_at_tip(g, (W * 0.5, H * 0.5))])
    for _ in range(4):
        frame = tick([])
    for _ in range(8):
        frame = tick([hand_at_tip((0, 1, 0, 0, 0), (W * 0.55, H * 0.55))])
    cv2.imwrite(str(out_dir / "demo_4_events.png"), frame)

    # 5) корпус: плечи, ключицы, локти + кисти на запястьях
    body = synth_pose()
    lw = (float(body.landmarks[L_WRIST][0]), float(body.landmarks[L_WRIST][1]))
    rw = (float(body.landmarks[R_WRIST][0]), float(body.landmarks[R_WRIST][1]))
    for _ in range(10):
        frame = tick([hand_at_tip((1, 1, 1, 1, 1), lw, scale=70),
                      hand_at_tip((0, 1, 0, 0, 0), rw, scale=70, handedness="Left")],
                     pose=body)
    cv2.imwrite(str(out_dir / "demo_5_pose.png"), frame)

    # 6) справка
    app.show_help = True
    frame = tick([hand_at_tip((0, 1, 0, 0, 0), (W * 0.8, H * 0.8))])
    cv2.imwrite(str(out_dir / "demo_6_help.png"), frame)
    app.show_help = False

    app.save_snapshot()
    print(f"кадров: {n[0]}, событий: {app.events.total}")
    print("демо-кадры:", ", ".join(sorted(p.name for p in out_dir.glob("demo_*.png"))))
    app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
