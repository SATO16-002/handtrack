"""Тесты Hand Tracker: фильтры, жесты, трекинг, приложение, UI.

Всё проверяется без камеры — на синтетических landmark'ах и сгенерированных
кадрах, поэтому прогон воспроизводим и быстрый.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from handtrack import ui                                      # noqa: E402
from handtrack.app import EventLog, Frame                     # noqa: E402
from handtrack.config import Config                           # noqa: E402
from handtrack.filters import OneEuroFilter, PointSmoother    # noqa: E402
from handtrack.gestures import (GESTURE_LABELS, Gesture,      # noqa: E402
                                GestureRecognizer, GestureState)
from handtrack.pose import (ARMS, BONES, L_ELBOW, L_SHOULDER,   # noqa: E402
                            L_WRIST, NOSE, Pose, PoseSmoother, PoseTracker,
                            R_ELBOW, R_SHOULDER, R_WRIST, TRACKED)
from handtrack.tracking import Hand, fingers_up               # noqa: E402


# ---------- helpers ----------

def make_hand(fingers=(0, 1, 0, 0, 0), rotation_deg=0.0, center=(300.0, 300.0),
              scale=100.0, pinch=False, handedness="Right") -> Hand:
    """Синтетическая рука: строим landmark'и по заданным поднятым пальцам."""
    base = np.zeros((21, 3), dtype=np.float32)
    mcp_x = {1: -0.45, 5: -0.3, 9: 0.0, 13: 0.28, 17: 0.52}
    for idx, x in mcp_x.items():
        base[idx] = (x, 0.55 if idx != 1 else 0.28, 0)
    base[9] = (0.0, 1.0, 0)

    chains = {1: (2, 3, 4), 5: (6, 7, 8), 9: (10, 11, 12), 13: (14, 15, 16), 17: (18, 19, 20)}
    for f, mcp in enumerate([1, 5, 9, 13, 17]):
        up = fingers[f]
        x0, y0 = base[mcp][0], base[mcp][1]
        for j, li in enumerate(chains[mcp], start=1):
            if f == 0:
                base[li] = (x0 + (-0.30 if up else -0.05) * j, y0 + 0.12 * j, 0)
            else:
                base[li] = (x0, y0 + (0.30 if up else -0.12) * j, 0)

    if pinch:
        base[4] = base[8] + np.array([0.02, 0.02, 0.0], dtype=np.float32)

    a = math.radians(rotation_deg)
    rot = np.array([[math.cos(a), -math.sin(a)],
                    [math.sin(a), math.cos(a)]], dtype=np.float32)
    pts = base.copy()
    pts[:, :2] = pts[:, :2] @ rot.T
    pts[:, :2] = pts[:, :2] * np.array([scale, -scale], np.float32) + np.array(center, np.float32)
    h = Hand(landmarks=pts.astype(np.float32), handedness=handedness, score=0.95)
    h.fingers = fingers_up(h)
    return h


class _StubPose:
    """Заглушка трекера позы: не грузит модель."""

    def __init__(self):
        self.pose = None
        self.detect_ms = 0.0
        self.min_visibility = 0.6
        self.available = True
        self.error = ""

    def process(self, frame, ts, hands=None):
        return self.pose

    def close(self):
        pass


class _StubTracker:
    """Заглушка вместо MediaPipe: тесты логики не должны грузить модель."""

    def __init__(self):
        self.hands = []
        self.detect_ms = 0.0
        self.detect_every_n = 1

    def process(self, frame, ts):
        return self.hands

    def close(self):
        pass


def make_app(tmp_path, **overrides):
    import handtrack.app as am
    from handtrack.app import HandTrackerApp
    W, H = 640, 480
    scene = np.zeros((H, W, 3), np.uint8)

    class FakeCap:
        flip = True
        def read(self): return True, scene.copy()
        def isOpened(self): return True
        def release(self): pass
        def set(self, *a): pass
        def info(self): return "stub"

    cfg = Config.load()
    cfg.set("tracking.threaded", False)
    cfg.set("gestures.debounce_frames", 1)
    cfg.set("output.dir", str(tmp_path))
    for k, v in overrides.items():
        cfg.set(k, v)

    orig_cap, orig_tr = am.HandTrackerApp._open_capture, am.HandTracker
    orig_pose = am.PoseTracker
    am.HandTrackerApp._open_capture = lambda self: FakeCap()
    am.HandTracker = lambda cfg: _StubTracker()
    am.PoseTracker = lambda cfg: _StubPose()
    try:
        app = HandTrackerApp(cfg)
    finally:
        am.HandTrackerApp._open_capture = orig_cap
        am.HandTracker = orig_tr
        am.PoseTracker = orig_pose
    app._fake = []
    app._fake_pose = None
    app.tracker.process = lambda f, t: app._fake
    app.pose_tracker.process = lambda f, t, hands=None: app._fake_pose
    return app


def make_pose(shoulder_y=(200, 200), elbow=(None, None), visible=True) -> Pose:
    """Синтетический корпус для тестов."""
    pts = np.zeros((33, 3), np.float32)
    vis = np.zeros(33, np.float32)
    coords = {
        NOSE: (320, 80),
        L_SHOULDER: (400, shoulder_y[0]), R_SHOULDER: (240, shoulder_y[1]),
        L_ELBOW: elbow[0] or (450, 300), R_ELBOW: elbow[1] or (190, 300),
        L_WRIST: (470, 400), R_WRIST: (170, 400),
    }
    for i, (x, y) in coords.items():
        pts[i] = (x, y, 0)
        vis[i] = 1.0 if visible else 0.1
    return Pose(landmarks=pts, visibility=vis, mirrored=True)


def run(app, hands, n=3, pose=None):
    for i in range(n):
        app._fake = hands
        app._fake_pose = pose
        app.step(Frame(np.zeros((app.h, app.w, 3), np.uint8), i * 33, 1 / 30))


# ---------- фильтры ----------

def test_one_euro_smooths_noise():
    f = OneEuroFilter(min_cutoff=0.8, beta=0.0)
    rng = np.random.default_rng(0)
    noisy = [100.0 + rng.normal(0, 5) for _ in range(120)]
    out = [f(v, dt=1 / 30) for v in noisy]
    assert np.std(out[40:]) < np.std(noisy[40:]) * 0.6


def test_smoother_detects_teleport():
    s = PointSmoother(max_jump=100)
    s(100, 100, 1 / 30)
    _, _, jumped = s(105, 103, 1 / 30)
    assert not jumped
    _, _, jumped = s(600, 400, 1 / 30)
    assert jumped


def test_smoother_reduces_jitter():
    s = PointSmoother(use_one_euro=True)
    rng = np.random.default_rng(1)
    pts = [(200 + rng.normal(0, 3), 200 + rng.normal(0, 3)) for _ in range(80)]
    sm = [s(x, y, 1 / 30)[:2] for x, y in pts]
    raw_d = np.mean([math.dist(pts[i], pts[i - 1]) for i in range(1, len(pts))])
    sm_d = np.mean([math.dist(sm[i], sm[i - 1]) for i in range(1, len(sm))])
    assert sm_d < raw_d * 0.8


# ---------- распознавание ----------

def test_fingers_up_basic():
    assert fingers_up(make_hand((0, 1, 0, 0, 0)))[1] == 1
    assert fingers_up(make_hand((0, 1, 1, 0, 0)))[2] == 1
    assert fingers_up(make_hand((0, 0, 0, 0, 0)))[1:] == [0, 0, 0, 0]


@pytest.mark.parametrize("angle", [-70, -35, 0, 35, 70])
def test_gesture_invariant_to_rotation(angle):
    """Нормализация landmarks: жест не зависит от наклона кисти."""
    h = make_hand((0, 1, 0, 0, 0), rotation_deg=angle)
    assert h.fingers[1] == 1, f"указательный не распознан при наклоне {angle}"
    assert h.fingers[2] == 0


def test_normalized_features_are_scale_invariant():
    a = make_hand((0, 1, 0, 0, 0), scale=80, center=(100, 100)).normalized()
    b = make_hand((0, 1, 0, 0, 0), scale=220, center=(700, 500)).normalized()
    assert np.allclose(a, b, atol=1e-4)


def test_debounce_blocks_flicker():
    st = GestureState(debounce=5)
    for _ in range(10):
        st.update(Gesture.POINT)
    assert st.current is Gesture.POINT
    st.update(Gesture.THREE)
    st.update(Gesture.POINT)
    assert st.current is Gesture.POINT


def test_debounce_accepts_held_gesture():
    st = GestureState(debounce=3)
    for _ in range(6):
        st.update(Gesture.TWO)
    assert st.current is Gesture.TWO
    assert st.held_frames > 0


def test_pinch_hysteresis():
    cfg = Config.load()
    cfg.set("gestures.use_ml", False)
    r = GestureRecognizer(cfg)
    assert r.is_pinching(make_hand((1, 1, 0, 0, 0), pinch=True), "main")
    assert not r.is_pinching(make_hand((1, 1, 0, 0, 0)), "main")


@pytest.mark.parametrize("fingers,expected", [
    ((0, 1, 0, 0, 0), Gesture.POINT),
    ((0, 1, 1, 0, 0), Gesture.TWO),
    ((0, 1, 1, 1, 0), Gesture.THREE),
    ((1, 1, 1, 1, 1), Gesture.OPEN),
    ((0, 0, 0, 0, 0), Gesture.FIST),
    ((0, 1, 0, 0, 1), Gesture.HORNS),
    ((1, 0, 0, 0, 1), Gesture.SHAKA),
])
def test_gesture_table(fingers, expected):
    cfg = Config.load()
    cfg.set("gestures.use_ml", False)
    cfg.set("gestures.debounce_frames", 1)
    r = GestureRecognizer(cfg)
    hand = make_hand(fingers)
    g = None
    for _ in range(4):
        g = r.update(hand, key="t")
    assert g is expected


def test_every_gesture_has_russian_label():
    for g in Gesture:
        label = GESTURE_LABELS[g.value]
        assert any("а" <= c <= "я" for c in label.lower()), f"{g.value}: {label}"


# ---------- приложение: только отслеживание ----------

def test_app_has_no_drawing_api(tmp_path):
    """Ключевое требование: рисования в приложении не осталось."""
    app = make_app(tmp_path)
    for attr in ("canvas", "builder", "state", "compositor", "palette", "menu", "ar"):
        assert not hasattr(app, attr), f"остался объект рисования: {attr}"
    app.close()


def test_no_drawing_modules_left():
    """Модули холста, инструментов и AR удалены из пакета."""
    pkg = ROOT / "handtrack"
    for name in ("canvas.py", "tools.py", "ar.py"):
        assert not (pkg / name).exists(), f"{name} должен быть удалён"
    src = "\n".join(p.read_text() for p in pkg.glob("*.py"))
    for bad in ("Stroke", "RadialMenu", "ToolState", "ARStabilizer", "alpha_over"):
        assert bad not in src, f"в коде осталась ссылка на {bad}"


def test_no_radial_menu_on_fist(tmp_path):
    """Кулак больше не открывает меню — просто распознаётся как жест."""
    app = make_app(tmp_path)
    run(app, [make_hand((0, 0, 0, 0, 0), center=(320, 300), scale=60)], 20)
    assert app.gesture_map.get("Right") == "fist"
    assert not hasattr(app, "menu")
    app.close()


def test_frame_is_not_modified_by_drawing(tmp_path):
    """Оверлеи рисуются, но никакого «холста» поверх кадра нет: если
    выключить всю визуализацию, кадр остаётся нетронутым."""
    app = make_app(tmp_path, **{"ui.show_landmarks": False,
                                "ui.show_hud": False, "ui.show_telemetry": False})
    src = np.full((app.h, app.w, 3), 77, np.uint8)
    app._fake = [make_hand((0, 1, 0, 0, 0), center=(320, 300), scale=60)]
    out = app.step(Frame(src.copy(), 0, 1 / 30))
    assert np.array_equal(out, src), "без оверлеев кадр не должен меняться"
    app.close()


def test_app_tracks_gestures_and_logs(tmp_path):
    app = make_app(tmp_path)
    run(app, [make_hand((0, 1, 0, 0, 0), center=(320, 300), scale=60)], 4)
    run(app, [make_hand((0, 1, 1, 0, 0), center=(320, 300), scale=60)], 4)
    assert app.hands_seen == 1
    assert app.gesture_map["Right"] == "two"
    texts = " ".join(t for _, _, t in app.events.items)
    assert "рука обнаружена" in texts
    assert "указательный" in texts and "два пальца" in texts
    app.close()


def test_app_logs_hand_lost(tmp_path):
    app = make_app(tmp_path)
    run(app, [make_hand((0, 1, 0, 0, 0), center=(320, 300), scale=60)], 3)
    run(app, [], 3)
    kinds = [k for _, k, _ in app.events.items]
    assert "lost" in kinds
    assert app.hands_seen == 0
    app.close()


def test_app_tracks_two_hands_independently(tmp_path):
    app = make_app(tmp_path)
    hands = [
        make_hand((0, 1, 0, 0, 0), center=(180, 300), scale=55, handedness="Left"),
        make_hand((1, 1, 1, 1, 1), center=(460, 300), scale=55, handedness="Right"),
    ]
    run(app, hands, 4)
    assert app.hands_seen == 2
    assert app.gesture_map["Left"] == "point"
    assert app.gesture_map["Right"] == "open"
    app.close()


def test_pointer_is_smoothed(tmp_path):
    """Указатель сглаживается, но следует за пальцем."""
    app = make_app(tmp_path)
    target = None
    for i in range(30):
        cx = 200 + i * 4
        hand = make_hand((0, 1, 0, 0, 0), center=(cx, 300), scale=55)
        target = hand.index_tip
        run(app, [hand], 1)
    assert app.cursor is not None
    assert math.dist(app.cursor, target) < 40
    app.close()


def test_no_trail_box_pointer_or_pinch(tmp_path):
    """След, рамка, прицел и линия щипка убраны из приложения."""
    app = make_app(tmp_path)
    for attr in ("trail", "show_trail", "show_box", "show_pointer"):
        assert not hasattr(app, attr), f"остался элемент: {attr}"
    for fn in ("draw_hand_box", "draw_pointer", "draw_pinch"):
        assert not hasattr(ui, fn), f"осталась функция: {fn}"
    assert "draw_pinch" not in (ROOT / "handtrack" / "app.py").read_text()
    app.close()


def test_pinch_line_not_drawn(tmp_path):
    """Щипок распознаётся, но линия между пальцами больше не рисуется."""
    app = make_app(tmp_path, **{"ui.show_hud": False, "ui.show_telemetry": False,
                                "ui.show_landmarks": False})
    hand = make_hand((1, 1, 0, 0, 0), center=(320, 300), scale=60, pinch=True)
    src = np.zeros((app.h, app.w, 3), np.uint8)
    app._fake, app._fake_pose = [hand], None
    out = app.step(Frame(src.copy(), 0, 1 / 30))
    assert np.array_equal(out, src), "при выключенных оверлеях щипок ничего не рисует"
    app.close()


def test_pointer_not_drawn(tmp_path):
    """Прицел не рисуется: с рукой меняются только скелет и панели."""
    app = make_app(tmp_path, **{"ui.show_hud": False, "ui.show_telemetry": False})
    hand = make_hand((0, 1, 0, 0, 0), center=(320, 300), scale=60)
    src = np.zeros((app.h, app.w, 3), np.uint8)
    app._fake = [hand]
    out = app.step(Frame(src.copy(), 0, 1 / 30))
    # вокруг кончика указательного не должно быть кольца прицела
    ix, iy = (int(v) for v in hand.index_tip)
    ring = out[max(0, iy - 20):iy + 21, max(0, ix - 20):ix + 21]
    green = (ring[:, :, 1] > 150) & (ring[:, :, 0] < 160)
    assert int(green.sum()) < 60, "похоже, прицел всё ещё рисуется"
    app.close()


def test_snapshot_saves_frame_and_json(tmp_path):
    app = make_app(tmp_path)
    run(app, [make_hand((0, 1, 0, 0, 0), center=(320, 300), scale=60)], 4)
    app.save_snapshot()
    pngs = list(Path(tmp_path).glob("track_*.png"))
    logs = list(Path(tmp_path).glob("events_*.json"))
    assert pngs and logs
    data = json.loads(logs[0].read_text(encoding="utf-8"))
    assert data["resolution"] == [app.w, app.h]
    assert len(data["events"]) == len(app.events.items)
    app.close()


def test_toggle_keys(tmp_path):
    app = make_app(tmp_path)
    for key, attr in ((ord("l"), "show_landmarks"), (ord("n"), "show_numbers"),
                      (ord("u"), "show_hud"), (ord("e"), "show_telemetry"),
                      (ord("h"), "show_help")):
        before = getattr(app, attr)
        app.handle_key(key)
        assert getattr(app, attr) is not before, f"клавиша не переключила {attr}"
    app.handle_key(ord("c"))
    assert app.events.total == 0
    app.handle_key(ord("q"))
    assert not app.running
    app.close()


def test_event_log_is_bounded():
    log = EventLog(maxlen=5)
    for i in range(20):
        log.add("gesture", f"e{i}")
    assert len(log.items) == 5
    assert log.total == 20
    assert log.recent(3)[-1][2] == "e19"
    assert len(log.to_list()) == 5


# ---------- корпус: плечи, ключицы, локти ----------

def test_pose_neck_is_between_shoulders():
    pose = make_pose()
    nx, ny = pose.neck
    assert nx == pytest.approx(320, abs=1)
    assert ny == pytest.approx(200, abs=1)


def test_pose_clavicles_from_neck_to_shoulders():
    """Ключиц две, обе начинаются в основании шеи."""
    pose = make_pose()
    cl = pose.clavicles()
    assert len(cl) == 2
    neck = pose.neck
    for start, end in cl:
        assert start == pytest.approx(neck, abs=1e-3)
    ends = {tuple(round(v) for v in e) for _, e in cl}
    assert ends == {(400, 200), (240, 200)}


def test_pose_clavicles_absent_without_shoulders():
    pose = make_pose(visible=False)
    assert pose.clavicles() == []
    assert pose.neck is None


@pytest.mark.parametrize("elbow,expected", [
    ((400, 300), 180),     # рука прямая: плечо-локоть-запястье на линии
    ((450, 300), 90),      # согнута примерно под прямым углом
])
def test_elbow_angle_range(elbow, expected):
    pts = np.zeros((33, 3), np.float32)
    vis = np.ones(33, np.float32)
    pts[L_SHOULDER] = (400, 200, 0)
    pts[L_ELBOW] = (*elbow, 0)
    pts[L_WRIST] = (400 if elbow[0] != 400 else 400, 400, 0)
    if elbow == (450, 300):
        pts[L_WRIST] = (350, 350, 0)
    pose = Pose(landmarks=pts, visibility=vis)
    ang = pose.elbow_angle("L")
    assert ang is not None
    assert 0 <= ang <= 180
    if elbow == (400, 300):
        assert ang == pytest.approx(180, abs=2)


def test_elbow_angle_none_when_hidden():
    pose = make_pose(visible=False)
    assert pose.elbow_angle("L") is None
    assert pose.elbow_angle("R") is None


def test_shoulder_tilt_sign_and_zero():
    assert make_pose((300, 300)).shoulder_tilt == pytest.approx(0, abs=0.1)
    assert make_pose((280, 300)).shoulder_tilt < 0      # левое плечо выше
    assert make_pose((320, 300)).shoulder_tilt > 0
    for ys in ((300, 300), (250, 340), (340, 250)):
        assert -90 <= make_pose(ys).shoulder_tilt <= 90


def test_shoulder_width():
    assert make_pose().shoulder_width == pytest.approx(160, abs=1)


def test_side_name_accounts_for_mirror():
    """Кадр зеркальный: анатомически левый локоть виден справа на экране."""
    pose = make_pose()
    assert pose.mirrored
    assert pose.side_name(L_ELBOW) == "Правая"
    assert pose.side_name(R_ELBOW) == "Левая"
    pose.mirrored = False
    assert pose.side_name(L_ELBOW) == "Левая"


def test_app_tracks_pose_and_logs(tmp_path):
    app = make_app(tmp_path)
    run(app, [], 3, pose=make_pose())
    assert app.pose is not None
    texts = " ".join(t for _, _, t in app.events.items)
    assert "корпус в кадре" in texts
    run(app, [], 3, pose=None)
    assert app.pose is None
    texts = " ".join(t for _, _, t in app.events.items)
    assert "корпус потерян" in texts
    app.close()


def test_pose_can_be_disabled(tmp_path):
    app = make_app(tmp_path)
    app.handle_key(ord("k"))
    assert not app.show_pose
    run(app, [], 3, pose=make_pose())
    assert app.pose is None, "при выключенном корпусе поза не должна считаться"
    app.handle_key(ord("k"))
    assert app.show_pose
    app.close()


def test_pose_is_drawn(tmp_path):
    app = make_app(tmp_path, **{"ui.show_hud": False, "ui.show_telemetry": False,
                                "ui.show_landmarks": False})
    src = np.zeros((app.h, app.w, 3), np.uint8)
    app._fake, app._fake_pose = [], make_pose()
    out = app.step(Frame(src.copy(), 0, 1 / 30))
    assert not np.array_equal(out, src), "скелет корпуса должен рисоваться"
    app.close()


def test_draw_pose_renders_clavicles():
    img = np.zeros((520, 640, 3), np.uint8)
    ui.draw_pose(img, make_pose(), labels=False)
    # цвет ключиц присутствует на кадре
    mask = np.all(np.abs(img.astype(int) - np.array(ui.CLAVICLE)) < 40, axis=2)
    assert int(mask.sum()) > 30, "линии ключиц не найдены"


def test_pose_tracker_reports_missing_model(tmp_path):
    """Без файла модели приложение не падает, а сообщает об этом."""
    cfg = Config.load()
    cfg.set("pose.model_path", str(tmp_path / "no_such.task"))
    cfg.set("pose.fallback_model_path", str(tmp_path / "also_missing.task"))
    pt = PoseTracker(cfg)
    assert not pt.available
    assert "нет модели" in pt.error
    assert pt.process(np.zeros((64, 64, 3), np.uint8), 0) is None
    pt.close()


# ---------- устойчивость трекинга корпуса ----------

def test_legs_are_not_tracked():
    """Ноги и бёдра убраны: их нет ни в обработке, ни в костях."""
    assert all(i < 23 for i in TRACKED), "в TRACKED попали точки ног"
    assert all(a < 23 and b < 23 for a, b in BONES), "в BONES попали кости ног"
    src = (ROOT / "handtrack" / "pose.py").read_text()
    for name in ("L_HIP", "R_HIP", "KNEE", "ANKLE", "HEEL", "FOOT"):
        assert name not in src, f"в pose.py осталась ссылка на ноги: {name}"


def test_pose_smoother_reduces_jitter():
    """Сглаживание гасит дрожание точек позы, не теряя движение."""
    rng = np.random.default_rng(0)
    sm = PoseSmoother()
    vis = np.ones(33, np.float32)
    raw, out = [], []
    for i in range(120):
        pts = np.zeros((33, 3), np.float32)
        base = np.array([400 + 40 * math.sin(i / 25), 300.0])
        pts[L_ELBOW, :2] = base + rng.normal(0, 3, 2)
        raw.append(pts[L_ELBOW, :2].copy())
        out.append(sm(pts, vis, 1 / 30)[L_ELBOW, :2].copy())
    raw, out = np.array(raw), np.array(out)
    jitter_raw = np.mean(np.linalg.norm(np.diff(raw, axis=0), axis=1))
    jitter_out = np.mean(np.linalg.norm(np.diff(out, axis=0), axis=1))
    assert jitter_out < jitter_raw * 0.5
    assert np.mean(np.linalg.norm(raw[40:] - out[40:], axis=1)) < 15


def test_pose_smoother_resets_on_invisible():
    sm = PoseSmoother()
    pts = np.zeros((33, 3), np.float32)
    pts[L_ELBOW, :2] = (100, 100)
    sm(pts, np.ones(33, np.float32), 1 / 30)
    hidden = np.zeros(33, np.float32)
    out = sm(pts, hidden, 1 / 30)
    assert out[L_ELBOW][0] == pytest.approx(100)


def test_helper_points_present():
    """Дополнительные точки: шея, грудь и середины сегментов рук."""
    pose = make_pose()
    names = [n for _, n in pose.helper_points()]
    assert "шея" in names and "грудь" in names
    assert len(pose.helper_points()) == 6      # шея, грудь, 2 плеча, 2 предплечья
    assert pose.mid_upper_arm("L") is not None
    assert pose.mid_forearm("R") is not None


def test_chest_below_neck():
    pose = make_pose()
    neck, chest = pose.neck, pose.chest
    assert chest[1] > neck[1], "грудь должна быть ниже шеи"
    assert abs(chest[0] - neck[0]) < 5


def test_helpers_absent_when_hidden():
    pose = make_pose(visible=False)
    assert pose.helper_points() == []
    assert pose.chest is None


def test_fuse_hands_snaps_wrist_to_palm():
    """Запястье позы притягивается к запястью кисти — рука не рвётся."""
    pose = make_pose()
    hand = make_hand((0, 1, 0, 0, 0), center=(470, 430), scale=45)
    hand.landmarks[0][:2] = (462, 392)          # рядом, но не совпадает
    before = float(np.linalg.norm(pose.landmarks[L_WRIST][:2] - hand.landmarks[0][:2]))
    assert before > 5
    pose.fuse_hands([hand])
    after = float(np.linalg.norm(pose.landmarks[L_WRIST][:2] - hand.landmarks[0][:2]))
    assert after == pytest.approx(0, abs=0.01)
    assert L_WRIST in pose.fused


def test_fuse_ignores_distant_hand():
    """Далёкая кисть не должна утаскивать запястье."""
    pose = make_pose()
    hand = make_hand((0, 1, 0, 0, 0), center=(60, 60), scale=30)
    hand.landmarks[0][:2] = (20, 20)
    orig = pose.landmarks[L_WRIST][:2].copy()
    pose.fuse_hands([hand])
    assert np.allclose(pose.landmarks[L_WRIST][:2], orig)
    assert pose.fused == {}


def test_arm_chain_is_continuous():
    """Рука задана одной цепочкой плечо-локоть-запястье."""
    assert ARMS["L"] == (L_SHOULDER, L_ELBOW, L_WRIST)
    assert ARMS["R"] == (R_SHOULDER, R_ELBOW, R_WRIST)
    for side in ("L", "R"):
        assert make_pose().arm_visible(side)


def test_app_passes_hands_into_pose(tmp_path):
    """Приложение отдаёт кисти трекеру позы — иначе сшивка не сработает."""
    app = make_app(tmp_path)
    seen = {}

    def fake(frame, ts, hands=None):
        seen["hands"] = hands
        return make_pose()

    app.pose_tracker.process = fake
    run(app, [make_hand((0, 1, 0, 0, 0), center=(320, 300), scale=60)], 2)
    assert seen.get("hands"), "кисти не переданы в трекер позы"
    app.close()


# ---------- размещение панели ----------

def test_panel_does_not_flip_near_center():
    """Колебания у середины кадра не должны двигать панель."""
    placer = ui.PanelPlacer()
    flips, prev = 0, placer.left
    for i in range(600):
        left = placer.update(640 + 60 * math.sin(i / 7), 1280)
        if left != prev:
            flips += 1
            prev = left
    assert flips == 0


def test_panel_ignores_fast_side_switching():
    placer = ui.PanelPlacer()
    flips, prev = 0, placer.left
    for _ in range(12):
        for x in [1150] * 20 + [130] * 20:
            left = placer.update(x, 1280)
            if left != prev:
                flips += 1
                prev = left
    assert flips <= 1, f"панель металась {flips} раз"


def test_panel_moves_on_sustained_change():
    """Устойчивый уход рук в сторону панель всё же обрабатывает."""
    placer = ui.PanelPlacer(hold_frames=10, cooldown_frames=5)
    for _ in range(30):
        placer.update(200, 1280)
    assert not placer.left
    for _ in range(30):
        placer.update(1100, 1280)
    assert placer.left


def test_panel_side_can_be_forced():
    placer = ui.PanelPlacer()
    placer.reset(True)
    assert placer.left
    placer.reset(False)
    assert not placer.left


def test_focus_x_uses_hands_and_pose():
    hand = make_hand((0, 1, 0, 0, 0), center=(500, 300), scale=50)
    assert ui.focus_x([hand]) == pytest.approx(hand.center[0], abs=1)
    assert ui.focus_x([], make_pose()) is not None
    assert ui.focus_x([], None) is None


# ---------- UI ----------

def test_render_draws_overlays(tmp_path):
    app = make_app(tmp_path)
    src = np.zeros((app.h, app.w, 3), np.uint8)
    app._fake = [make_hand((0, 1, 0, 0, 0), center=(320, 300), scale=60)]
    out = app.step(Frame(src.copy(), 0, 1 / 30))
    assert not np.array_equal(out, src), "скелет и HUD должны быть нарисованы"
    app.close()


def test_rounded_panel_only_touches_its_rect():
    img = np.full((200, 300, 3), 50, np.uint8)
    ref = img.copy()
    ui.rounded_panel(img, 10, 10, 150, 60)
    assert not np.array_equal(img[10:60, 10:150], ref[10:60, 10:150])
    assert np.array_equal(img[70:, :], ref[70:, :])
    assert np.array_equal(img[:, 160:], ref[:, 160:])


def test_telemetry_respects_requested_side():
    """Сторону решает PanelPlacer, отрисовка только выполняет решение."""
    img = np.zeros((480, 700, 3), np.uint8)
    hand = make_hand((0, 1, 0, 0, 0), center=(520, 240), scale=50)
    a, b = img.copy(), img.copy()
    ui.draw_telemetry(a, hands=[hand], gestures={"Right": "point"},
                      events=[], total=0, left=True)
    ui.draw_telemetry(b, hands=[hand], gestures={"Right": "point"},
                      events=[], total=0, left=False)
    assert int((a[:340, :360] > 0).sum()) > int((a[:340, 360:] > 0).sum())
    assert int((b[:340, 360:] > 0).sum()) > int((b[:340, :360] > 0).sum())


def test_landmarks_render_all_fingers():
    img = np.zeros((400, 400, 3), np.uint8)
    ui.draw_landmarks(img, [make_hand((1, 1, 1, 1, 1), center=(200, 200), scale=70)])
    assert int((img > 0).any(axis=2).sum()) > 200


def test_skeleton_is_single_color():
    """Скелет рисуется одним цветом — без раскраски пальцев."""
    img = np.zeros((400, 400, 3), np.uint8)
    ui.draw_landmarks(img, [make_hand((1, 1, 1, 1, 1), center=(200, 200), scale=70)])
    px = img.reshape(-1, 3)
    colors = {tuple(int(v) for v in c) for c in np.unique(px, axis=0)}
    colors.discard((0, 0, 0))
    # только цвет линий, белые точки и их сглаживание
    base = {ui.SKELETON, (255, 255, 255)}
    assert base <= colors
    assert not hasattr(ui, "FINGER_COLORS")


def test_landmark_points_are_uniform():
    """Кончики пальцев больше не выделяются: все точки одного размера."""
    img = np.zeros((400, 400, 3), np.uint8)
    hand = make_hand((1, 1, 1, 1, 1), center=(200, 200), scale=70)
    ui.draw_landmarks(img, [hand])
    pts = hand.landmarks[:, :2].astype(int)
    sizes = []
    for i in (0, 4, 8, 12, 16, 20):        # запястье и все кончики
        x, y = pts[i]
        patch = img[max(0, y - 7):y + 8, max(0, x - 7):x + 8]
        white = (patch == 255).all(axis=2)
        sizes.append(int(white.sum()))
    assert max(sizes) - min(sizes) <= 4, f"точки разного размера: {sizes}"


def test_help_is_russian():
    """Справка переведена и рисуется через Pillow, а не cv2.putText."""
    joined = " ".join(line for line, _ in ui.HELP_LINES)
    assert any("а" <= c <= "я" for c in joined.lower()), "справка должна быть на русском"


def test_russian_text_renders_visibly():
    """Кириллица реально попадает на кадр (cv2.putText её не умеет)."""
    from handtrack import text as tx
    img = np.zeros((80, 460, 3), np.uint8)
    tx.put(img, "Отслеживание рук: жест указательный", (10, 50), 20, (255, 255, 255))
    assert int((img > 40).any(axis=2).sum()) > 300


def test_text_sprite_cache_reuses_bitmaps():
    from handtrack import text as tx
    tx._sprite_cache.clear()
    img = np.zeros((60, 400, 3), np.uint8)
    for _ in range(20):
        tx.put(img, "щипок 0.42", (10, 40), 18, (200, 200, 200))
    assert len(tx._sprite_cache) == 1, "спрайт должен растеризоваться один раз"


def test_text_clipped_at_frame_edges():
    """Текст у границы кадра не должен ронять отрисовку."""
    from handtrack import text as tx
    img = np.zeros((60, 200, 3), np.uint8)
    tx.put(img, "длинная строка у самого края", (150, 30), 18, (255, 255, 255))
    tx.put(img, "выше кадра", (10, -5), 18, (255, 255, 255))
    tx.put(img, "ниже кадра", (10, 300), 18, (255, 255, 255))


# ---------- конфиг ----------

def test_config_defaults_and_override(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("tracking:\n  max_hands: 1\n", encoding="utf-8")
    cfg = Config.load(p)
    assert cfg.get("tracking.max_hands") == 1
    assert cfg.get("tracking.detection_confidence") == 0.6   # дефолт сохранён
    cfg.set("ui.show_trail", False)
    assert cfg.get("ui.show_trail") is False


def test_config_has_no_drawing_sections():
    cfg = Config.load("config.yaml")
    for section in ("brush", "canvas", "ar"):
        assert cfg.get(section) is None, f"секция {section} должна быть удалена"


def test_camera_stream_reads_video(tmp_path):
    from handtrack.camera import CameraStream
    path = tmp_path / "clip.mp4"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (128, 96))
    for i in range(10):
        vw.write(np.full((96, 128, 3), i * 20, np.uint8))
    vw.release()

    cfg = Config.load()
    cfg.set("camera.source", str(path))
    cam = CameraStream(cfg)
    ok, frame = cam.read()
    assert ok and frame.shape == (96, 128, 3)
    cam.release()
