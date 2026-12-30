"""Тесты бесконтактного управления ПК: фильтры, жесты, действия, приложение.

Всё проверяется без камеры и без реального ввода ОС — на синтетических
landmark'ах и с DryRunBackend, поэтому прогон воспроизводим и быстрый.
"""
from __future__ import annotations

import copy
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from handtrack.actions import ActionDispatcher, parse_action          # noqa: E402
from handtrack.app import ControlApp, EventLog, Frame                    # noqa: E402
from handtrack import backends as backends_mod                           # noqa: E402
from handtrack import ui                                                 # noqa: E402
from handtrack.backends import (DryRunBackend, PyAutoGUIBackend,          # noqa: E402
                                Win32Backend, _win32_vk, normalize_key,
                                resolve_backend)
from handtrack.camera import CameraStream                                # noqa: E402
from handtrack.config import DEFAULTS, Config                            # noqa: E402
from handtrack.filters import OneEuroFilter, PointSmoother               # noqa: E402
from handtrack.gestures import (GESTURE_LABELS, Gesture,                  # noqa: E402
                                GestureRecognizer, GestureState,
                                HEURISTIC_TABLE)
from handtrack.tracking import Hand, fingers_up                          # noqa: E402


# ---------- helpers ----------

def make_hand(fingers=(0, 1, 0, 0, 0), rotation_deg=0.0, center=(300.0, 300.0),
              scale=100.0, pinch=False, handedness="Right") -> Hand:
    """Синтетическая рука по заданным поднятым пальцам [большой..мизинец].

    Координаты строятся в канонической позе (middle_mcp строго над запястьем),
    затем поворачиваются/масштабируются/сдвигаются — normalized() и
    fingers_up() обязаны давать тот же результат при любой аффинной правке.
    """
    base = np.zeros((21, 3), dtype=np.float32)
    thumb_up, index_up, middle_up, ring_up, pinky_up = (bool(x) for x in fingers)
    # большой палец: 1 (cmc), 2 (mcp), 3 (ip), 4 (tip)
    base[1] = (-0.25, 0.35, 0)
    base[2] = (-0.42, 0.55, 0)
    base[3] = (-0.52, 0.72, 0)
    base[4] = (-0.72, 0.95, 0) if thumb_up else (-0.30, 0.62, 0)
    # указательный: 5..8 (mcp, pip, dip, tip)
    base[5] = (-0.30, 0.55, 0)
    base[6] = (-0.30, 0.95, 0)
    base[7] = (-0.30, 1.25, 0)
    base[8] = (-0.30, 1.55, 0) if index_up else (-0.30, 0.97, 0)
    # средний: 9..12
    base[9] = (0.0, 0.60, 0)
    base[10] = (0.0, 1.05, 0)
    base[11] = (0.0, 1.40, 0)
    base[12] = (0.0, 1.75, 0) if middle_up else (0.0, 1.10, 0)
    # безымянный: 13..16
    base[13] = (0.28, 0.55, 0)
    base[14] = (0.28, 0.95, 0)
    base[15] = (0.28, 1.25, 0)
    base[16] = (0.28, 1.50, 0) if ring_up else (0.28, 1.00, 0)
    # мизинец: 17..20
    base[17] = (0.52, 0.45, 0)
    base[18] = (0.52, 0.78, 0)
    base[19] = (0.52, 1.00, 0)
    base[20] = (0.52, 1.25, 0) if pinky_up else (0.52, 0.82, 0)

    if pinch:
        base[4] = base[8] + (0.05, 0.05, 0)

    ang = np.radians(rotation_deg)
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], dtype=np.float32)
    pts = base.copy()
    pts[:, :2] = pts[:, :2] @ rot.T
    pts[:, :2] = pts[:, :2] * np.float32(scale) + np.array(center, dtype=np.float32)

    hand = Hand(landmarks=pts, handedness=handedness)
    hand.fingers = fingers_up(hand)
    return hand


def make_cfg(**overrides) -> Config:
    cfg = Config(data=copy.deepcopy(DEFAULTS))
    for key, value in overrides.items():
        cfg.set(key, value)
    return cfg


def make_dispatcher(cfg=None, backend=None):
    cfg = cfg or make_cfg()
    backend = backend or DryRunBackend((1920, 1080))
    return ActionDispatcher(cfg, backend), backend


def ops(backend: DryRunBackend) -> list[str]:
    return [op for op, _ in backend.history]


# ---------- конфиг ----------

def _flatten(d: dict, prefix="") -> set[str]:
    keys = set()
    for k, v in d.items():
        path = f"{prefix}{k}"
        if isinstance(v, dict):
            keys |= _flatten(v, path + ".")
        else:
            keys.add(path)
    return keys


def test_config_yaml_matches_defaults():
    yaml_cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    assert _flatten(yaml_cfg) == _flatten(DEFAULTS)


def test_config_defaults_and_override():
    cfg = make_cfg()
    assert cfg.get("tracking.max_hands") == 1
    assert cfg.get("control.hand") == "auto"
    assert cfg.get("does.not.exist", "fallback") == "fallback"
    cfg.set("control.cooldown_sec", 2.5)
    assert cfg.get("control.cooldown_sec") == 2.5


def test_every_gesture_has_action_and_russian_label():
    cfg = make_cfg()
    for gesture in Gesture:
        assert gesture.value in GESTURE_LABELS
        if gesture is not Gesture.NONE:   # у «нет жеста» действия по определению нет
            assert gesture.value in cfg.get("actions")


def test_removed_gestures_are_not_offered():
    values = {g.value for g in Gesture}
    assert "horns" not in values
    assert "shaka" not in values
    assert "horns" not in GESTURE_LABELS
    assert "shaka" not in GESTURE_LABELS
    assert "horns" not in make_cfg().get("actions")
    assert "shaka" not in make_cfg().get("actions")


# ---------- фильтры ----------

def test_one_euro_smooths_noise():
    f = OneEuroFilter(30.0, 1.2, 0.03, 1.0)
    out = None
    for i in range(60):
        out = f(100.0 + (5.0 if i % 2 else -5.0), dt=1 / 30)
    assert abs(out - 100.0) < 3.0


def test_smoother_detects_teleport():
    s = PointSmoother(alpha=0.4, max_jump=140, use_one_euro=True, min_cutoff=1.2, beta=0.03)
    _, _, jumped = s(100, 100, 0.033)
    assert not jumped
    x, y, jumped = s(900, 900, 0.033)
    assert jumped
    assert (x, y) == (900.0, 900.0)


def test_smoother_reduces_jitter():
    s = PointSmoother(alpha=0.4, max_jump=140, use_one_euro=False, min_cutoff=1.2, beta=0.03)
    raw = [100.0, 110.0, 100.0, 110.0, 100.0, 110.0]
    smoothed = [s(x, x, 0.033)[0] for x in raw]
    steps = [abs(b - a) for a, b in zip(smoothed, smoothed[1:])]
    assert max(steps) < 10.0


# ---------- рука: признаки и пальцы ----------

def test_fingers_up_basic():
    assert make_hand((0, 1, 0, 0, 0)).fingers == [0, 1, 0, 0, 0]
    assert make_hand((1, 1, 1, 1, 1)).fingers == [1, 1, 1, 1, 1]
    assert make_hand((0, 0, 0, 0, 0)).fingers == [0, 0, 0, 0, 0]
    assert make_hand((1, 0, 0, 0, 1)).fingers == [1, 0, 0, 0, 1]


def test_gesture_invariant_to_rotation():
    for angle in (0, 45, 120, 200, 310):
        hand = make_hand((0, 1, 1, 0, 0), rotation_deg=angle, scale=57.0)
        assert hand.fingers == [0, 1, 1, 0, 0], angle


def test_normalized_features_are_scale_invariant():
    a = make_hand((0, 1, 1, 0, 0), scale=40.0, center=(100, 100)).normalized()
    b = make_hand((0, 1, 1, 0, 0), scale=260.0, center=(700, 500), rotation_deg=75).normalized()
    np.testing.assert_allclose(a, b, atol=2e-3)


# ---------- жесты ----------

def test_debounce_blocks_flicker():
    st = GestureState(debounce=4)
    for _ in range(3):
        assert st.update(Gesture.POINT) is Gesture.NONE
    assert st.update(Gesture.POINT) is Gesture.POINT
    # NONE принимается быстрее (2 кадра), жест не должен «отваливаться» от одного шума
    assert st.update(Gesture.NONE) is Gesture.POINT
    assert st.update(Gesture.NONE) is Gesture.NONE


def test_debounce_accepts_held_gesture_and_tracks_held_frames():
    st = GestureState(debounce=3)
    for _ in range(3):
        st.update(Gesture.TWO)
    assert st.just_changed if hasattr(st, "just_changed") else True
    assert st.current is Gesture.TWO
    assert st.held_frames == 0
    st.update(Gesture.TWO)
    st.update(Gesture.TWO)
    assert st.held_frames == 2


def test_recognizer_just_changed_and_held():
    rec = GestureRecognizer(make_cfg(**{"gestures.debounce_frames": 2}))
    hand = make_hand((0, 1, 0, 0, 0))
    assert rec.update(hand) is Gesture.NONE
    assert rec.last_raw["main"] is Gesture.POINT
    assert rec.update(hand) is Gesture.POINT
    assert rec.just_changed()
    assert rec.held_frames() == 0
    rec.update(hand)
    assert not rec.just_changed()
    assert rec.held_frames() == 1


def test_pinch_hysteresis():
    rec = GestureRecognizer(make_cfg())
    closed = make_hand((0, 1, 0, 0, 0), pinch=True)
    assert rec.is_pinching(closed, "main") is True

    # дистанция между порогами: щипок не должен отпускать (`pinch_on/off`)
    mid = make_hand((0, 1, 0, 0, 0))
    mid.landmarks[4][:2] = mid.landmarks[8][:2] + (0.37 * mid.palm_size, 0)
    assert rec.is_pinching(mid, "main") is True

    open_hand = make_hand((0, 1, 0, 0, 0))
    open_hand.landmarks[4][:2] = open_hand.landmarks[8][:2] + (0.6 * open_hand.palm_size, 0)
    assert rec.is_pinching(open_hand, "main") is False


def test_gesture_table():
    rec = GestureRecognizer(make_cfg(**{"gestures.use_ml": False}))
    for pattern, expected in HEURISTIC_TABLE.items():
        hand = make_hand(pattern)
        assert rec.raw_gesture(hand, "x") is expected, (pattern, expected)


def test_thumb_state_does_not_break_basic_gestures():
    rec = GestureRecognizer(make_cfg(**{"gestures.use_ml": False}))
    cases = [
        ((1, 1, 0, 0, 0), Gesture.POINT),
        ((1, 1, 1, 0, 0), Gesture.TWO),       # большой поднят — всё ещё два пальца
        ((1, 1, 1, 1, 0), Gesture.THREE),
        ((0, 1, 1, 1, 1), Gesture.OPEN),
        ((1, 0, 0, 0, 0), Gesture.FIST),
        ((0, 1, 0, 0, 1), Gesture.NEWTAB),
        ((1, 1, 0, 0, 1), Gesture.NEWTAB),
        ((1, 0, 0, 0, 1), Gesture.NONE),   # большой + мизинец без указательного — не жест
    ]
    for pattern, expected in cases:
        assert rec.raw_gesture(make_hand(pattern), "x") is expected, pattern


def test_pinch_beats_finger_table():
    rec = GestureRecognizer(make_cfg(**{"gestures.use_ml": False}))
    hand = make_hand((1, 1, 1, 1, 1), pinch=True)
    assert rec.raw_gesture(hand, "x") is Gesture.PINCH


# ---------- действия ОС ----------

def test_parse_action_validation():
    assert parse_action("pinch", "click")["type"] == "click"
    assert parse_action("two", "key:right") == {"type": "key", "key": "right"}
    assert parse_action("ok", {"type": "hotkey", "keys": ["ctrl", "c"]})["type"] == "hotkey"
    with pytest.raises(ValueError):
        parse_action("bad", "explode")
    with pytest.raises(ValueError):
        parse_action("bad", {"type": "key"})
    with pytest.raises(ValueError):
        parse_action("bad", {"type": "hotkey", "keys": []})


def test_edge_trigger_fires_once_and_respects_cooldown():
    disp, backend = make_dispatcher()
    assert len(disp.process("pinch", now=0.0)) == 1
    assert disp.process("pinch", now=0.1) == []          # жест ещё держится
    assert disp.process("none", now=0.2) == []
    assert disp.process("pinch", now=0.3) == []          # cooldown 0.6 c
    assert disp.process("none", now=0.4) == []
    assert len(disp.process("pinch", now=1.0)) == 1
    assert ops(backend) == ["click", "click"]


def test_hold_trigger_waits_for_frames():
    cfg = make_cfg(**{"control.trigger": "hold", "control.hold_frames": 3,
                      "control.cooldown_sec": 0.0})
    disp, backend = make_dispatcher(cfg)
    now = 0.0
    results = []
    for _ in range(5):
        results.append(disp.process("pinch", now=now))
        now += 0.1
    assert results[0] == [] and results[1] == []
    assert len(results[2]) == 1
    assert results[3] == [] and results[4] == []         # без повторов, пока жест держится
    assert ops(backend) == ["click"]


def test_key_hotkey_and_scroll_actions():
    cfg = make_cfg(**{"actions.two": {"type": "key", "key": "right"},
                      "actions.ok": {"type": "hotkey", "keys": ["ctrl", "c"]}})
    disp, backend = make_dispatcher(cfg)
    disp.process("two", now=0.0)                          # key: right
    disp.process("none", now=0.1)
    disp.process("ok", now=0.2)                           # hotkey ctrl+c
    disp.process("none", now=0.3)
    disp.process("three", now=1.0)                        # key: left
    assert ("key", ("right",)) in backend.history
    assert ("hotkey", (("ctrl", "c"),)) in backend.history
    assert ("key", ("left",)) in backend.history


def test_scroll_follow_uses_hand_vertical_motion():
    disp, backend = make_dispatcher()   # по умолчанию two = scroll_follow, 32 px за щелчок

    def scrolls():
        return [args[0] for op, args in backend.history if op == "scroll"]

    def feed(y, gesture="two", now=0.0):
        disp.process(gesture, cursor=(640, y), frame_size=(1280, 720), dt=0.033, now=now)

    feed(360, now=0.00)
    assert scrolls() == []                    # первая точка — только база
    assert disp.scroll_active and disp.scroll_direction == 0
    feed(392, now=0.03)                       # рука вниз на 32 px
    assert scrolls() == [-1]
    assert disp.scroll_active and disp.scroll_direction == -1
    feed(400, now=0.06)                       # ещё 8 px — меньше щелчка, копим остаток
    assert scrolls() == [-1]
    feed(384, now=0.09)                       # вверх на 16 px: остаток +8-16 не даёт щелчка
    assert scrolls() == [-1]
    feed(360, now=0.12)                       # суммарно вверх: остаток доходит до щелчка
    assert scrolls() == [-1, 1]

    feed(360, gesture="none", now=0.15)       # жест отпущен — состояние прокрутки сброшено
    assert not disp.scroll_active and disp.scroll_direction == 0
    feed(100, now=0.18)                       # новый захват в другой точке не должен дёргать страницу
    assert scrolls() == [-1, 1]
    assert disp.scroll_active


def test_disabled_control_never_fires():
    cfg = make_cfg(**{"control.enabled": False})
    disp, backend = make_dispatcher(cfg)
    assert disp.process("pinch", now=0.0) == []
    assert backend.history == []


def test_pause_gesture_toggles_control():
    cfg = make_cfg(**{"control.pause_hold_sec": 1.0})
    disp, backend = make_dispatcher(cfg)
    hand = object()
    assert len(disp.process("pinch", now=0.0)) == 1

    disp.process("fist", hand=hand, dt=0.6, now=0.1)      # ещё не конец удержания
    assert not disp.paused
    res = disp.process("fist", hand=hand, dt=0.6, now=0.2)
    assert disp.paused and res and res[0].kind == "toggle_pause"

    assert disp.process("pinch", now=1.0) == []           # на паузе — ничего
    disp.process("fist", hand=hand, dt=1.1, now=1.1)      # удержание снова включает
    assert not disp.paused
    assert len(disp.process("pinch", now=2.0)) == 1


def test_cursor_mapping_and_deadzone():
    cfg = make_cfg(**{"control.cursor.smoothing": 1.0, "control.cursor.screen_margin": 0.0,
                      "control.cursor.deadzone_px": 6})
    disp, backend = make_dispatcher(cfg)
    disp.process("point", cursor=(640, 360), frame_size=(1280, 720), now=0.0)
    assert ("move_to", (960, 540)) in backend.history    # центр кадра -> центр экрана
    assert disp.cursor_pos == (960, 540)
    backend.history.clear()
    disp.process("point", cursor=(640, 360), frame_size=(1280, 720), now=0.1)
    assert ops(backend) == []                            # мёртвая зона: того же места нет движения


def test_cursor_speed_limit_smooths_big_step():
    cfg = make_cfg(**{"control.cursor.smoothing": 1.0, "control.cursor.screen_margin": 0.0,
                      "control.cursor.deadzone_px": 0, "control.cursor.max_speed_px_s": 3000})
    disp, backend = make_dispatcher(cfg)
    disp.process("point", cursor=(640, 360), frame_size=(1280, 720), dt=0.033, now=0.0)
    assert disp.cursor_pos == (960, 540)
    backend.history.clear()
    disp.process("point", cursor=(1280, 720), frame_size=(1280, 720), dt=0.033, now=0.033)
    moves = [args for op, args in backend.history if op == "move_to"]
    assert moves
    x, y = moves[-1]
    # за один кадр курсор прошёл не больше ~3000*0.033=99 px, а не весь экран
    assert ((x - 960) ** 2 + (y - 540) ** 2) ** 0.5 < 150


def test_cursor_gesture_mode_and_jump_protection():
    cfg = make_cfg(**{"control.cursor.smoothing": 1.0, "control.cursor.mode": "gesture",
                      "control.cursor.gesture": "point"})
    disp, backend = make_dispatcher(cfg)
    disp.process("pinch", cursor=(100, 100), frame_size=(1280, 720), now=0.0)
    assert "move_to" not in ops(backend)
    disp.process("point", cursor=(640, 360), frame_size=(1280, 720), now=0.1, jumped=True)
    assert "move_to" not in ops(backend)                 # «телепорт» руки курсор не двигает
    disp.process("point", cursor=(640, 360), frame_size=(1280, 720), now=0.2)
    assert "move_to" in ops(backend)


def test_normalize_key_aliases():
    assert normalize_key("return", "pyautogui") == "enter"
    assert normalize_key("enter", "xdotool") == "Return"
    assert normalize_key("ctrl", "xdotool") == "Control_L"
    assert normalize_key("f5", "xdotool") == "F5"
    assert normalize_key("a", "pyautogui") == "a"


class _FakeRealBackend:
    name = "fake"

    def screen_size(self):
        return (800, 600)


def test_auto_backend_on_windows_uses_pyautogui_without_display(monkeypatch):
    monkeypatch.setattr(backends_mod.sys, "platform", "win32")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setattr(backends_mod, "PyAutoGUIBackend", _FakeRealBackend)
    backend = resolve_backend(make_cfg(**{"control.backend": "auto"}))
    assert isinstance(backend, _FakeRealBackend)
    assert backend.screen_size() == (800, 600)


def test_auto_backend_on_linux_falls_back_to_xdotool(monkeypatch):
    def broken_pyautogui():
        raise RuntimeError("нет дисплея")

    class FakeXdotool(_FakeRealBackend):
        name = "xdotool"

    monkeypatch.setattr(backends_mod.sys, "platform", "linux")
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(backends_mod, "PyAutoGUIBackend", broken_pyautogui)
    monkeypatch.setattr(backends_mod, "XdotoolBackend", FakeXdotool)
    backend = resolve_backend(make_cfg(**{"control.backend": "auto"}))
    assert isinstance(backend, FakeXdotool)


def test_auto_backend_on_linux_without_display_is_dry_run(monkeypatch):
    monkeypatch.setattr(backends_mod.sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    backend = resolve_backend(make_cfg(**{"control.backend": "auto"}))
    assert isinstance(backend, DryRunBackend)


def test_explicit_backend_failure_is_not_silent_dry_run(monkeypatch):
    def broken_pyautogui():
        raise RuntimeError("модуль не установлен")

    monkeypatch.setattr(backends_mod, "PyAutoGUIBackend", broken_pyautogui)
    with pytest.raises(RuntimeError, match="не запустился"):
        resolve_backend(make_cfg(**{"control.backend": "pyautogui"}))


def test_pyautogui_backend_probes_screen_size(monkeypatch):
    fake = types.SimpleNamespace(
        FAILSAFE=False, PAUSE=0,
        size=lambda: types.SimpleNamespace(width=1920, height=1080),
    )
    monkeypatch.setitem(sys.modules, "pyautogui", fake)
    backend = PyAutoGUIBackend()
    assert backend.screen_size() == (1920, 1080)

    fake.size = lambda: types.SimpleNamespace(width=0, height=0)
    with pytest.raises(RuntimeError, match="размер экрана"):
        PyAutoGUIBackend()


class _FakeUser32:
    def __init__(self):
        self.calls: list[tuple] = []

    def GetSystemMetrics(self, index):
        return 1920 if index == 0 else 1080

    def SetCursorPos(self, x, y):
        self.calls.append(("move", x, y))
        return 1

    def mouse_event(self, flags, dx, dy, data, extra):
        self.calls.append(("mouse", flags, data))

    def keybd_event(self, vk, scan, flags, extra):
        self.calls.append(("key", vk, flags))


def test_win32_fallback_backend_moves_and_presses_keys():
    user32 = _FakeUser32()
    backend = Win32Backend(user32=user32)
    assert backend.screen_size() == (1920, 1080)
    backend.move_to(10, 20)
    backend.click("left", 1)
    backend.hotkey(["ctrl", "c"])
    backend.scroll(-2)
    assert ("move", 10, 20) in user32.calls
    assert ("mouse", Win32Backend._LEFT_DOWN, 0) in user32.calls
    assert ("mouse", Win32Backend._LEFT_UP, 0) in user32.calls
    assert ("mouse", Win32Backend._WHEEL, -240) in user32.calls
    key_events = [c for c in user32.calls if c[0] == "key"]
    assert key_events[0][1] == _win32_vk("ctrl")
    assert key_events[1][1] == _win32_vk("c")
    assert key_events[2][1] == _win32_vk("c")
    assert key_events[3][1] == _win32_vk("ctrl")
    assert _win32_vk("right") == 0x27
    assert _win32_vk("f5") == 0x74


def test_auto_backend_on_windows_falls_back_to_win32(monkeypatch):
    def broken_pyautogui():
        raise RuntimeError("пакет не установлен")

    class FakeWin32(_FakeRealBackend):
        name = "win32"

    monkeypatch.setattr(backends_mod.sys, "platform", "win32")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.setattr(backends_mod, "PyAutoGUIBackend", broken_pyautogui)
    monkeypatch.setattr(backends_mod, "Win32Backend", FakeWin32)
    backend = resolve_backend(make_cfg(**{"control.backend": "auto"}))
    assert isinstance(backend, FakeWin32)


def test_scroll_wheel_indicator_draws_only_when_present():
    img = np.zeros((240, 320, 3), np.uint8)
    ui.draw_scroll_wheel(img, None, direction=-1)
    assert not img.any()
    ui.draw_scroll_wheel(img, (100, 120), direction=-1, offset=0.5)
    assert img[70:170, 104:160].any()         # корпус/стрелки справа от точки курсора


def test_ui_status_uses_actual_backend():
    assert ui._status_state(False, True, "pyautogui")[0] == "УПРАВЛЕНИЕ"
    assert ui._status_state(False, True, "dry_run")[0] == "СУХОЙ ЗАПУСК"
    assert ui._status_state(False, False, "pyautogui")[0] == "СУХОЙ ЗАПУСК"
    assert ui._status_state(True, True, "pyautogui")[0] == "ПАУЗА"


# ---------- приложение ----------

class _FakeTracker:
    def __init__(self, hands):
        self.hands = hands
        self.detect_every_n = 1
        self.detect_ms = 1.5
        self.mirrored = True

    def process(self, frame, ts_ms):
        return list(self.hands)


def make_app(hands, **cfg_overrides):
    cfg = make_cfg(**{"gestures.debounce_frames": 1, "control.preview": False,
                      "control.cursor.enabled": False, **cfg_overrides})
    app = ControlApp.__new__(ControlApp)
    app.cfg = cfg
    app.tracker = _FakeTracker(hands)
    app.gestures = GestureRecognizer(cfg)
    app.events = EventLog(100)
    app.backend = DryRunBackend((1920, 1080))
    app.dispatcher = ActionDispatcher(cfg, app.backend, app.events)
    app.smoother = PointSmoother(alpha=0.4, max_jump=140, use_one_euro=True,
                                 min_cutoff=1.2, beta=0.03)
    app.preview = False
    app.show_skeleton = True
    app.show_help = False
    app.message, app._msg_until = "", 0.0
    app.gesture = "none"
    app.raw_gesture = "none"
    app.hand_side = "—"
    app.fingers = ""
    app.freeze_on_pinch = True
    app.pinch_freeze_sec = 0.18
    app._stable_cursor = None
    app._frozen_cursor = None
    app._freeze_until = 0.0
    app.cursor = None
    app.hands_seen = 0
    app._hand_present = False
    app._last_render = None
    app.h, app.w = 720, 1280
    app.running = True
    return app


def test_app_step_dispatches_pinch_click():
    hand = make_hand((0, 1, 0, 0, 0), pinch=True)
    app = make_app([hand])
    frame = Frame(np.zeros((720, 1280, 3), np.uint8), ts_ms=0, dt=0.033)
    app.step(frame)
    assert ("click", ("left", 1)) in app.backend.history
    assert app.dispatcher.history and app.dispatcher.history[-1].gesture == "pinch"
    assert app.hand_side == "Right"
    assert app.fingers == "01000"
    assert app.raw_gesture == "pinch"


def test_app_freezes_cursor_during_pinch():
    point = make_hand((0, 1, 0, 0, 0))
    app = make_app([point], **{"control.cursor.enabled": True,
                               "control.cursor.smoothing": 1.0,
                               "control.cursor.screen_margin": 0.0,
                               "control.cursor.deadzone_px": 0})
    frame = Frame(np.zeros((720, 1280, 3), np.uint8), ts_ms=0, dt=0.033)
    app.step(frame)
    stable = app.cursor
    moves_after_point = ops(app.backend).count("move_to")
    assert moves_after_point == 1

    pinch = make_hand((0, 1, 0, 0, 0), pinch=True)
    pinch.landmarks[8][1] += 90.0   # кончик указательного при щипке уходит вниз
    pinch.landmarks[4] = pinch.landmarks[8] + (3.0, 3.0, 0.0)
    app.tracker.hands = [pinch]
    app.step(frame)

    assert ("click", ("left", 1)) in app.backend.history
    assert ops(app.backend).count("move_to") == moves_after_point
    assert app.cursor == stable


def test_app_scroll_wheel_state_follows_two_gesture():
    app = make_app([make_hand((0, 1, 1, 0, 0))])
    app.preview = True
    frame = Frame(np.zeros((720, 1280, 3), np.uint8), ts_ms=0, dt=0.033)
    app.step(frame)
    assert app.dispatcher.scroll_active

    app.tracker.hands = [make_hand((0, 1, 0, 0, 0))]
    app.step(frame)
    assert not app.dispatcher.scroll_active


def test_app_logs_hand_lost_and_found():
    app = make_app([])
    frame = Frame(np.zeros((720, 1280, 3), np.uint8), ts_ms=0, dt=0.033)
    app.step(frame)
    app.tracker.hands = [make_hand((0, 1, 0, 0, 0))]
    app.step(frame)
    kinds = [k for _, k, _ in app.events.items]
    assert "hand" in kinds


def test_choose_hand_prefers_configured_side():
    right = make_hand((0, 1, 0, 0, 0), handedness="Right")
    left = make_hand((0, 1, 0, 0, 0), handedness="Left")
    app = make_app([right, left], **{"control.hand": "Left"})
    assert app._choose_hand([right, left]) is left
    app.cfg.set("control.hand", "auto")
    assert app._choose_hand([right, left]) is right
    assert app._choose_hand([]) is None


def test_event_log_is_bounded():
    log = EventLog(maxlen=3)
    for i in range(10):
        log.add("x", str(i))
    items = log.to_list()
    assert len(items) == 3
    assert items[-1]["text"] == "9"


# ---------- камера (видеофайл вместо устройства) ----------

def test_camera_stream_reads_video(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    assert writer.isOpened()
    for i in range(5):
        writer.write(np.full((48, 64, 3), i * 40, np.uint8))
    writer.release()

    cfg = make_cfg(**{"camera.source": str(path), "camera.threaded": False})
    cap = CameraStream(cfg)
    try:
        ok, frame = cap.read()
        assert ok and frame is not None and frame.shape[:2] == (48, 64)
        ok, frame = cap.read()
        assert ok and frame is not None
        assert "64x48" in cap.info()
    finally:
        cap.release()


# ---------- CLI: список действий ----------

def test_cli_list_actions():
    import subprocess
    res = subprocess.run([sys.executable, str(ROOT / "main.py"), "--list-actions"],
                         capture_output=True, text=True, cwd=ROOT, timeout=60)
    assert res.returncode == 0, res.stderr
    assert "pinch" in res.stdout
    assert "click" in res.stdout
