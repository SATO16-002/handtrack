"""Цикл бесконтактного управления ПК: камера → жесты → действия ОС."""
from __future__ import annotations

import json
import logging
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import _rust as _native
from . import ui
from .actions import ActionDispatcher
from .backends import resolve_backend
from .camera import CameraStream
from .config import Config
from .filters import PointSmoother
from .gestures import GestureRecognizer
from .tracking import CONNECTIONS, HandTracker

logger = logging.getLogger(__name__)

_RU_HAND = {"Right": "Правая", "Left": "Левая"}


@dataclass
class Frame:
    bgr: np.ndarray
    ts_ms: int
    dt: float


class EventLog:
    """Хронология распознанного и выполненных действий."""

    def __init__(self, maxlen: int = 100) -> None:
        self.items: deque[tuple[float, str, str]] = deque(maxlen=maxlen)

    def add(self, kind: str, text: str) -> None:
        self.items.append((time.time(), kind, text))

    def to_list(self) -> list[dict]:
        return [{"t": round(ts, 3), "kind": k, "text": v} for ts, k, v in self.items]


class ControlApp:
    def __init__(self, cfg: Config, dry_run: bool = False) -> None:
        self.cfg = cfg
        self.cap = None
        self.tracker = None
        self.h = 0
        self.w = 0
        self.running = True

        try:
            self.cap = CameraStream(cfg)
            ok, frame = self.cap.read()
            if not ok or frame is None or len(frame.shape) != 3 or frame.shape[2] != 3:
                raise RuntimeError("Камера не отдала корректный кадр. Проверьте camera.index / camera.source.")
            self.h, self.w = frame.shape[:2]

            self.tracker = HandTracker(cfg)
            self.tracker.mirrored = self.cap.flip
            self.gestures = GestureRecognizer(cfg)
            self.events = EventLog(int(cfg.get("log.maxlen", 100)))
            self.backend = resolve_backend(cfg, dry_run=dry_run)
            self.dispatcher = ActionDispatcher(cfg, self.backend, self.events)
        except Exception:
            self.close()
            raise

        self.smoother = PointSmoother(
            alpha=float(cfg.get("smoothing.alpha", 0.4)),
            max_jump=float(cfg.get("smoothing.max_jump", 140)),
            use_one_euro=bool(cfg.get("smoothing.one_euro", True)),
            min_cutoff=float(cfg.get("smoothing.min_cutoff", 1.2)),
            beta=float(cfg.get("smoothing.beta", 0.03)),
        )
        self.preview = bool(cfg.get("control.preview", True))
        self.show_skeleton = True
        self.show_help = False
        self.window_title = str(cfg.get("control.window_title", "Жестовое управление ПК"))
        self.message, self._msg_until = "", 0.0
        self.gesture = "none"
        self.raw_gesture = "none"
        self.hand_side = "—"
        self.fingers = ""
        self.cursor: tuple[float, float] | None = None
        self.freeze_on_pinch = bool(cfg.get("control.cursor.freeze_on_pinch", True))
        self.pinch_freeze_sec = max(0.0, float(cfg.get("control.cursor.pinch_freeze_sec", 0.18)))
        self._stable_cursor: tuple[float, float] | None = None
        self._frozen_cursor: tuple[float, float] | None = None
        self._freeze_until = 0.0
        self.hands_seen = 0
        self._hand_present = False
        self._last_render = None
        self._fps_hist: deque[float] = deque(maxlen=30)
        self._last_t = time.perf_counter()
        self._t0 = self._last_t
        self.frame_ms = 0.0
        self.out_dir = cfg.path("output.dir", "output")

        self.adaptive = bool(cfg.get("perf.adaptive", True))
        self.target_fps = float(cfg.get("perf.target_fps", 30))
        self._base_every = max(1, int(cfg.get("tracking.detect_every_n", 1)))
        self.max_every = max(1, int(cfg.get("perf.max_detect_every", 3)))
        self._slow_streak = self._fast_streak = 0
        self._native_adapt = None

    def notify(self, text: str, secs: float = 1.2) -> None:
        self.message, self._msg_until = text, time.time() + secs

    # ---------- клавиатура (только при включённом предпросмотре) ----------
    def handle_key(self, k: int) -> None:
        if k in (27, ord("q")):
            self.running = False
        elif k == ord("p"):
            self.dispatcher.paused = not self.dispatcher.paused
            self.notify("пауза" if self.dispatcher.paused else "продолжить")
        elif k == ord("m"):
            self.cap.flip = not self.cap.flip
            self.tracker.mirrored = self.cap.flip
            self.notify("зеркало включено" if self.cap.flip else "зеркало выключено")
        elif k == ord("k"):
            self.show_skeleton = not self.show_skeleton
        elif k == ord("s"):
            self.save_log()
        elif k == ord("h"):
            self.show_help = not self.show_help

    def save_log(self) -> Path:
        """Сохранить журнал событий и выполненных действий в JSON."""
        ts = time.strftime("%Y%m%d_%H%M%S")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / f"control_{ts}.json"
        path.write_text(json.dumps({
            "saved": ts,
            "resolution": [self.w, self.h],
            "backend": self.backend.name,
            "events": self.events.to_list(),
            "actions": [{"gesture": a.gesture, "kind": a.kind, "description": a.description}
                        for a in self.dispatcher.history],
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        self.notify(f"журнал сохранён: {path.name}", 2.0)
        return path

    # ---------- обработка кадра ----------
    def _choose_hand(self, hands: list):
        if not hands:
            return None
        pref = str(self.cfg.get("control.hand", "Right")).lower()
        if pref != "auto":
            for hand in hands:
                if hand.handedness.lower() == pref:
                    return hand
        return hands[0]

    def step(self, frame: Frame) -> np.ndarray:
        if frame is None or frame.bgr is None:
            return np.zeros((self.h or 480, self.w or 640, 3), np.uint8)

        img = frame.bgr
        try:
            hands = self.tracker.process(img, frame.ts_ms)
        except Exception as e:
            logger.error("Ошибка трекинга рук: %s", e)
            hands = []
        self.hands_seen = len(hands)

        hand = self._choose_hand(hands)
        self.hand_side = hand.handedness if hand is not None else "—"
        self.fingers = "".join(str(int(x)) for x in (hand.fingers or [])) if hand is not None else ""
        if hand is None:
            self.smoother.reset()
            self._stable_cursor = None
            self._frozen_cursor = None
            self._freeze_until = 0.0

        present = hand is not None
        if present != self._hand_present:
            self.events.add("hand" if present else "lost",
                            "рука обнаружена" if present else "рука потеряна")
            self._hand_present = present

        gesture = self.gestures.update(hand, key="main")
        self.gesture = gesture.value
        self.raw_gesture = getattr(self.gestures, "last_raw", {}).get("main", gesture).value

        cursor: tuple[float, float] | None = None
        dispatch_cursor: tuple[float, float] | None = None
        jumped = False
        if hand is not None:
            now_mono = time.perf_counter()
            freeze_on = bool(getattr(self, "freeze_on_pinch", True))
            freeze_sec = max(0.0, float(getattr(self, "pinch_freeze_sec", 0.18)))
            pinching = self.raw_gesture == "pinch" or self.gesture == "pinch"
            frozen = getattr(self, "_frozen_cursor", None)
            if freeze_on and pinching:
                # Кончик указательного пальца при щипке уходит вниз/вбок.
                # Замораживаем последнюю стабильную точку и не кормим ею
                # сглаживатель, чтобы клик был точно там, где был палец до щипка.
                if frozen is None:
                    frozen = getattr(self, "_stable_cursor", None) or hand.index_tip
                    self._frozen_cursor = frozen
                self._freeze_until = now_mono + freeze_sec
                cursor = frozen
            elif freeze_on and frozen is not None and now_mono < getattr(self, "_freeze_until", 0.0):
                cursor = frozen
            else:
                self._frozen_cursor = None
                dt_s = min(max(frame.dt or 0.0, 0.001), 0.1)
                sx, sy, jumped = self.smoother(hand.index_tip[0], hand.index_tip[1], dt_s)
                cursor = (sx, sy)
                dispatch_cursor = cursor
                if not jumped:
                    self._stable_cursor = cursor
            # Во время заморозки dispatch_cursor остаётся None: физический
            # курсор не двигаем, клик произойдёт там, где он уже стоит.
        self.cursor = cursor

        self.dispatcher.process(
            gesture.value, hand=hand, cursor=dispatch_cursor,
            frame_size=(self.w, self.h), dt=frame.dt, now=time.time(), jumped=jumped,
        )

        if not self.preview:
            return img
        out = self.render(img, hands)
        self._last_render = out
        return out

    def render(self, img: np.ndarray, hands: list) -> np.ndarray:
        out = img.copy()
        if self.show_help:
            ui.draw_help(out)
            return out
        if self.show_skeleton and hands:
            ui.draw_landmarks(out, hands, CONNECTIONS)
        if getattr(self.dispatcher, "scroll_active", False) and self.cursor is not None:
            ui.draw_scroll_wheel(
                out, self.cursor,
                direction=getattr(self.dispatcher, "scroll_direction", 0),
                offset=getattr(self.dispatcher, "scroll_offset", 0.0),
            )
        if self.message and time.time() > self._msg_until:
            self.message = ""
        ui.draw_status(
            out, gesture=self.gesture, paused=self.dispatcher.paused,
            enabled=self.dispatcher.enabled, backend=self.backend.name,
            last_action=self.dispatcher.last_action, cursor=self.dispatcher.cursor_pos,
            detect_ms=self.tracker.detect_ms, message=self.message,
            hand_side=getattr(self, "hand_side", "—"), fingers=getattr(self, "fingers", ""),
        )
        return out

    # ---------- адаптивная частота детекции ----------
    def _release_native_adapt(self) -> None:
        handle = getattr(self, "_native_adapt", None)
        if handle is not None:
            _native.adapt_destroy(handle)
            self._native_adapt = None

    def step_adapt(self, frame_ms: float) -> None:
        if not self.adaptive:
            self._release_native_adapt()
            return
        if _native.RUST_AVAILABLE and self.target_fps != 0:
            handle = self._native_adapt
            if handle is None:
                handle = _native.adapt_create(
                    True, self.target_fps, self._base_every, self.max_every,
                    self.tracker.detect_every_n, self._slow_streak, self._fast_streak,
                )
                self._native_adapt = handle
            self._slow_streak, self._fast_streak, every, action = _native.adapt_call(
                handle, frame_ms, self.tracker.detect_every_n,
            )
            self.tracker.detect_every_n = every
            if action > 0:
                self.notify(f"нагрузка: детекция 1/{every}")
            return
        self._release_native_adapt()
        self._adapt_python(frame_ms)

    def _adapt_python(self, frame_ms: float) -> None:
        budget = 1000.0 / self.target_fps
        if frame_ms > budget * 1.25:
            self._slow_streak += 1
            self._fast_streak = 0
        elif frame_ms < budget * 0.6:
            self._fast_streak += 1
            self._slow_streak = 0
        else:
            self._slow_streak = self._fast_streak = 0
        if self._slow_streak >= 15 and self.tracker.detect_every_n < self.max_every:
            self.tracker.detect_every_n += 1
            self._slow_streak = 0
            self.notify(f"нагрузка: детекция 1/{self.tracker.detect_every_n}")
        elif self._fast_streak >= 90 and self.tracker.detect_every_n > self._base_every:
            self.tracker.detect_every_n -= 1
            self._fast_streak = 0

    # ---------- главный цикл ----------
    def run(self) -> None:
        if self.preview:
            cv2.namedWindow(self.window_title, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_title, self.w, self.h)
        try:
            while self.running and self.cap.isOpened():
                ok, frame = (self.cap.wait_new() if hasattr(self.cap, "wait_new")
                             else self.cap.read())
                if not ok or frame is None:
                    break
                now = time.perf_counter()
                dt = now - self._last_t
                self._last_t = now
                if dt > 0:
                    self._fps_hist.append(1.0 / dt)
                t0 = time.perf_counter()
                out = self.step(Frame(frame, int((now - self._t0) * 1000), dt))
                self.frame_ms = (time.perf_counter() - t0) * 1000.0
                self.step_adapt(self.frame_ms)
                if self.preview:
                    cv2.imshow(self.window_title, out)
                    k = cv2.waitKey(1) & 0xFF
                    if k != 255:
                        self.handle_key(k)
        finally:
            self.close()

    def close(self) -> None:
        self._release_native_adapt()
        try:
            if self.tracker is not None:
                self.tracker.close()
        except Exception as e:
            logger.warning("Ошибка закрытия трекера: %s", e)
        try:
            if self.cap is not None:
                self.cap.release()
        except Exception as e:
            logger.warning("Ошибка закрытия камеры: %s", e)
        try:
            if self.preview:
                cv2.destroyAllWindows()
        except Exception:
            pass
