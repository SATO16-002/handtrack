"""Hand Tracker — приложение только для отслеживания рук.

Ничего не рисует и не редактирует: детектирует кисти, распознаёт жесты,
показывает телеметрию и ведёт журнал событий. Никакого холста, палитры
инструментов и радиального меню.

ВАЖНО: Приложение включает обработку ошибок и логирование для упрощения
отладки. Все критические операции защищены от некорректных данных.
"""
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
from .camera import CameraStream
from .config import Config
from .filters import PointSmoother
from .gestures import GESTURE_LABELS, Gesture, GestureRecognizer
from .pose import PoseTracker
from .tracking import CONNECTIONS, HandTracker

logger = logging.getLogger(__name__)


_RU_HAND = {"Right": "Правая", "Left": "Левая"}
_RU_SHORT = {"Right": "Пр", "Left": "Лв"}


@dataclass
class Frame:
    bgr: np.ndarray
    ts_ms: int
    dt: float


class EventLog:
    """Хронология распознанного: появление рук, смена жестов, потеря трекинга."""

    def __init__(self, maxlen: int = 200) -> None:
        self.items: deque[tuple[float, str, str]] = deque(maxlen=maxlen)
        self.total = 0

    def add(self, kind: str, text: str) -> None:
        self.items.append((time.time(), kind, text))
        self.total += 1

    def recent(self, n: int = 8) -> list[tuple[float, str, str]]:
        return list(self.items)[-n:]

    def clear(self) -> None:
        self.items.clear()
        self.total = 0

    def to_list(self) -> list[dict]:
        return [{"t": round(ts, 3), "kind": k, "text": v} for ts, k, v in self.items]


class HandTrackerApp:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.cap = None
        self.h = 0
        self.w = 0
        
        try:
            self.cap = self._open_capture()
            if self.cap is None:
                raise RuntimeError("Не удалось открыть камеру. Проверьте camera.index в config.yaml.")
            
            ok, frame = self.cap.read()
            if not ok or frame is None:
                raise RuntimeError("Камера не отдала кадр. Проверьте camera.index в config.yaml.")
            
            # Проверка корректности кадра
            if len(frame.shape) != 3 or frame.shape[2] != 3:
                raise RuntimeError(f"Некорректный формат кадра: shape={frame.shape}")
            
            self.h, self.w = frame.shape[:2]
            logger.info(f"Камера инициализирована: {self.w}x{self.h}")
            
            # Инициализация трекеров с обработкой ошибок
            try:
                self.tracker = HandTracker(cfg)
                logger.info("HandTracker успешно инициализирован")
            except Exception as e:
                logger.error(f"Ошибка инициализации HandTracker: {e}")
                raise RuntimeError(f"Не удалось инициализировать трекинг рук: {e}")
            
            try:
                self.pose_tracker = PoseTracker(cfg)
                logger.info("PoseTracker успешно инициализирован")
            except Exception as e:
                logger.warning(f"Ошибка инициализации PoseTracker: {e}")
                # PoseTracker не критичен, продолжаем без него
                self.pose_tracker = None
            
            try:
                self.gestures = GestureRecognizer(cfg)
                logger.info("GestureRecognizer успешно инициализирован")
            except Exception as e:
                logger.error(f"Ошибка инициализации GestureRecognizer: {e}")
                raise RuntimeError(f"Не удалось инициализировать распознаватель жестов: {e}")
            
        except Exception as e:
            logger.error(f"Ошибка инициализации камеры: {e}")
            if self.cap is not None:
                try:
                    self.cap.release()
                except:
                    pass
            raise RuntimeError(f"Ошибка запуска приложения: {e}")

        self.events = EventLog(int(cfg.get("log.maxlen", 200)))

        self.smoothers: dict[str, PointSmoother] = {}

        # что показывать
        self.show_landmarks = bool(cfg.get("ui.show_landmarks", True))
        self.show_numbers = bool(cfg.get("ui.show_numbers", False))
        self.show_pose = bool(cfg.get("pose.enabled", True))
        self.show_joint_labels = bool(cfg.get("pose.show_labels", True))
        self.show_hud = bool(cfg.get("ui.show_hud", True))
        self.show_telemetry = bool(cfg.get("ui.show_telemetry", True))
        self.telemetry_side = str(cfg.get("ui.telemetry_side", "auto"))
        self.placer = ui.PanelPlacer(
            margin=float(cfg.get("ui.panel_margin", 0.15)),
            hold_frames=int(cfg.get("ui.panel_hold_frames", 45)),
            cooldown_frames=int(cfg.get("ui.panel_cooldown_frames", 90)),
        )
        self.show_help = False

        self.message, self._msg_until = "", 0.0
        self.hands_seen = 0
        self.pose = None
        self._pose_present = False
        self.gesture_map: dict[str, str] = {}
        self._prev_gestures: dict[str, Gesture] = {}
        self._prev_hand_keys: set[str] = set()
        self._first_seen: float | None = None
        self.tracked_time = 0.0

        self._fps_hist = deque(maxlen=30)
        self.frame_ms = 0.0
        self._last_t = time.perf_counter()
        self._t0 = time.perf_counter()
        self.out_dir = cfg.path("output.dir", "output")
        self.running = True
        self._last_frame = frame

        # адаптивная нагрузка
        self.adaptive = bool(cfg.get("perf.adaptive", True))
        self.target_fps = float(cfg.get("perf.target_fps", 30))
        self._slow_streak = 0
        self._fast_streak = 0
        self._base_every = max(1, int(cfg.get("tracking.detect_every_n", 1)))
        self.max_every = max(1, int(cfg.get("perf.max_detect_every", 3)))

    def _open_capture(self):
        """Поток захвата с очередью глубины 1: убирает задержку драйвера."""
        return CameraStream(self.cfg)

    def notify(self, text: str, secs: float = 1.2) -> None:
        self.message, self._msg_until = text, time.time() + secs

    # ---------- клавиатура ----------
    def handle_key(self, k: int) -> None:
        if k in (27, ord("q")):
            self.running = False
        elif k == ord("l"):
            self.show_landmarks = not self.show_landmarks
            self.notify("скелет включён" if self.show_landmarks else "скелет выключен")
        elif k == ord("n"):
            self.show_numbers = not self.show_numbers
            self.notify("номера точек включены" if self.show_numbers else "номера точек выключены")
        elif k == ord("u"):
            self.show_hud = not self.show_hud
        elif k == ord("e"):
            self.show_telemetry = not self.show_telemetry
        elif k == ord("p"):
            order = ["auto", "left", "right"]
            self.telemetry_side = order[(order.index(self.telemetry_side) + 1) % 3]
            self.placer.reset(self.telemetry_side == "left")
            sides = {"auto": "авто", "left": "слева", "right": "справа"}
            self.notify(f"панель: {sides[self.telemetry_side]}")
        elif k == ord("m"):
            self.cap.flip = not self.cap.flip
            self.notify("зеркало включено" if self.cap.flip else "зеркало выключено")
        elif k == ord("k"):
            self.show_pose = not self.show_pose
            if not self.show_pose:
                self.pose = None
                self._pose_present = False
            self.notify("корпус включён" if self.show_pose else "корпус выключен")
        elif k == ord("j"):
            self.show_joint_labels = not self.show_joint_labels
            self.notify("подписи суставов включены" if self.show_joint_labels
                        else "подписи суставов выключены")
        elif k == ord("c"):
            self.events.clear()
            self.notify("журнал очищен")
        elif k == ord("s"):
            self.save_snapshot()
        elif k == ord("h"):
            self.show_help = not self.show_help

    # ---------- сохранение ----------
    def save_snapshot(self) -> None:
        """Кадр наблюдения + журнал событий в JSON. Никаких рисунков."""
        ts = time.strftime("%Y%m%d_%H%M%S")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        png = self.out_dir / f"track_{ts}.png"
        cv2.imwrite(str(png), self._last_render)
        log = self.out_dir / f"events_{ts}.json"
        log.write_text(json.dumps({
            "saved": ts,
            "resolution": [self.w, self.h],
            "events": self.events.to_list(),
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        self.notify(f"сохранено: {png.name}", 2.0)

    # ---------- логика ----------
    def _hand_key(self, hand) -> str:
        return hand.handedness

    def _pointer(self, hand, dt: float) -> tuple[float, float]:
        """Сглаженная позиция кончика указательного пальца."""
        key = self._hand_key(hand)
        sm = self.smoothers.get(key)
        if sm is None:
            sm = PointSmoother(
                alpha=float(self.cfg.get("smoothing.alpha", 0.4)),
                max_jump=float(self.cfg.get("smoothing.max_jump", 140)),
                use_one_euro=bool(self.cfg.get("smoothing.one_euro", True)),
                min_cutoff=float(self.cfg.get("smoothing.min_cutoff", 1.2)),
                beta=float(self.cfg.get("smoothing.beta", 0.03)),
            )
            self.smoothers[key] = sm
        x, y = hand.index_tip
        sx, sy, _ = sm(x, y, dt)
        return sx, sy

    def step(self, frame: Frame) -> np.ndarray:
        """Обработка одного кадра: трекинг, распознавание жестов, обновление состояния.
        
        Возвращает обработанное изображение для отображения.
        """
        # Проверка входных данных
        if frame is None or frame.bgr is None:
            logger.warning("Получен пустой кадр")
            return np.zeros((self.h, self.w, 3), dtype=np.uint8) if self.h > 0 and self.w > 0 else np.zeros((480, 640, 3), dtype=np.uint8)
        
        img = frame.bgr
        self._last_frame = img
        
        try:
            hands = self.tracker.process(img, frame.ts_ms)
        except Exception as e:
            logger.error(f"Ошибка трекинга рук: {e}")
            hands = []
        
        self.hands_seen = len(hands) if hands is not None else 0

        try:
            if self.show_pose and self.pose_tracker is not None:
                # кисти передаём в позу: конец предплечья притягивается к ладони
                self.pose = self.pose_tracker.process(img, frame.ts_ms, hands=hands)
                present = self.pose is not None
                if present != self._pose_present:
                    self.events.add("hand" if present else "lost",
                                    "корпус в кадре" if present else "корпус потерян")
                    self._pose_present = present
            else:
                self.pose = None
        except Exception as e:
            logger.warning(f"Ошибка трекинга позы: {e}")
            self.pose = None

        keys = {self._hand_key(h) for h in hands}
        for gone in self._prev_hand_keys - keys:
            self.events.add("lost", f"{_RU_HAND[gone]} рука потеряна")
            self.smoothers.pop(gone, None)
            self.gesture_map.pop(gone, None)
            self._prev_gestures.pop(gone, None)
        for new in keys - self._prev_hand_keys:
            self.events.add("hand", f"{_RU_HAND[new]} рука обнаружена")
        self._prev_hand_keys = keys

        if hands:
            self._first_seen = self._first_seen or time.perf_counter()
            self.tracked_time = time.perf_counter() - self._first_seen
        else:
            self._first_seen = None
            self.tracked_time = 0.0

        cursor = None
        if hands:
            for hand in hands:
                try:
                    key = self._hand_key(hand)
                    if self.gestures is None:
                        logger.warning("GestureRecognizer не инициализирован")
                        continue
                        
                    g = self.gestures.update(hand, key=key)
                    if g is not None:
                        self.gesture_map[key] = g.value
                        if self._prev_gestures.get(key) is not g:
                            if g is not Gesture.NONE:      # "none" — это пауза, а не действие
                                try:
                                    pos_x, pos_y = hand.index_tip
                                    pos = f" ({int(pos_x)},{int(pos_y)})"
                                except (AttributeError, TypeError, ValueError):
                                    pos = ""
                                self.events.add(
                                    "gesture",
                                    f"{_RU_SHORT.get(key, key)}: {GESTURE_LABELS.get(g.value, g.value)}{pos}")
                            self._prev_gestures[key] = g

                    p = self._pointer(hand, frame.dt)
                    if cursor is None or key == "Right":
                        cursor = p
                except Exception as e:
                    logger.warning(f"Ошибка обработки руки {hand.handedness if hasattr(hand, 'handedness') else 'unknown'}: {e}")
                    continue

        # жесты рук, пропавших из кадра, обнуляем через распознаватель
        for key in list(self.gestures.states):
            if key not in keys:
                self.gestures.update(None, key=key)

        self.cursor = cursor
        return self.render(img, hands, cursor)

    # ---------- отрисовка ----------
    def render(self, img, hands, cursor) -> np.ndarray:
        """Отрисовка интерфейса поверх кадра."""
        out = img.copy() if img is not None else np.zeros((self.h, self.w, 3), dtype=np.uint8)
        
        try:
            if self.pose is not None and self.show_pose:
                min_vis = self.pose_tracker.min_visibility if self.pose_tracker is not None else 0.6
                ui.draw_pose(out, self.pose, labels=self.show_joint_labels,
                             min_vis=min_vis)
        except Exception as e:
            logger.warning(f"Ошибка отрисовки позы: {e}")
        
        try:
            if self.show_landmarks and hands:
                ui.draw_landmarks(out, hands, CONNECTIONS, numbers=self.show_numbers)
        except Exception as e:
            logger.warning(f"Ошибка отрисовки landmarks: {e}")

        if self.message and time.time() > self._msg_until:
            self.message = ""

        try:
            if self.show_telemetry and not self.show_help:
                left = self.placer.update(ui.focus_x(hands, self.pose), out.shape[1])
                ui.draw_telemetry(out, hands=hands, gestures=self.gesture_map,
                                  events=self.events.items, total=self.events.total,
                                  cursor=cursor, side=self.telemetry_side,
                                  pose=self.pose, left=left)
        except Exception as e:
            logger.warning(f"Ошибка отрисовки телеметрии: {e}")
        
        try:
            if self.show_hud and not self.show_help:
                # Безопасное вычисление FPS
                fps = 0.0
                if self._fps_hist:
                    try:
                        if _native.RUST_AVAILABLE:
                            fps = _native.fps_mean(np.asarray(self._fps_hist, dtype=np.float64))
                        else:
                            fps_values = [x for x in self._fps_hist if x is not None and np.isfinite(x)]
                            if fps_values:
                                fps = float(np.mean(fps_values))
                    except Exception as e:
                        logger.warning(f"Ошибка вычисления FPS: {e}")
                
                main = self.gesture_map.get("Right") or self.gesture_map.get("Left") or "none"
                
                pose_ms = None
                if self.show_pose and self.pose_tracker is not None:
                    pose_ms = self.pose_tracker.detect_ms
                
                ui.draw_hud(out, 
                           hands_count=len(hands) if hands is not None else 0, 
                           gesture=main, 
                           fps=fps,
                           detect_ms=self.tracker.detect_ms if hasattr(self.tracker, 'detect_ms') else 0.0,
                           frame_ms=self.frame_ms,
                           message=self.message, 
                           tracked_time=self.tracked_time,
                           pose_ms=pose_ms,
                           pose_ok=self.pose is not None)
        except Exception as e:
            logger.warning(f"Ошибка отрисовки HUD: {e}")
        
        try:
            if self.show_help:
                ui.draw_help(out)
        except Exception as e:
            logger.warning(f"Ошибка отрисовки справки: {e}")
        
        self._last_render = out
        return out

    # ---------- производительность ----------
    def _release_native_adapt(self) -> None:
        handle = getattr(self, "_native_adapt", None)
        if handle is not None:
            _native.adapt_destroy(handle)
            self._native_adapt = None

    def _adapt(self, frame_ms: float) -> None:
        if not self.adaptive:
            self._release_native_adapt()
            return
        handle = getattr(self, "_native_adapt", None)
        if _native.RUST_AVAILABLE and self.target_fps != 0:
            if handle is None:
                handle = _native.adapt_create(
                    True, self.target_fps, self._base_every, self.max_every,
                    self.tracker.detect_every_n, self._slow_streak, self._fast_streak,
                )
                self._native_adapt = handle
            slow, fast, every, action = _native.adapt_call(
                handle, frame_ms, self.tracker.detect_every_n,
            )
            self._slow_streak, self._fast_streak = slow, fast
            self.tracker.detect_every_n = every
            if action > 0:
                self.notify(f"нагрузка: детекция 1/{self.tracker.detect_every_n}")
            return
        self._release_native_adapt()
        self._adapt_python(frame_ms)

    def _adapt_python(self, frame_ms: float) -> None:
        """Original Python state machine, also used as the native fallback."""
        if not self.adaptive:
            return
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

    # ---------- цикл ----------
    def run(self) -> None:
        win = "Отслеживание рук"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, self.w, self.h)
        try:
            while self.running and self.cap.isOpened():
                ok, frame = self.cap.wait_new() if hasattr(self.cap, "wait_new") \
                    else self.cap.read()
                if not ok or frame is None:
                    break
                now = time.perf_counter()
                dt = now - self._last_t
                self._last_t = now
                if dt > 0:
                    self._fps_hist.append(1.0 / dt)
                t_step = time.perf_counter()
                out = self.step(Frame(frame, int((now - self._t0) * 1000), dt))
                self.frame_ms = (time.perf_counter() - t_step) * 1000.0
                self._adapt(self.frame_ms)
                cv2.imshow(win, out)
                k = cv2.waitKey(1) & 0xFF
                if k != 255:
                    self.handle_key(k)
        finally:
            self.close()

    def __del__(self) -> None:
        try:
            self._release_native_adapt()
        except Exception:
            pass

    def close(self) -> None:
        """Закрытие всех ресурсов приложения."""
        self._release_native_adapt()
        logger.info("Закрытие приложения HandTracker")
        
        try:
            if hasattr(self, 'tracker') and self.tracker is not None:
                self.tracker.close()
                logger.info("HandTracker закрыт")
        except Exception as e:
            logger.warning(f"Ошибка при закрытии HandTracker: {e}")
        
        try:
            if hasattr(self, 'pose_tracker') and self.pose_tracker is not None:
                self.pose_tracker.close()
                logger.info("PoseTracker закрыт")
        except Exception as e:
            logger.warning(f"Ошибка при закрытии PoseTracker: {e}")
        
        try:
            if hasattr(self, 'cap') and self.cap is not None:
                self.cap.release()
                logger.info("Камера закрыта")
        except Exception as e:
            logger.warning(f"Ошибка при закрытии камеры: {e}")
        
        try:
            cv2.destroyAllWindows()
            logger.info("Окна OpenCV закрыты")
        except Exception as e:
            logger.warning(f"Ошибка при закрытии окон OpenCV: {e}")
        
        logger.info("Приложение успешно закрыто")
