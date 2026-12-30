"""Преобразование распознанных жестов в действия ОС.

Безопасность: мастер-выключатель `control.enabled`, пауза по удержанию
`pause_gesture`, задержка срабатывания (debounce в GestureRecognizer + trigger
в этом модуле), per-gesture cooldown и защита курсора от «телепорта» руки.
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .backends import ActionBackend

logger = logging.getLogger(__name__)

ACTION_TYPES = {
    "none", "cursor", "click", "double_click", "right_click",
    "key", "hotkey", "scroll", "scroll_follow", "command", "toggle_pause",
}


@dataclass(frozen=True)
class ActionResult:
    gesture: str
    kind: str
    description: str


def parse_action(gesture: str, raw: Any) -> dict[str, Any]:
    """Привести описание действия к словарю и проверить его корректность."""
    if isinstance(raw, str):
        text = raw.strip().lower()
        if text.startswith("key:"):
            spec: dict[str, Any] = {"type": "key", "key": text[4:].strip()}
        elif text.startswith("hotkey:"):
            spec = {"type": "hotkey", "keys": [k.strip() for k in text[7:].split("+") if k.strip()]}
        elif text.startswith("command:"):
            spec = {"type": "command", "cmd": text[8:].strip()}
        else:
            spec = {"type": text}
    elif isinstance(raw, dict):
        spec = dict(raw)
    else:
        raise ValueError(f"actions.{gesture}: ожидается строка или словарь, получено {type(raw).__name__}")

    kind = str(spec.get("type", "none")).strip().lower()
    if kind not in ACTION_TYPES:
        raise ValueError(f"actions.{gesture}: неизвестный тип '{kind}' (допустимы: {sorted(ACTION_TYPES)})")
    spec["type"] = kind
    if kind == "key" and not spec.get("key"):
        raise ValueError(f"actions.{gesture}: для key нужен параметр key")
    if kind == "hotkey" and not spec.get("keys"):
        raise ValueError(f"actions.{gesture}: для hotkey нужен параметр keys")
    if kind == "scroll":
        spec.setdefault("direction", "down")
        spec.setdefault("amount", 3)
        if spec["direction"] not in ("up", "down"):
            raise ValueError(f"actions.{gesture}: direction должен быть up или down")
    if kind == "scroll_follow":
        spec.setdefault("px_per_click", 32)
        try:
            px = float(spec["px_per_click"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"actions.{gesture}: px_per_click должен быть числом") from exc
        if px <= 0:
            raise ValueError(f"actions.{gesture}: px_per_click должен быть положительным")
        spec["px_per_click"] = px
    return spec


class ActionDispatcher:
    """Привязка жестов к действиям + состояния паузы, курсора и cooldown."""

    def __init__(self, cfg, backend: ActionBackend, events=None) -> None:
        self.cfg = cfg
        self.backend = backend
        self.events = events
        self.enabled = bool(cfg.get("control.enabled", True))
        self.trigger = str(cfg.get("control.trigger", "edge")).lower()
        if self.trigger not in ("edge", "hold"):
            raise ValueError(f"control.trigger должен быть edge или hold, получено {self.trigger}")
        self.hold_frames = max(1, int(cfg.get("control.hold_frames", 6)))
        self.cooldown_sec = max(0.0, float(cfg.get("control.cooldown_sec", 0.6)))
        self.pause_gesture = str(cfg.get("control.pause_gesture", "fist") or "").strip().lower() or None
        self.pause_hold_sec = max(0.1, float(cfg.get("control.pause_hold_sec", 1.5)))
        self.cursor_cfg = {
            k: cfg.get(f"control.cursor.{k}")
            for k in ("enabled", "mode", "gesture", "smoothing", "deadzone_px",
                      "screen_margin", "max_speed_px_s")
        }
        self.actions = {
            str(g).lower(): parse_action(str(g), raw)
            for g, raw in (cfg.get("actions", {}) or {}).items()
        }

        self.paused = False
        self.last_action = ""
        self.cursor_pos: tuple[int, int] | None = None
        self.history: list[ActionResult] = []
        self._maxlen = max(1, int(cfg.get("log.maxlen", 100)))
        self._log_file: Path | None = None
        raw_file = cfg.get("log.file")
        if raw_file:
            self._log_file = cfg.path("log.file", raw_file)
            self._log_file.parent.mkdir(parents=True, exist_ok=True)

        self._last_fire: dict[str, float] = {}
        self._active_gesture: str | None = None
        self._active_frames = 0
        self._hold_fired = False
        self._pause_time = 0.0
        self._pause_toggled = False
        self._cursor_ema: tuple[float, float] | None = None
        self._last_screen_pos: tuple[float, float] | None = None
        self._scroll_gesture: str | None = None
        self._scroll_y: float | None = None
        self._scroll_residual = 0.0
        self.scroll_active = False
        self.scroll_direction = 0      # +1 вверх, -1 вниз
        self.scroll_offset = 0.0       # -1..1: остаток движения до следующего щелчка

    # ---------- внутренние помощники ----------
    def _record(self, result: ActionResult, now: float) -> None:
        self.last_action = result.description
        self.history.append(result)
        if len(self.history) > self._maxlen:
            del self.history[:-self._maxlen]
        if self.events is not None:
            self.events.add("action", result.description)
        logger.info("жест %s → %s", result.gesture, result.description)
        if self._log_file is not None:
            entry = {
                "t": round(now, 3), "iso": datetime.now().isoformat(timespec="milliseconds"),
                "gesture": result.gesture, "kind": result.kind, "description": result.description,
            }
            with self._log_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _update_cursor(self, cursor: tuple[float, float], frame_size: tuple[int, int],
                       gesture: str, jumped: bool, dt: float = 0.0) -> None:
        c = self.cursor_cfg
        fw, fh = frame_size
        if not c["enabled"] or cursor is None or fw <= 0 or fh <= 0:
            return
        if c["mode"] == "gesture" and gesture != c["gesture"]:
            return
        sw, sh = self.backend.screen_size()
        margin = max(0.0, min(0.45, float(c["screen_margin"])))
        tx = (margin + (cursor[0] / fw) * (1 - 2 * margin)) * sw
        ty = (margin + (cursor[1] / fh) * (1 - 2 * margin)) * sh
        tx = max(0.0, min(sw - 1.0, tx))
        ty = max(0.0, min(sh - 1.0, ty))

        if jumped:
            self._cursor_ema = None
            return

        alpha = max(0.01, min(1.0, float(c["smoothing"])))
        if dt and dt > 0:
            # Тот же отклик при 30/60/120 FPS: alpha в конфиге — доля за кадр 30 FPS.
            alpha = 1.0 - (1.0 - alpha) ** (min(dt, 0.25) * 30.0)
        if self._cursor_ema is None:
            self._cursor_ema = (tx, ty)
        else:
            ex, ey = self._cursor_ema
            nx, ny = ex + alpha * (tx - ex), ey + alpha * (ty - ey)
            max_speed = c.get("max_speed_px_s")
            if max_speed is not None and dt and dt > 0:
                # Не даём курсору «перепрыгивать» к новой точке детекции за один кадр.
                limit = max(0.0, float(max_speed)) * min(dt, 0.25)
                dx, dy = nx - ex, ny - ey
                dist = math.hypot(dx, dy)
                if limit > 0 and dist > limit:
                    nx, ny = ex + dx * (limit / dist), ey + dy * (limit / dist)
            self._cursor_ema = (nx, ny)
        x, y = self._cursor_ema
        deadzone = max(0.0, float(c["deadzone_px"]))
        if self._last_screen_pos and math.hypot(x - self._last_screen_pos[0],
                                                y - self._last_screen_pos[1]) < deadzone:
            return
        self.backend.move_to(round(x), round(y))
        self._last_screen_pos = (x, y)
        self.cursor_pos = (round(x), round(y))

    def _reset_scroll(self) -> None:
        self._scroll_gesture = None
        self._scroll_y = None
        self._scroll_residual = 0.0
        self.scroll_active = False
        self.scroll_direction = 0
        self.scroll_offset = 0.0

    def _scroll_follow(self, gesture: str, spec: dict[str, Any],
                       cursor: tuple[float, float] | None, jumped: bool) -> None:
        """Прокрутка движением руки: рука вверх — страница вверх, вниз — вниз."""
        if cursor is None or jumped or self._scroll_gesture != gesture or self._scroll_y is None:
            self.scroll_active = cursor is not None and not jumped
            self.scroll_direction = 0
            self.scroll_offset = 0.0
            self._scroll_gesture = gesture if cursor is not None and not jumped else None
            self._scroll_y = float(cursor[1]) if cursor is not None and not jumped else None
            self._scroll_residual = 0.0
            return

        dy = float(cursor[1]) - self._scroll_y
        self._scroll_y = float(cursor[1])
        self.scroll_active = True
        if dy < 0:
            self.scroll_direction = 1
        elif dy > 0:
            self.scroll_direction = -1
        self._scroll_residual += dy
        px = float(spec.get("px_per_click", 32))
        if px <= 0:
            return
        clicks = int(-self._scroll_residual / px)   # рука вниз (dy>0) -> прокрутка вниз (clicks<0)
        if clicks:
            self._scroll_residual += clicks * px
            self.backend.scroll(clicks)
            self.scroll_direction = 1 if clicks > 0 else -1
            self.last_action = "прокрутка вниз" if clicks < 0 else "прокрутка вверх"
            logger.debug("жест %s -> прокрутка %s", gesture, clicks)
        self.scroll_offset = max(-1.0, min(1.0, self._scroll_residual / px))

    def _execute(self, gesture: str, spec: dict[str, Any], now: float) -> ActionResult | None:
        kind = spec["type"]
        if kind == "none" or kind == "cursor":
            return None
        if kind == "click":
            self.backend.click("left", 1)
            desc = "клик левой кнопкой"
        elif kind == "double_click":
            self.backend.click("left", 2)
            desc = "двойной клик"
        elif kind == "right_click":
            self.backend.click("right", 1)
            desc = "клик правой кнопкой"
        elif kind == "key":
            key = str(spec["key"])
            self.backend.key(key)
            desc = f"клавиша {key}"
        elif kind == "hotkey":
            keys = [str(k) for k in spec["keys"]]
            self.backend.hotkey(keys)
            desc = "горячие клавиши " + "+".join(keys)
        elif kind == "scroll":
            amount = abs(int(spec.get("amount", 3)))
            direction = spec.get("direction", "down")
            self.backend.scroll(amount if direction == "up" else -amount)
            desc = f"прокрутка {direction}"
        elif kind == "command":
            cmd = str(spec.get("cmd", "")).strip()
            if not cmd:
                return None
            self.backend.command(cmd)
            desc = f"команда: {cmd}"
        elif kind == "toggle_pause":
            self.paused = not self.paused
            self._active_gesture = None
            self._cursor_ema = None
            desc = "пауза" if self.paused else "продолжить"
        else:
            return None

        result = ActionResult(gesture, kind, desc)
        self._record(result, now)
        return result

    # ---------- публичный API ----------
    def process(self, gesture: str, *, hand=None,
                cursor: tuple[float, float] | None = None,
                frame_size: tuple[int, int] = (0, 0),
                dt: float = 0.0, now: float = 0.0,
                jumped: bool = False) -> list[ActionResult]:
        """Обработать состояние одного кадра; вернуть список выполненных действий."""
        gesture = str(gesture or "none").lower()

        # Пауза по удержанию работает даже когда управление уже на паузе.
        if self.pause_gesture and gesture == self.pause_gesture and hand is not None:
            self._pause_time += max(0.0, dt)
            if self._pause_time >= self.pause_hold_sec and not self._pause_toggled:
                self.paused = not self.paused
                self._pause_toggled = True
                self._active_gesture = None
                self._active_frames = 0
                self._hold_fired = False
                self._cursor_ema = None
                self._last_fire.clear()
                result = ActionResult(gesture, "toggle_pause",
                                      "пауза" if self.paused else "продолжить")
                self._record(result, now)
                return [result]
        else:
            self._pause_time = 0.0
            self._pause_toggled = False

        if not self.enabled or self.paused:
            self._reset_scroll()
            return []

        # Движение курсора — непрерывное действие, не попадает в журнал срабатываний.
        self._update_cursor(cursor, frame_size, gesture, jumped, dt)

        spec = self.actions.get(gesture)
        if spec is None or spec["type"] in ("none", "cursor"):
            self._reset_scroll()
            self._active_gesture = gesture if gesture != "none" else None
            self._active_frames = 0
            self._hold_fired = False
            return []

        if spec["type"] != "scroll_follow":
            self._reset_scroll()

        if spec["type"] == "scroll_follow":
            self._scroll_follow(gesture, spec, cursor, jumped)
            return []

        if gesture == "none":
            self._active_gesture = None
            self._active_frames = 0
            self._hold_fired = False
            return []

        if gesture != self._active_gesture:
            self._active_gesture = gesture
            self._active_frames = 1
            self._hold_fired = False
        else:
            self._active_frames += 1

        if self.trigger == "hold":
            if self._active_frames < self.hold_frames or self._hold_fired:
                return []
        elif self._active_frames != 1:   # edge: только первый кадр нового жеста
            return []

        cooldown = max(0.0, float(spec.get("cooldown_sec", self.cooldown_sec)))
        if now - self._last_fire.get(gesture, float("-inf")) < cooldown:
            return []

        result = self._execute(gesture, spec, now)
        if result is not None:
            self._last_fire[gesture] = now
            self._hold_fired = True
            return [result]
        return []

    def reset(self) -> None:
        """Сбросить состояния между сессиями/источниками."""
        self._active_gesture = None
        self._active_frames = 0
        self._hold_fired = False
        self._pause_time = 0.0
        self._pause_toggled = False
        self._cursor_ema = None
        self._last_screen_pos = None
        self._reset_scroll()
        self._last_fire.clear()
