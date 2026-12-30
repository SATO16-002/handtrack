"""Загрузка конфигурации из YAML с дефолтами.

DEFAULTS — единственный источник значений по умолчанию; config.yaml содержит
полный набор тех же ключей для настройки пользователем (проверяется тестом).
"""
from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

DEFAULTS: dict[str, Any] = {
    "camera": {
        "index": 0,
        "width": 1280,
        "height": 720,
        "source": None,
        "threaded": True,
        "mjpg": True,
        "flip": True,
        "fps": 30,
        "backend": "auto",
        "auto_exposure": True,
        "exposure": None,
    },
    "tracking": {
        "max_hands": 1,
        "detection_confidence": 0.6,
        "tracking_confidence": 0.5,
        "model_path": "models/hand_landmarker.task",
        "detect_every_n": 1,
        "threaded": True,
        "mirrored": True,
    },
    "smoothing": {
        "alpha": 0.25,
        "max_jump": 140,
        "one_euro": True,
        "min_cutoff": 0.9,
        "beta": 0.015,
    },
    "gestures": {
        "debounce_frames": 6,
        "pinch_on": 0.32,
        "pinch_off": 0.42,
        "use_ml": True,
        "ml_model_path": "models/gesture_mlp.npz",
        "ml_min_proba": 0.65,
    },
    "control": {
        "enabled": True,
        "backend": "auto",
        "hand": "auto",
        "trigger": "edge",
        "hold_frames": 6,
        "cooldown_sec": 0.6,
        "pause_gesture": "fist",
        "pause_hold_sec": 1.5,
        "preview": True,
        "window_title": "Жестовое управление ПК",
        "cursor": {
            "enabled": True,
            "mode": "always",
            "gesture": "point",
            "smoothing": 0.28,
            "deadzone_px": 9,
            "max_speed_px_s": 2600,
            "freeze_on_pinch": True,
            "pinch_freeze_sec": 0.18,
            "screen_margin": 0.02,
            "dry_screen": [1920, 1080],
        },
    },
    "actions": {
        "point": "cursor",
        "pinch": {"type": "click"},
        "two": {"type": "scroll_follow", "px_per_click": 32},
        "three": {"type": "key", "key": "left"},
        "open": {"type": "none"},
        "fist": {"type": "none"},
        "newtab": {"type": "hotkey", "keys": ["ctrl", "t"]},
        "ok": {"type": "command", "cmd": ""},
    },
    "log": {
        "maxlen": 100,
        "file": None,
    },
    "perf": {
        "adaptive": True,
        "target_fps": 30,
        "max_detect_every": 3,
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


@dataclass
class Config:
    data: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(DEFAULTS))
    root: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        root = Path(__file__).resolve().parent.parent
        data = copy.deepcopy(DEFAULTS)
        if path:
            p = Path(path)
            if not p.is_absolute():
                p = root / p
            if p.exists():
                with open(p, "r", encoding="utf-8") as f:
                    loaded = yaml.safe_load(f)
                if loaded is not None:
                    if not isinstance(loaded, dict):
                        raise ValueError(f"Конфигурация должна быть словарём: {p}")
                    data = _deep_merge(data, loaded)
                    logger.debug("Конфигурация загружена из %s", p)
            else:
                logger.warning("Файл конфигурации не найден: %s. Используются дефолты.", p)
        return cls(data=data, root=root)

    def get(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self.data
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def set(self, dotted: str, value: Any) -> None:
        parts = dotted.split(".")
        cur = self.data
        for part in parts[:-1]:
            cur = cur.setdefault(part, {})
        cur[parts[-1]] = value

    def path(self, dotted: str, default: Any = None) -> Path:
        raw = self.get(dotted, default)
        p = Path(raw)
        return p if p.is_absolute() else self.root / p

    def __getitem__(self, key: str) -> Any:
        return self.data[key]
