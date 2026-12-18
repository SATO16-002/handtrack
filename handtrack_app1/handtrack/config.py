"""Загрузка конфигурации из YAML с дефолтами.

ВАЖНО: Все ошибки загрузки конфигурации логируются для упрощения отладки.
"""
from __future__ import annotations

import copy
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from . import _rust as _native

logger = logging.getLogger(__name__)

DEFAULTS: dict[str, Any] = {
    "camera": {
        "index": 0,
        "width": 1280,
        "height": 720,
        "source": None,        # путь к видеофайлу вместо камеры (для тестов)
        "threaded": True,      # захват в потоке: свежий кадр без очереди драйвера
        "mjpg": True,          # MJPG вместо YUYV: на 720p это 10 -> 30 fps
        "flip": True,
        "fps": 30,
        "backend": "auto",
        "auto_exposure": True,
        "exposure": None,
    },
    "tracking": {
        "max_hands": 2,
        "detection_confidence": 0.6,
        "tracking_confidence": 0.5,
        "model_path": "models/hand_landmarker.task",
        "detect_every_n": 1,   # детекция каждый N-й кадр
        "threaded": True,      # детекция в отдельном потоке
    },
    "smoothing": {
        "alpha": 0.4,
        "max_jump": 140,
        "one_euro": True,
        "min_cutoff": 1.2,
        "beta": 0.03,
    },
    "pose": {
        "enabled": True,
        "model_path": "models/pose_landmarker_full.task",
        "fallback_model_path": "models/pose_landmarker_lite.task",
        "detect_every_n": 2,       # корпус движется медленно, можно реже кистей
        "threaded": True,
        "detection_confidence": 0.6,
        "tracking_confidence": 0.6,
        "min_visibility": 0.6,     # порог видимости сустава
        "show_labels": True,       # подписи локтей и плеч
        "show_helpers": True,      # шея, грудь, середины плеча и предплечья
        "fuse_hands": True,        # притягивать запястье позы к ладони
        "smooth_min_cutoff": 0.8,  # 1-Euro: меньше — сильнее сглаживание
        "smooth_beta": 0.02,
    },
    "gestures": {
        "debounce_frames": 6,
        "pinch_on": 0.32,
        "pinch_off": 0.42,
        "use_ml": True,
        "ml_model_path": "models/gesture_mlp.npz",
        "ml_min_proba": 0.65,
    },
    "ui": {
        "show_landmarks": True,
        "show_numbers": False,
        "show_hud": True,
        "show_telemetry": True,
        "telemetry_side": "auto",
        "panel_margin": 0.15,          # мёртвая зона у центра, доля ширины
        "panel_hold_frames": 45,       # столько кадров держится новое решение
        "panel_cooldown_frames": 90,   # пауза после переезда панели
    },
    "log": {
        "maxlen": 200,
    },
    "output": {
        "dir": "output",
    },
    "perf": {
        "adaptive": True,
        "target_fps": 30,
        "max_detect_every": 3,
    },
    "debug": {
        "profile": True,
    },
}


def _deep_merge_python(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge_python(out[k], v)
        else:
            out[k] = v
    return out


def _json_compatible(value: Any) -> bool:
    """Whether Rust can preserve the value without changing its Python type."""
    if value is None or type(value) in (str, bool, int):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is list:
        return all(_json_compatible(item) for item in value)
    if type(value) is dict:
        return all(type(key) is str and _json_compatible(item) for key, item in value.items())
    return False


def _deep_merge(base: dict, override: dict) -> dict:
    if (not _native.RUST_AVAILABLE or type(base) is not dict
            or type(override) is not dict or not _json_compatible(base)
            or not _json_compatible(override)):
        return _deep_merge_python(base, override)
    try:
        return _native.config_deep_merge(base, override)
    except Exception as exc:
        # YAML can contain Python-specific values and the native representation
        # is deliberately limited to JSON-compatible dictionaries.
        logger.warning(f"Rust configuration merge unavailable; using Python: {exc}")
        return _deep_merge_python(base, override)


@dataclass
class Config:
    data: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(DEFAULTS))
    root: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        root = Path(__file__).resolve().parent.parent
        data = copy.deepcopy(DEFAULTS)
        
        if path:
            try:
                p = Path(path)
                if not p.is_absolute():
                    p = root / p
                
                logger.debug(f"Попытка загрузки конфигурации из: {p}")
                
                if p.exists():
                    try:
                        with open(p, "r", encoding="utf-8") as f:
                            loaded_data = yaml.safe_load(f)
                            if loaded_data is not None:
                                data = _deep_merge(data, loaded_data)
                                logger.info(f"Конфигурация успешно загружена из {p}")
                            else:
                                logger.warning(f"Файл конфигурации {p} пуст или содержит только комментарии")
                    except yaml.YAMLError as e:
                        logger.error(f"Ошибка синтаксиса YAML в файле {p}: {e}")
                        raise
                    except UnicodeDecodeError as e:
                        logger.error(f"Ошибка кодировки файла {p}: {e}")
                        raise
                    except Exception as e:
                        logger.error(f"Ошибка чтения файла конфигурации {p}: {e}")
                        raise
                else:
                    logger.warning(f"Файл конфигурации не найден: {p}. Используются значения по умолчанию.")
            except Exception as e:
                logger.error(f"Ошибка обработки пути конфигурации {path}: {e}")
                raise
        else:
            logger.info("Путь к конфигурации не указан, используются значения по умолчанию")
        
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
        if _native.RUST_AVAILABLE and isinstance(raw, (str, Path)):
            try:
                return _native.config_path(self.root, raw)
            except Exception as exc:
                logger.warning(f"Rust path resolution unavailable; using Python: {exc}")
        p = Path(raw)
        return p if p.is_absolute() else self.root / p

    def __getitem__(self, key: str) -> Any:
        return self.data[key]
