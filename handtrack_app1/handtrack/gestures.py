"""Распознавание жестов: эвристики + дебаунс + опциональный MLP.

Названия жестов нейтральные (POINT, PINCH, FIST...), а не «кисть»/«ластик»:
приложение ничего не рисует, оно только распознаёт и сообщает, что видит.

ВАЖНО: Все ошибки логируются для упрощения отладки.
"""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np

from . import _rust as _native
from .tracking import Hand

logger = logging.getLogger(__name__)


class Gesture(str, Enum):
    NONE = "none"
    POINT = "point"          # только указательный
    TWO = "two"              # указательный + средний (V)
    THREE = "three"          # три пальца
    PINCH = "pinch"          # щипок большой+указательный
    FIST = "fist"            # кулак
    OPEN = "open"            # раскрытая ладонь
    HORNS = "horns"          # указательный + мизинец («коза»)
    SHAKA = "shaka"          # большой + мизинец
    OK = "ok"                # кольцо большой+указательный, остальные подняты


# Человекочитаемые названия — выводятся в HUD и журнале наблюдения
GESTURE_LABELS: dict[str, str] = {
    "none": "нет жеста",
    "point": "указательный",
    "two": "два пальца",
    "three": "три пальца",
    "pinch": "щипок",
    "fist": "кулак",
    "open": "ладонь",
    "horns": "коза",
    "shaka": "шака",
    "ok": "окей",
}

HEURISTIC_TABLE: dict[tuple[int, ...], Gesture] = {
    (0, 1, 0, 0, 0): Gesture.POINT,
    (1, 1, 0, 0, 0): Gesture.POINT,
    (0, 1, 1, 0, 0): Gesture.TWO,
    (0, 1, 1, 1, 0): Gesture.THREE,
    (1, 1, 1, 0, 0): Gesture.THREE,
    (1, 1, 1, 1, 1): Gesture.OPEN,
    (0, 1, 1, 1, 1): Gesture.OPEN,
    (0, 0, 0, 0, 0): Gesture.FIST,
    (1, 0, 0, 0, 0): Gesture.FIST,
    (0, 1, 0, 0, 1): Gesture.HORNS,
    (1, 0, 0, 0, 1): Gesture.SHAKA,
}

GESTURE_ORDER = [g.value for g in Gesture if g is not Gesture.NONE]


class MLPGestureClassifier:
    """Крошечная нейросеть 63→64→N, обученная на собранных примерах.

    Инференс выполняется на Rust с NumPy-fallback; torch в рантайме не нужен.
    """

    def __init__(self, path: Path) -> None:
        data = np.load(path, allow_pickle=True)
        if _native.RUST_AVAILABLE:
            self.w1 = np.ascontiguousarray(data["w1"], dtype=np.float32)
            self.b1 = np.ascontiguousarray(data["b1"], dtype=np.float32)
            self.w2 = np.ascontiguousarray(data["w2"], dtype=np.float32)
            self.b2 = np.ascontiguousarray(data["b2"], dtype=np.float32)
            self.mean = np.ascontiguousarray(data["mean"], dtype=np.float32)
            self.std = np.ascontiguousarray(data["std"], dtype=np.float32)
        else:
            self.w1, self.b1 = data["w1"], data["b1"]
            self.w2, self.b2 = data["w2"], data["b2"]
            self.mean, self.std = data["mean"], data["std"]
        self.labels = [str(x) for x in data["labels"]]
        self.input_size = int(self.mean.size)
        self.hidden_size = int(self.b1.size)
        self.output_size = len(self.labels)
        if (self.w1.shape != (self.input_size, self.hidden_size)
                or self.w2.shape != (self.hidden_size, self.output_size)
                or self.b2.size != self.output_size or self.std.size != self.input_size):
            raise ValueError("Некорректные размеры MLP модели")

    def predict(self, feats: np.ndarray) -> tuple[str, float]:
        if _native.RUST_AVAILABLE:
            i, probability = _native.mlp_predict_best(
                feats, self.w1, self.b1, self.w2, self.b2, self.mean, self.std,
                self.input_size, self.hidden_size, self.output_size,
            )
            return self.labels[i], probability
        x = (feats - self.mean) / (self.std + 1e-6)
        h = np.maximum(0.0, x @ self.w1 + self.b1)
        logits = h @ self.w2 + self.b2
        e = np.exp(logits - logits.max())
        p = e / e.sum()
        i = int(p.argmax())
        return self.labels[i], float(p[i])


@dataclass
class GestureState:
    """Дебаунс: жест принимается, только если держится N кадров подряд.

    Убирает мусорные срабатывания в момент перехода между жестами.
    """

    debounce: int = 6
    _history: deque = field(default_factory=lambda: deque(maxlen=32))
    current: Gesture = Gesture.NONE
    _pending: Gesture = Gesture.NONE
    _count: int = 0
    changed: bool = False
    held_frames: int = 0

    def update(self, raw: Gesture) -> Gesture:
        self._history.append(raw)
        self.changed = False
        if raw == self.current:
            self._pending, self._count = raw, 0
            self.held_frames += 1
            return self.current
        if raw == self._pending:
            self._count += 1
        else:
            self._pending, self._count = raw, 1
        need = 2 if raw == Gesture.NONE else self.debounce
        if self._count >= need:
            self.current = raw
            self._count = 0
            self.changed = True
            self.held_frames = 0
        return self.current


class GestureRecognizer:
    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.pinch_on = float(cfg.get("gestures.pinch_on", 0.32))
        self.pinch_off = float(cfg.get("gestures.pinch_off", 0.42))
        self.min_proba = float(cfg.get("gestures.ml_min_proba", 0.65))
        self._pinching: dict[str, bool] = {}
        self.states: dict[str, GestureState] = {}
        self.debounce = int(cfg.get("gestures.debounce_frames", 6))
        self.model: MLPGestureClassifier | None = None
        if cfg.get("gestures.use_ml", True):
            p = cfg.path("gestures.ml_model_path", "models/gesture_mlp.npz")
            if p.exists():
                try:
                    self.model = MLPGestureClassifier(p)
                    logger.info(f"MLP модель жестов загружена из {p}")
                except ImportError as e:
                    logger.warning(f"Ошибка импорта для MLP модели: {e}")
                    self.model = None
                except FileNotFoundError as e:
                    logger.warning(f"Файл MLP модели не найден: {e}")
                    self.model = None
                except ValueError as e:
                    logger.warning(f"Некорректный формат MLP модели: {e}")
                    self.model = None
                except Exception as e:
                    logger.error(f"Ошибка загрузки MLP модели: {e}")
                    self.model = None
            else:
                logger.warning(f"Файл MLP модели не существует: {p}")

    def is_pinching(self, hand: Hand, key: str) -> bool:
        """Щипок с гистерезисом: разные пороги на сжатие и разжатие,
        иначе на границе состояние дребезжит."""
        d = hand.pinch_distance()
        was = self._pinching.get(key, False)
        now = d < self.pinch_on if not was else d < self.pinch_off
        self._pinching[key] = now
        return now

    def raw_gesture(self, hand: Hand, key: str) -> Gesture:
        if self.is_pinching(hand, key):
            return Gesture.PINCH

        if self.model is not None:
            label, proba = self.model.predict(hand.normalized())
            if proba >= self.min_proba:
                try:
                    return Gesture(label)
                except ValueError:
                    pass

        fingers = tuple(hand.fingers or [0, 0, 0, 0, 0])
        # кольцо (OK): большой и указательный сомкнуты, остальные подняты
        if fingers[2:] == (1, 1, 1) and hand.pinch_distance() < 0.45:
            return Gesture.OK
        return HEURISTIC_TABLE.get(fingers, Gesture.NONE)

    def update(self, hand: Hand | None, key: str = "main") -> Gesture:
        st = self.states.setdefault(key, GestureState(debounce=self.debounce))
        raw = Gesture.NONE if hand is None else self.raw_gesture(hand, key)
        return st.update(raw)

    def just_changed(self, key: str = "main") -> bool:
        st = self.states.get(key)
        return bool(st and st.changed)

    def held_frames(self, key: str = "main") -> int:
        st = self.states.get(key)
        return st.held_frames if st else 0
