"""Сглаживание координат: EMA и адаптивный фильтр 1-Euro (уровень 0)."""
from __future__ import annotations

import math
from dataclasses import dataclass


class LowPass:
    def __init__(self) -> None:
        self.y: float | None = None

    def __call__(self, x: float, alpha: float) -> float:
        if self.y is None:
            self.y = x
        else:
            self.y = alpha * x + (1.0 - alpha) * self.y
        return self.y

    def reset(self) -> None:
        self.y = None


class OneEuroFilter:
    """Адаптивный фильтр: сильно сглаживает медленное дрожание,
    почти не вносит задержку на быстром движении."""

    def __init__(self, freq: float = 30.0, min_cutoff: float = 1.0,
                 beta: float = 0.0, d_cutoff: float = 1.0) -> None:
        self.freq = freq
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x = LowPass()
        self._dx = LowPass()
        self._last: float | None = None

    @staticmethod
    def _alpha(cutoff: float, freq: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        te = 1.0 / max(freq, 1e-6)
        return 1.0 / (1.0 + tau / te)

    def __call__(self, x: float, dt: float | None = None) -> float:
        if dt and dt > 0:
            self.freq = 1.0 / dt
        prev = self._last if self._last is not None else x
        dx = (x - prev) * self.freq
        edx = self._dx(dx, self._alpha(self.d_cutoff, self.freq))
        cutoff = self.min_cutoff + self.beta * abs(edx)
        out = self._x(x, self._alpha(cutoff, self.freq))
        self._last = x
        return out

    def reset(self) -> None:
        self._x.reset()
        self._dx.reset()
        self._last = None


@dataclass
class PointSmoother:
    """Сглаживание точки (x, y) + детект «телепорта» руки.

    Возвращает (x, y, jumped): jumped=True означает, что штрих нужно разорвать,
    иначе через весь экран протянется ложная прямая.
    """

    alpha: float = 0.4
    max_jump: float = 140.0
    use_one_euro: bool = True
    min_cutoff: float = 1.2
    beta: float = 0.03

    def __post_init__(self) -> None:
        self._fx = OneEuroFilter(min_cutoff=self.min_cutoff, beta=self.beta)
        self._fy = OneEuroFilter(min_cutoff=self.min_cutoff, beta=self.beta)
        self._ema_x = LowPass()
        self._ema_y = LowPass()
        self._prev: tuple[float, float] | None = None

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()
        self._ema_x.reset()
        self._ema_y.reset()
        self._prev = None

    def __call__(self, x: float, y: float, dt: float | None = None) -> tuple[float, float, bool]:
        jumped = False
        if self._prev is not None:
            if math.hypot(x - self._prev[0], y - self._prev[1]) > self.max_jump:
                jumped = True
                self.reset()
        self._prev = (x, y)

        if self.use_one_euro:
            sx = self._fx(x, dt)
            sy = self._fy(y, dt)
        else:
            sx = self._ema_x(x, self.alpha)
            sy = self._ema_y(y, self.alpha)
        return sx, sy, jumped
