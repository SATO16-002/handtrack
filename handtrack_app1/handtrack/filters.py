"""Сглаживание координат: EMA, адаптивный 1-Euro и защита от «телепорта».

Численные ядра выполняются в Rust, когда собран native-модуль; иначе работает
Python/NumPy-реализация с тем же API.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from . import _rust as _native


class LowPass:
    def __init__(self) -> None:
        self.y: float | None = None
        self._native_handle = _native.lowpass_create() if _native.RUST_AVAILABLE else None

    def __call__(self, x: float, alpha: float) -> float:
        if self._native_handle is not None:
            self.y = _native.lowpass_call(self._native_handle, x, alpha)
            return self.y
        if self.y is None:
            self.y = x
        else:
            self.y = alpha * x + (1.0 - alpha) * self.y
        return self.y

    def reset(self) -> None:
        if self._native_handle is not None:
            _native.lowpass_reset(self._native_handle)
        self.y = None

    def close(self) -> None:
        handle = getattr(self, "_native_handle", None)
        if handle is not None:
            _native.lowpass_destroy(handle)
            self._native_handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class OneEuroFilter:
    """Адаптивный фильтр: сильно сглаживает медленное дрожание,
    почти не вносит задержку на быстром движении."""

    def __init__(self, freq: float = 30.0, min_cutoff: float = 1.0,
                 beta: float = 0.0, d_cutoff: float = 1.0) -> None:
        self.freq = freq
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._native_handle = (
            _native.one_euro_create(freq, min_cutoff, beta, d_cutoff)
            if _native.RUST_AVAILABLE else None
        )
        if self._native_handle is None:
            self._x = LowPass()
            self._dx = LowPass()
            self._last: float | None = None
        else:
            self._x = None
            self._dx = None
            self._last = None

    @staticmethod
    def _alpha(cutoff: float, freq: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        te = 1.0 / max(freq, 1e-6)
        return 1.0 / (1.0 + tau / te)

    def __call__(self, x: float, dt: float | None = None) -> float:
        if self._native_handle is not None:
            if dt and dt > 0:
                self.freq = 1.0 / dt
            return _native.one_euro_call(self._native_handle, x, dt)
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
        if self._native_handle is not None:
            _native.one_euro_reset(self._native_handle)
        else:
            self._x.reset()
            self._dx.reset()
            self._last = None

    def close(self) -> None:
        handle = getattr(self, "_native_handle", None)
        if handle is not None:
            _native.one_euro_destroy(handle)
            self._native_handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


@dataclass
class PointSmoother:
    """Сглаживание точки (x, y) + детект «телепорта» руки.

    Возвращает (x, y, jumped): jumped=True означает, что рука появилась в
    другом месте кадра (например, после потери трекинга) — курсор нельзя
    резко перебрасывать в новую точку.
    """

    alpha: float = 0.4
    max_jump: float = 140.0
    use_one_euro: bool = True
    min_cutoff: float = 1.2
    beta: float = 0.03

    def __post_init__(self) -> None:
        self._native_handle = (
            _native.point_smoother_create(
                self.alpha, self.max_jump, self.use_one_euro,
                self.min_cutoff, self.beta,
            ) if _native.RUST_AVAILABLE else None
        )
        if self._native_handle is None:
            self._fx = OneEuroFilter(min_cutoff=self.min_cutoff, beta=self.beta)
            self._fy = OneEuroFilter(min_cutoff=self.min_cutoff, beta=self.beta)
            self._ema_x = LowPass()
            self._ema_y = LowPass()
        else:
            self._fx = None
            self._fy = None
            self._ema_x = None
            self._ema_y = None
        self._prev: tuple[float, float] | None = None

    def reset(self) -> None:
        if self._native_handle is not None:
            _native.point_smoother_reset(self._native_handle)
        else:
            self._fx.reset()
            self._fy.reset()
            self._ema_x.reset()
            self._ema_y.reset()
        self._prev = None

    def __call__(self, x: float, y: float, dt: float | None = None) -> tuple[float, float, bool]:
        if self._native_handle is not None:
            self._prev = (x, y)
            return _native.point_smoother_call(self._native_handle, x, y, dt)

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

    def close(self) -> None:
        handle = getattr(self, "_native_handle", None)
        if handle is not None:
            _native.point_smoother_destroy(handle)
            self._native_handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
