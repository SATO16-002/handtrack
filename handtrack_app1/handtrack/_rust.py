"""Опциональные численные ядра на Rust через небольшой C ABI.

Без External-крейтов и pyo3: NumPy владеет массивами, Rust получает
заимствованные непрерывные буферы. Если библиотека не собрана, все модули
работают на исходной Python/NumPy-реализации.

HANDTRACK_RUST=0 отключает Rust; HANDTRACK_RUST_LIB задаёт путь к .so/.dll.
"""
from __future__ import annotations

import ctypes as C
import logging
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_F32 = C.c_void_p
_F64 = C.c_void_p
_I32 = C.c_void_p
_VOID = C.c_void_p


class _PointSmootherResult(C.Structure):
    _fields_ = [("x", C.c_double), ("y", C.c_double), ("jumped", C.c_int), ("status", C.c_int)]


class _HandMetricsResult(C.Structure):
    _fields_ = [
        ("palm_size", C.c_double), ("center_x", C.c_double),
        ("center_y", C.c_double), ("pinch_distance", C.c_double), ("status", C.c_int),
    ]


class _MlpPredictResult(C.Structure):
    _fields_ = [("index", C.c_int), ("probability", C.c_float), ("status", C.c_int)]


class _AdaptiveResult(C.Structure):
    _fields_ = [
        ("slow_streak", C.c_int), ("fast_streak", C.c_int),
        ("detect_every_n", C.c_int), ("action", C.c_int), ("status", C.c_int),
    ]


def _library_name() -> str:
    if sys.platform == "win32":
        return "handtrack_rust.dll"
    if sys.platform == "darwin":
        return "libhandtrack_rust.dylib"
    return "libhandtrack_rust.so"


def _library_candidates() -> list[Path]:
    explicit = os.environ.get("HANDTRACK_RUST_LIB")
    if explicit:
        return [Path(explicit).expanduser()]
    package = Path(__file__).resolve().parent
    name = _library_name()
    return [package / "native" / name, package.parent / "rust" / "target" / "release" / name]


def _load() -> tuple[Any, str | None]:
    if os.environ.get("HANDTRACK_RUST", "").lower() in {"0", "false", "no", "off"}:
        return None, "disabled by HANDTRACK_RUST=0"
    errors: list[str] = []
    for candidate in _library_candidates():
        if not candidate.is_file():
            continue
        try:
            return C.CDLL(str(candidate)), None
        except OSError as exc:
            errors.append(f"{candidate}: {exc}")
    return None, "; ".join(errors) if errors else "shared library is not built"


_lib, LOAD_ERROR = _load()
RUST_AVAILABLE = _lib is not None
BACKEND = "rust" if RUST_AVAILABLE else "python"
_F: dict[str, Any] = {}


def _bind(name: str, restype: Any, *argtypes: Any) -> None:
    fn = getattr(_lib, name)
    fn.restype = restype
    fn.argtypes = list(argtypes)
    _F[name] = fn


def _bind_all() -> None:
    _bind("ht_lowpass_create", _VOID)
    _bind("ht_lowpass_call", C.c_double, _VOID, C.c_double, C.c_double)
    _bind("ht_lowpass_reset", None, _VOID)
    _bind("ht_lowpass_destroy", None, _VOID)

    _bind("ht_one_euro_create", _VOID, C.c_double, C.c_double, C.c_double, C.c_double)
    _bind("ht_one_euro_call", C.c_double, _VOID, C.c_double, C.c_double, C.c_int)
    _bind("ht_one_euro_reset", None, _VOID)
    _bind("ht_one_euro_destroy", None, _VOID)

    _bind("ht_point_smoother_create", _VOID, C.c_double, C.c_double, C.c_int, C.c_double, C.c_double)
    _bind("ht_point_smoother_call_fast", _PointSmootherResult, _VOID, C.c_double, C.c_double, C.c_double, C.c_int)
    _bind("ht_point_smoother_reset", None, _VOID)
    _bind("ht_point_smoother_destroy", None, _VOID)

    _bind("ht_hand_normalized", C.c_int, _F32, _F32)
    _bind("ht_hand_fingers", C.c_int, _F32, _I32)
    _bind("ht_hand_metrics_fast", _HandMetricsResult, _F32)
    _bind(
        "ht_mlp_predict_fast", _MlpPredictResult,
        _F32, _F32, _F32, _F32, _F32, _F32, _F32,
        C.c_size_t, C.c_size_t, C.c_size_t,
    )

    _bind(
        "ht_adapt_create", _VOID,
        C.c_int, C.c_double, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int,
    )
    _bind("ht_adapt_call_fast", _AdaptiveResult, _VOID, C.c_double, C.c_int)
    _bind("ht_adapt_destroy", None, _VOID)
    _bind("ht_fps_mean", C.c_double, _F64, C.c_size_t)


if RUST_AVAILABLE:
    try:
        _bind_all()
    except (AttributeError, OSError) as exc:
        logger.warning("Rust library is incompatible; using Python fallback: %s", exc)
        _F.clear()
        _lib = None
        RUST_AVAILABLE = False
        BACKEND = "python"
        LOAD_ERROR = str(exc)


def _check(status: int, operation: str) -> None:
    if status != 0:
        raise RuntimeError(f"Rust kernel failed: {operation} (status={status})")


def _f32(value: Any, shape: tuple[int, ...] | None = None) -> np.ndarray:
    array = np.ascontiguousarray(value, dtype=np.float32)
    if shape is not None and array.shape != shape:
        raise ValueError(f"expected shape {shape}, got {array.shape}")
    return array


def _ptr(array: np.ndarray) -> int:
    return array.ctypes.data


# ---- filters ----
def lowpass_create() -> int:
    return _F["ht_lowpass_create"]()


def lowpass_call(handle: int, x: float, alpha: float) -> float:
    return float(_F["ht_lowpass_call"](handle, x, alpha))


def lowpass_reset(handle: int) -> None:
    _F["ht_lowpass_reset"](handle)


def lowpass_destroy(handle: int) -> None:
    _F["ht_lowpass_destroy"](handle)


def one_euro_create(freq: float, min_cutoff: float, beta: float, d_cutoff: float) -> int:
    return _F["ht_one_euro_create"](freq, min_cutoff, beta, d_cutoff)


def one_euro_call(handle: int, x: float, dt: float | None) -> float:
    return float(_F["ht_one_euro_call"](handle, x, dt or 0.0, int(dt is not None and dt > 0)))


def one_euro_reset(handle: int) -> None:
    _F["ht_one_euro_reset"](handle)


def one_euro_destroy(handle: int) -> None:
    _F["ht_one_euro_destroy"](handle)


def point_smoother_create(alpha: float, max_jump: float, use_one_euro: bool,
                          min_cutoff: float, beta: float) -> int:
    return _F["ht_point_smoother_create"](alpha, max_jump, int(use_one_euro), min_cutoff, beta)


def point_smoother_call(handle: int, x: float, y: float, dt: float | None) -> tuple[float, float, bool]:
    result = _F["ht_point_smoother_call_fast"](handle, x, y, dt or 0.0, int(dt is not None and dt > 0))
    _check(result.status, "point smoother")
    return result.x, result.y, bool(result.jumped)


def point_smoother_reset(handle: int) -> None:
    _F["ht_point_smoother_reset"](handle)


def point_smoother_destroy(handle: int) -> None:
    _F["ht_point_smoother_destroy"](handle)


# ---- hand ----
def hand_normalized(landmarks: Any) -> np.ndarray:
    pts = _f32(landmarks, (21, 3))
    out = np.empty(63, dtype=np.float32)
    _check(_F["ht_hand_normalized"](_ptr(pts), _ptr(out)), "hand normalization")
    return out


def hand_fingers(landmarks: Any) -> list[int]:
    pts = _f32(landmarks, (21, 3))
    out = np.empty(5, dtype=np.int32)
    _check(_F["ht_hand_fingers"](_ptr(pts), _ptr(out)), "finger heuristic")
    return out.tolist()


def hand_metrics(landmarks: Any) -> tuple[float, float, float, float]:
    pts = _f32(landmarks, (21, 3))
    result = _F["ht_hand_metrics_fast"](_ptr(pts))
    _check(result.status, "hand metrics")
    return result.palm_size, result.center_x, result.center_y, result.pinch_distance


def mlp_predict_best(
    features: Any, w1: Any, b1: Any, w2: Any, b2: Any, mean: Any, std: Any,
    input_size: int, hidden_size: int, output_size: int,
) -> tuple[int, float]:
    x = _f32(features, (input_size,))
    arrays = [
        _f32(w1, (input_size, hidden_size)), _f32(b1, (hidden_size,)),
        _f32(w2, (hidden_size, output_size)), _f32(b2, (output_size,)),
        _f32(mean, (input_size,)), _f32(std, (input_size,)),
    ]
    result = _F["ht_mlp_predict_fast"](
        _ptr(x), *(_ptr(a) for a in arrays), input_size, hidden_size, output_size,
    )
    _check(result.status, "MLP inference")
    return int(result.index), float(result.probability)


# ---- application ----
def adapt_create(adaptive: bool, target_fps: float, base_every: int, max_every: int,
                 current_every: int, slow_streak: int, fast_streak: int) -> int:
    return _F["ht_adapt_create"](
        int(adaptive), target_fps, base_every, max_every, current_every,
        slow_streak, fast_streak,
    )


def adapt_call(handle: int, frame_ms: float, current_every: int) -> tuple[int, int, int, int]:
    result = _F["ht_adapt_call_fast"](handle, frame_ms, current_every)
    _check(result.status, "adaptive cadence")
    return result.slow_streak, result.fast_streak, result.detect_every_n, result.action


def adapt_destroy(handle: int) -> None:
    _F["ht_adapt_destroy"](handle)


def fps_mean(values: Any) -> float:
    array = np.ascontiguousarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"expected a one-dimensional FPS history, got {array.shape}")
    return float(_F["ht_fps_mean"](_ptr(array), array.size))


def native_info() -> str:
    return f"Rust numerical kernels ({BACKEND})" if RUST_AVAILABLE else f"Python fallback ({LOAD_ERROR})"
