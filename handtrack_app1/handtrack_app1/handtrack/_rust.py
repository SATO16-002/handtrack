"""Optional Rust numerical kernels loaded through a small C ABI.

The module deliberately has no pyo3/maturin dependency.  NumPy remains the
owner of arrays; Rust receives borrowed contiguous buffers and writes results
into arrays allocated by Python.  If the shared library is not built, all
public Python modules use their original implementations instead.

Set HANDTRACK_RUST=0 to disable Rust explicitly.  HANDTRACK_RUST_LIB can point
to a shared library in a custom location.
"""
from __future__ import annotations

import ctypes as C
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Pass addresses as c_void_p rather than constructing a new ctypes pointer
# object for every array on every frame.  This is noticeably cheaper on small
# landmark arrays and keeps the binding independent of NumPy's C API.
_F32 = C.c_void_p
_F64 = C.c_void_p
_I32 = C.c_void_p
_U8 = C.c_void_p
_VOID = C.c_void_p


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
    candidates = [package / "native" / name]
    # The normal build is handtrack_app1/rust/target/release.  The extra
    # ancestors also let an identical nested source copy use the same build.
    roots = [package.parent, *list(package.parents)[:4]]
    for root in roots:
        candidates.append(root / "rust" / "target" / "release" / name)
        candidates.append(root / "handtrack_app1" / "rust" / "target" / "release" / name)
    return candidates


def _load() -> tuple[Any, str | None]:
    if os.environ.get("HANDTRACK_RUST", "").lower() in {"0", "false", "no", "off"}:
        return None, "disabled by HANDTRACK_RUST=0"
    errors: list[str] = []
    for candidate in _library_candidates():
        if not candidate.is_file():
            continue
        try:
            return C.CDLL(str(candidate)), None
        except OSError as exc:  # wrong architecture or missing system library
            errors.append(f"{candidate}: {exc}")
    return None, "; ".join(errors) if errors else "shared library is not built"


_lib, LOAD_ERROR = _load()
RUST_AVAILABLE = _lib is not None
BACKEND = "rust" if RUST_AVAILABLE else "python"
_F: dict[str, Any] = {}


class _PointSmootherResult(C.Structure):
    _fields_ = [("x", C.c_double), ("y", C.c_double), ("jumped", C.c_int), ("status", C.c_int)]


class _HandMetricsResult(C.Structure):
    _fields_ = [
        ("palm_size", C.c_double), ("center_x", C.c_double),
        ("center_y", C.c_double), ("pinch_distance", C.c_double), ("status", C.c_int),
    ]


class _PoseMeasureResult(C.Structure):
    _fields_ = [("values", C.c_double * 16), ("status", C.c_int)]


class _MlpPredictResult(C.Structure):
    _fields_ = [("index", C.c_int), ("probability", C.c_float), ("status", C.c_int)]


class _AdaptiveResult(C.Structure):
    _fields_ = [
        ("slow_streak", C.c_int), ("fast_streak", C.c_int),
        ("detect_every_n", C.c_int), ("action", C.c_int), ("status", C.c_int),
    ]


def _bind(name: str, restype: Any, *argtypes: Any) -> None:
    fn = getattr(_lib, name)
    fn.restype = restype
    fn.argtypes = list(argtypes)
    _F[name] = fn


def _bind_all() -> None:
    # LowPass and OneEuroFilter.
    _bind("ht_lowpass_create", _VOID)
    _bind("ht_lowpass_call", C.c_double, _VOID, C.c_double, C.c_double)
    _bind("ht_lowpass_reset", None, _VOID)
    _bind("ht_lowpass_destroy", None, _VOID)
    _bind("ht_one_euro_create", _VOID, C.c_double, C.c_double, C.c_double, C.c_double)
    _bind("ht_one_euro_call", C.c_double, _VOID, C.c_double, C.c_double, C.c_int)
    _bind("ht_one_euro_reset", None, _VOID)
    _bind("ht_one_euro_destroy", None, _VOID)

    # PointSmoother.
    _bind("ht_point_smoother_create", _VOID, C.c_double, C.c_double, C.c_int, C.c_double, C.c_double)
    _bind("ht_point_smoother_call", C.c_int, _VOID, C.c_double, C.c_double, C.c_double, C.c_int, _F64)
    _bind("ht_point_smoother_call_fast", _PointSmootherResult, _VOID, C.c_double, C.c_double, C.c_double, C.c_int)
    _bind("ht_point_smoother_reset", None, _VOID)
    _bind("ht_point_smoother_destroy", None, _VOID)

    # Hand kernels.
    _bind("ht_hand_normalized", C.c_int, _F32, _F32)
    _bind("ht_hand_fingers", C.c_int, _F32, _I32)
    _bind("ht_hand_metrics", C.c_int, _F32, _F64)
    _bind("ht_hand_metrics_fast", _HandMetricsResult, _F32)

    # Pose kernels.
    _bind("ht_pose_smoother_create", _VOID, C.c_double, C.c_double, C.c_size_t)
    _bind("ht_pose_smoother_call", C.c_int, _VOID, _F32, _F32, C.c_size_t, C.c_double, C.c_int, _F32)
    _bind("ht_pose_smoother_reset", None, _VOID)
    _bind("ht_pose_smoother_destroy", None, _VOID)
    _bind("ht_pose_measure", C.c_int, _F32, _F32, C.c_size_t, C.c_float, _F64)
    _bind("ht_pose_measure_fast", _PoseMeasureResult, _F32, _F32, C.c_size_t, C.c_float)
    _bind("ht_pose_fuse_hands", C.c_int, _F32, _F32, C.c_size_t, _F32, C.c_size_t, C.c_double, _I32)

    # MLP inference.
    _bind(
        "ht_mlp_predict", C.c_int,
        _F32, _F32, _F32, _F32, _F32, _F32, _F32,
        C.c_size_t, C.c_size_t, C.c_size_t, _F32,
    )
    _bind(
        "ht_mlp_predict_fast", _MlpPredictResult,
        _F32, _F32, _F32, _F32, _F32, _F32, _F32,
        C.c_size_t, C.c_size_t, C.c_size_t,
    )

    # UI state and sprite operations.
    _bind(
        "ht_panel_update", C.c_int,
        C.c_double, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int,
        C.c_double, C.c_int, C.c_int, _I32,
    )
    _bind("ht_prepare_sprite", C.c_int, _U8, C.c_size_t, C.c_size_t, C.c_uint8, C.c_uint8, C.c_uint8, _U8, _U8)
    _bind(
        "ht_blend_sprite", C.c_int,
        _U8, C.c_size_t, C.c_size_t, C.c_ssize_t, _U8, _U8,
        C.c_size_t, C.c_size_t, C.c_int, C.c_int,
    )

    # Application state machines and configuration helpers.
    _bind(
        "ht_adapt_update_fast", _AdaptiveResult,
        C.c_int, C.c_double, C.c_double, C.c_int, C.c_int, C.c_int,
        C.c_int, C.c_int,
    )
    _bind(
        "ht_adapt_create", _VOID,
        C.c_int, C.c_double, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int,
    )
    _bind("ht_adapt_call_fast", _AdaptiveResult, _VOID, C.c_double, C.c_int)
    _bind("ht_adapt_destroy", None, _VOID)
    _bind("ht_fps_mean", C.c_double, _F64, C.c_size_t)
    _bind(
        "ht_config_deep_merge", C.c_int,
        C.c_char_p, C.c_char_p, C.POINTER(C.c_void_p),
    )
    _bind(
        "ht_config_path", C.c_int,
        C.c_char_p, C.c_char_p, C.POINTER(C.c_void_p),
    )
    _bind("ht_config_string_free", None, C.c_void_p)


if RUST_AVAILABLE:
    try:
        _bind_all()
    except (AttributeError, OSError) as exc:
        # A stale/incompatible library must not prevent the Python application
        # from starting.  Keep the original NumPy implementations in use.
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


def _ptr(array: np.ndarray, pointer_type: Any) -> int:
    # pointer_type is retained in call sites to document the expected buffer;
    # c_void_p argtypes accept the integer address directly.
    return array.ctypes.data


# ---- stateful filters ----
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


def point_smoother_create(alpha: float, max_jump: float, use_one_euro: bool, min_cutoff: float, beta: float) -> int:
    return _F["ht_point_smoother_create"](alpha, max_jump, int(use_one_euro), min_cutoff, beta)


def point_smoother_call(handle: int, x: float, y: float, dt: float | None, out: np.ndarray | None = None) -> tuple[float, float, bool]:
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
    _check(_F["ht_hand_normalized"](_ptr(pts, _F32), _ptr(out, _F32)), "hand normalization")
    return out


def hand_fingers(landmarks: Any) -> list[int]:
    pts = _f32(landmarks, (21, 3))
    out = np.empty(5, dtype=np.int32)
    _check(_F["ht_hand_fingers"](_ptr(pts, _F32), _ptr(out, _I32)), "finger heuristic")
    return out.tolist()


def hand_metrics(landmarks: Any) -> tuple[float, float, float, float]:
    pts = _f32(landmarks, (21, 3))
    result = _F["ht_hand_metrics_fast"](_ptr(pts, _F32))
    _check(result.status, "hand metrics")
    return result.palm_size, result.center_x, result.center_y, result.pinch_distance


# ---- pose ----
def pose_smoother_create(min_cutoff: float, beta: float, n: int) -> int:
    return _F["ht_pose_smoother_create"](min_cutoff, beta, n)


def pose_smoother_call(handle: int, points: Any, visibility: Any, dt: float | None) -> np.ndarray:
    pts = _f32(points)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"expected (n, 3) points, got {pts.shape}")
    n = pts.shape[0]
    vis = _f32(visibility, (n,))
    out = np.empty_like(pts)
    _check(
        _F["ht_pose_smoother_call"](handle, _ptr(pts, _F32), _ptr(vis, _F32), n, dt or 0.0, int(dt is not None and dt > 0), _ptr(out, _F32)),
        "pose smoother",
    )
    return out


def pose_smoother_reset(handle: int) -> None:
    _F["ht_pose_smoother_reset"](handle)


def pose_smoother_destroy(handle: int) -> None:
    _F["ht_pose_smoother_destroy"](handle)


def pose_measure(landmarks: Any, visibility: Any, threshold: float = 0.6) -> tuple[float, ...]:
    pts = _f32(landmarks)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 17:
        raise ValueError(f"expected at least 17 xyz points, got {pts.shape}")
    vis = _f32(visibility, (pts.shape[0],))
    result = _F["ht_pose_measure_fast"](_ptr(pts, _F32), _ptr(vis, _F32), pts.shape[0], threshold)
    _check(result.status, "pose measurements")
    return tuple(result.values)


def pose_fuse_hands(landmarks: Any, visibility: Any, hands: list[Any], max_dist_ratio: float = 0.55) -> np.ndarray:
    """Fuse in place, copying back if a non-float32/input view was supplied."""
    original_points = landmarks
    original_visibility = visibility
    pts = _f32(original_points)
    vis = _f32(original_visibility, (pts.shape[0],))
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 17:
        raise ValueError(f"expected at least 17 xyz points, got {pts.shape}")
    if hands:
        hand_array = _f32(np.stack([np.asarray(h.landmarks) for h in hands]), (len(hands), 21, 3))
        hand_ptr = _ptr(hand_array, _F32)
    else:
        hand_array = np.empty((0, 21, 3), dtype=np.float32)
        hand_ptr = _ptr(hand_array, _F32)
    out = np.empty(4, dtype=np.int32)
    _check(
        _F["ht_pose_fuse_hands"](_ptr(pts, _F32), _ptr(vis, _F32), pts.shape[0], hand_ptr, len(hands), max_dist_ratio, _ptr(out, _I32)),
        "pose/hand fusion",
    )
    if pts is not original_points:
        original_points[...] = pts
    if vis is not original_visibility:
        original_visibility[...] = vis
    return out


# ---- MLP ----
def mlp_predict(
    features: Any,
    w1: Any,
    b1: Any,
    w2: Any,
    b2: Any,
    mean: Any,
    std: Any,
    input_size: int,
    hidden_size: int,
    output_size: int,
) -> np.ndarray:
    x = _f32(features, (input_size,))
    arrays = [
        _f32(w1, (input_size, hidden_size)), _f32(b1, (hidden_size,)),
        _f32(w2, (hidden_size, output_size)), _f32(b2, (output_size,)),
        _f32(mean, (input_size,)), _f32(std, (input_size,)),
    ]
    out = np.empty(output_size, dtype=np.float32)
    _check(
        _F["ht_mlp_predict"](_ptr(x, _F32), *(_ptr(a, _F32) for a in arrays), input_size, hidden_size, output_size, _ptr(out, _F32)),
        "MLP inference",
    )
    return out


def mlp_predict_best(
    features: Any,
    w1: Any,
    b1: Any,
    w2: Any,
    b2: Any,
    mean: Any,
    std: Any,
    input_size: int,
    hidden_size: int,
    output_size: int,
) -> tuple[int, float]:
    x = _f32(features, (input_size,))
    arrays = [
        _f32(w1, (input_size, hidden_size)), _f32(b1, (hidden_size,)),
        _f32(w2, (hidden_size, output_size)), _f32(b2, (output_size,)),
        _f32(mean, (input_size,)), _f32(std, (input_size,)),
    ]
    result = _F["ht_mlp_predict_fast"](
        _ptr(x, _F32), *(_ptr(a, _F32) for a in arrays),
        input_size, hidden_size, output_size,
    )
    _check(result.status, "MLP inference")
    return int(result.index), float(result.probability)


# ---- UI ----
def panel_update(margin: float, hold_frames: int, cooldown_frames: int, left: bool, want: int, cooldown: int, focus_x: float | None, width: int) -> tuple[bool, int, int]:
    out = np.empty(3, dtype=np.int32)
    _check(
        _F["ht_panel_update"](margin, hold_frames, cooldown_frames, int(left), want, cooldown, focus_x or 0.0, int(focus_x is not None), width, _ptr(out, _I32)),
        "panel placement",
    )
    left, want, cooldown = out.tolist()
    return bool(left), want, cooldown


def prepare_sprite(alpha: Any, color: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    mask = np.ascontiguousarray(alpha, dtype=np.uint8)
    if mask.ndim != 2:
        raise ValueError(f"expected a grayscale mask, got {mask.shape}")
    h, w = mask.shape
    premultiplied = np.empty((h, w, 3), dtype=np.uint8)
    inverse = np.empty((h, w, 3), dtype=np.uint8)
    _check(
        _F["ht_prepare_sprite"](_ptr(mask, _U8), w, h, int(color[0]), int(color[1]), int(color[2]), _ptr(premultiplied, _U8), _ptr(inverse, _U8)),
        "sprite preparation",
    )
    return premultiplied, inverse


def blend_sprite(image: np.ndarray, premultiplied: np.ndarray, inverse: np.ndarray, x: int, y: int) -> bool:
    """Composite in place; return False when Python should use its fallback."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.flags.c_contiguous:
        return False
    pm = np.ascontiguousarray(premultiplied, dtype=np.uint8)
    inv = np.ascontiguousarray(inverse, dtype=np.uint8)
    if pm.shape != inv.shape or pm.ndim != 3 or pm.shape[2] != 3:
        raise ValueError("incompatible sprite arrays")
    h, w = pm.shape[:2]
    status = _F["ht_blend_sprite"](
        _ptr(image, _U8), image.shape[1], image.shape[0], image.strides[0],
        _ptr(pm, _U8), _ptr(inv, _U8), w, h, int(x), int(y),
    )
    _check(status, "sprite blending")
    return True


# ---- application and configuration ----
def adapt_update(
    adaptive: bool,
    frame_ms: float,
    target_fps: float,
    current_every: int,
    base_every: int,
    max_every: int,
    slow_streak: int,
    fast_streak: int,
) -> tuple[int, int, int, int]:
    result = _F["ht_adapt_update_fast"](
        int(adaptive), frame_ms, target_fps, current_every, base_every, max_every,
        slow_streak, fast_streak,
    )
    _check(result.status, "adaptive cadence")
    return result.slow_streak, result.fast_streak, result.detect_every_n, result.action


def adapt_create(
    adaptive: bool,
    target_fps: float,
    base_every: int,
    max_every: int,
    current_every: int,
    slow_streak: int,
    fast_streak: int,
) -> int:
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
    return float(_F["ht_fps_mean"](_ptr(array, _F64), array.size))


def _consume_config_string(output: C.c_void_p) -> str:
    try:
        if not output.value:
            raise RuntimeError("Rust returned an empty configuration string")
        return C.string_at(output.value).decode("utf-8")
    finally:
        if output.value:
            _F["ht_config_string_free"](output)


def config_deep_merge(base: dict, override: dict) -> dict:
    base_json = json.dumps(
        base, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    override_json = json.dumps(
        override, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    output = C.c_void_p()
    status = _F["ht_config_deep_merge"](base_json, override_json, C.byref(output))
    if status != 0:
        raise RuntimeError(f"Rust configuration merge failed (status={status})")
    return json.loads(_consume_config_string(output))


def config_path(root: Any, raw: Any) -> Path:
    root_text = os.fsdecode(os.fspath(root))
    raw_text = os.fsdecode(os.fspath(raw))
    root_bytes = root_text.encode("utf-8")
    raw_bytes = raw_text.encode("utf-8")
    output = C.c_void_p()
    status = _F["ht_config_path"](root_bytes, raw_bytes, C.byref(output))
    if status != 0:
        raise RuntimeError(f"Rust path resolution failed (status={status})")
    return Path(_consume_config_string(output))


def native_info() -> str:
    if RUST_AVAILABLE:
        return "Rust numerical kernels"
    return f"Python fallback ({LOAD_ERROR})"
