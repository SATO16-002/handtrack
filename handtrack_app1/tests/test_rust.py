"""Differential tests for the optional Rust numerical backend.

Сравниваются Python-реализация и Rust-ядра на одних и тех же входах.
Если библиотека не собрана, весь модуль пропускается.
"""
from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from handtrack import _rust as native                       # noqa: E402
from handtrack.filters import OneEuroFilter, PointSmoother  # noqa: E402
from handtrack.tracking import Hand, fingers_up             # noqa: E402

pytestmark = pytest.mark.skipif(not native.RUST_AVAILABLE,
                                reason="Rust library is not built")


@contextmanager
def backend(enabled: bool):
    previous = native.RUST_AVAILABLE
    native.RUST_AVAILABLE = enabled
    try:
        yield
    finally:
        native.RUST_AVAILABLE = previous


def test_hand_kernels_match_python():
    rng = np.random.default_rng(10)
    hand = Hand(rng.normal(0, 100, (21, 3)).astype(np.float32))
    hand._metrics_cache = None
    with backend(True):
        hand._metrics_cache = None
        normalized = hand.normalized()
        fingers = fingers_up(hand)
        metrics = hand.metrics()
    with backend(False):
        hand._metrics_cache = None
        expected_normalized = hand.normalized()
        expected_fingers = fingers_up(hand)
        expected_metrics = (hand.palm_size, *hand.center, hand.pinch_distance())
    np.testing.assert_allclose(normalized, expected_normalized, atol=2e-4)
    assert fingers == expected_fingers
    np.testing.assert_allclose(metrics, expected_metrics, rtol=2e-4, atol=2e-4)


def test_point_smoother_matches_python():
    rng = np.random.default_rng(7)
    points = [(float(x), float(y)) for x, y in rng.normal(300, 40, (60, 2))]
    points.append((900.0, 900.0))   # телепорт
    points.append((310.0, 300.0))

    def run():
        smoother = PointSmoother(alpha=0.4, max_jump=140, use_one_euro=True,
                                 min_cutoff=1.2, beta=0.03)
        return [smoother(x, y, 1 / 30) for x, y in points]

    with backend(False):
        expected = run()
    with backend(True):
        actual = run()
    for (ex, ey, ej), (ax, ay, aj) in zip(expected, actual):
        assert ej == aj
        assert abs(ex - ax) < 1e-6 and abs(ey - ay) < 1e-6


def test_one_euro_matches_python():
    rng = np.random.default_rng(3)
    xs = rng.normal(100, 10, 80)

    def run():
        f = OneEuroFilter(30.0, 1.2, 0.03, 1.0)
        return [f(float(x), 1 / 30) for x in xs]

    with backend(False):
        expected = run()
    with backend(True):
        actual = run()
    np.testing.assert_allclose(actual, expected, atol=1e-9)


def test_mlp_predict_matches_python(tmp_path):
    rng = np.random.default_rng(42)
    sizes = (63, 16, 4)
    weights = {
        "w1": rng.normal(0, 0.1, (sizes[0], sizes[1])).astype(np.float32),
        "b1": rng.normal(0, 0.1, sizes[1]).astype(np.float32),
        "w2": rng.normal(0, 0.1, (sizes[1], sizes[2])).astype(np.float32),
        "b2": rng.normal(0, 0.1, sizes[2]).astype(np.float32),
        "mean": rng.normal(0, 1, sizes[0]).astype(np.float32),
        "std": np.abs(rng.normal(1, 0.2, sizes[0])).astype(np.float32),
        "labels": np.array(["point", "pinch", "fist", "open"]),
    }
    path = tmp_path / "mlp.npz"
    np.savez(path, **weights)

    from handtrack.gestures import MLPGestureClassifier
    feats = rng.normal(0, 1, sizes[0]).astype(np.float32)

    with backend(False):
        python_model = MLPGestureClassifier(path)
        expected = python_model.predict(feats)
    with backend(True):
        rust_model = MLPGestureClassifier(path)
        actual = rust_model.predict(feats)
    assert actual[0] == expected[0]
    assert abs(actual[1] - expected[1]) < 1e-5


def test_fps_mean_and_adapt_smoke():
    values = np.array([30.0, 28.0, 32.0, 29.0])
    assert abs(native.fps_mean(values) - values.mean()) < 1e-9

    handle = native.adapt_create(True, 30.0, 1, 3, 1, 0, 0)
    try:
        assert handle
        slow, fast, every, action = native.adapt_call(handle, 50.0, 1)
        assert every >= 1
    finally:
        native.adapt_destroy(handle)


def test_native_info_mentions_rust():
    assert "Rust" in native.native_info()
    assert native.BACKEND == "rust"
