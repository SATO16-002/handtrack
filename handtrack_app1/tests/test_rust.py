"""Differential tests for the optional Rust numerical backend."""
from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from handtrack import _rust as native  # noqa: E402
from handtrack import text as tx  # noqa: E402
from handtrack.filters import OneEuroFilter, PointSmoother  # noqa: E402
from handtrack.gestures import MLPGestureClassifier  # noqa: E402
from handtrack.pose import L_SHOULDER, Pose  # noqa: E402
from handtrack.tracking import Hand, fingers_up  # noqa: E402
from handtrack import ui  # noqa: E402

pytestmark = pytest.mark.skipif(not native.RUST_AVAILABLE, reason="Rust library is not built")


@contextmanager
def backend(enabled: bool):
    previous = native.RUST_AVAILABLE
    native.RUST_AVAILABLE = enabled
    try:
        yield
    finally:
        native.RUST_AVAILABLE = previous


def test_hand_kernels_match_numpy():
    rng = np.random.default_rng(10)
    hand = Hand(rng.normal(0, 100, (21, 3)).astype(np.float32))
    with backend(True):
        normalized = hand.normalized()
        fingers = fingers_up(hand)
        metrics = hand.metrics()
    with backend(False):
        expected_normalized = hand.normalized()
        expected_fingers = fingers_up(hand)
        expected_metrics = (hand.palm_size, *hand.center, hand.pinch_distance())
    np.testing.assert_allclose(normalized, expected_normalized, atol=2e-4)
    assert fingers == expected_fingers
    np.testing.assert_allclose(metrics, expected_metrics, rtol=2e-4, atol=2e-4)


def test_pose_geometry_cache_tracks_in_place_edits():
    points = np.zeros((33, 3), np.float32)
    visibility = np.ones(33, np.float32)
    points[11, :2] = (400, 200)
    points[12, :2] = (240, 200)
    points[13, :2] = (400, 300)
    points[15, :2] = (400, 400)
    pose = Pose(points, visibility)
    with backend(True):
        assert pose.neck == pytest.approx((320, 200))
        assert pose.chest is not None
        assert pose.elbow_angle("L") == pytest.approx(180, abs=0.01)
        points[11, 0] += 20
        assert pose.neck == pytest.approx((330, 200))


def test_stateful_filters_match_python():
    rng = np.random.default_rng(11)
    with backend(False):
        python_filter = OneEuroFilter(min_cutoff=0.8, beta=0.02)
        python_point = PointSmoother()
    with backend(True):
        rust_filter = OneEuroFilter(min_cutoff=0.8, beta=0.02)
        rust_point = PointSmoother()
    try:
        for _ in range(40):
            x, y = rng.normal(100, 5, 2)
            with backend(False):
                expected = python_filter(float(x), 1 / 30)
                expected_point = python_point(float(x), float(y), 1 / 30)
            with backend(True):
                actual = rust_filter(float(x), 1 / 30)
                actual_point = rust_point(float(x), float(y), 1 / 30)
            assert actual == pytest.approx(expected, abs=1e-8)
            assert actual_point == pytest.approx(expected_point, abs=1e-8)
    finally:
        python_filter.close()
        python_point.close()
        rust_filter.close()
        rust_point.close()


def test_mlp_fast_path_matches_numpy(tmp_path):
    rng = np.random.default_rng(12)
    path = tmp_path / "gesture.npz"
    np.savez(
        path,
        w1=rng.normal(0, 0.2, (63, 8)).astype(np.float32),
        b1=rng.normal(0, 0.1, 8).astype(np.float32),
        w2=rng.normal(0, 0.2, (8, 3)).astype(np.float32),
        b2=rng.normal(0, 0.1, 3).astype(np.float32),
        mean=rng.normal(0, 1, 63).astype(np.float32),
        std=rng.random(63).astype(np.float32) + 0.2,
        labels=np.array(["a", "b", "c"]),
    )
    with backend(False):
        python_model = MLPGestureClassifier(path)
    with backend(True):
        rust_model = MLPGestureClassifier(path)
    for _ in range(20):
        features = rng.normal(0, 1, 63).astype(np.float32)
        with backend(False):
            expected = python_model.predict(features)
        with backend(True):
            actual = rust_model.predict(features)
        assert actual[0] == expected[0]
        assert actual[1] == pytest.approx(expected[1], abs=3e-5)


def test_sprite_compositing_matches_opencv():
    rng = np.random.default_rng(13)
    initial = rng.integers(0, 255, (100, 300, 3), dtype=np.uint8)
    outputs = []
    for enabled in (False, True):
        with backend(enabled):
            tx._sprite_cache.clear()
            image = initial.copy()
            tx.put(image, "щипок 0.42", (10, 40), 18, (200, 200, 200))
            outputs.append(image)
    np.testing.assert_array_equal(outputs[0], outputs[1])
    tx._sprite_cache.clear()


def test_panel_state_machine_matches_python():
    with backend(False):
        python_placer = ui.PanelPlacer(hold_frames=4, cooldown_frames=2)
    with backend(True):
        rust_placer = ui.PanelPlacer(hold_frames=4, cooldown_frames=2)
    for x in (100, 100, 100, 100, 1100, 1100, 1100, 1100, 640, 100):
        with backend(False):
            expected = python_placer.update(x, 1280)
        with backend(True):
            actual = rust_placer.update(x, 1280)
        assert actual == expected
        assert (rust_placer._want, rust_placer._cooldown) == (python_placer._want, python_placer._cooldown)
