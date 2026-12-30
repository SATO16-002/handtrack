"""Трекинг кистей через MediaPipe Tasks API.

Свой слой поверх HandLandmarker: поток детекции, пропуск кадров,
нормализация landmarks в систему ладони и метрики (Rust + Python-fallback).
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import _rust as _native

logger = logging.getLogger(__name__)

WRIST = 0
THUMB_TIP, THUMB_MCP = 4, 2
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_MCP, RING_PIP, RING_TIP = 13, 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


@dataclass
class Hand:
    landmarks: np.ndarray           # (21, 3) в пикселях (z — относительный)
    handedness: str = "Right"       # сторона в отображаемом (зеркальном) кадре
    score: float = 1.0
    fingers: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._metrics_cache: tuple[float, float, float, float] | None = None
        self._metrics_source: np.ndarray | None = None

    @property
    def index_tip(self) -> tuple[float, float]:
        return float(self.landmarks[INDEX_TIP][0]), float(self.landmarks[INDEX_TIP][1])

    @property
    def palm_size(self) -> float:
        """Масштаб руки — расстояние запястье → основание среднего пальца."""
        if _native.RUST_AVAILABLE:
            return self.metrics()[0]
        return float(np.linalg.norm(self.landmarks[MIDDLE_MCP][:2] - self.landmarks[WRIST][:2])) or 1.0

    @property
    def center(self) -> tuple[float, float]:
        if _native.RUST_AVAILABLE:
            metrics = self.metrics()
            return metrics[1], metrics[2]
        pts = self.landmarks[[WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP], :2]
        c = pts.mean(axis=0)
        return float(c[0]), float(c[1])

    def pinch_distance(self) -> float:
        """Расстояние большой↔указательный, нормированное на размер ладони."""
        if _native.RUST_AVAILABLE:
            return self.metrics()[3]
        d = np.linalg.norm(self.landmarks[THUMB_TIP][:2] - self.landmarks[INDEX_TIP][:2])
        return float(d / self.palm_size)

    def metrics(self) -> tuple[float, float, float, float]:
        """Palm size, center x/y и pinch distance за один проход."""
        if _native.RUST_AVAILABLE:
            if (self._metrics_cache is not None and self._metrics_source is not None
                    and np.array_equal(self.landmarks, self._metrics_source)):
                return self._metrics_cache
            values = _native.hand_metrics(self.landmarks)
            self._metrics_cache = values
            self._metrics_source = self.landmarks.copy()
            return values
        return self.palm_size, *self.center, self.pinch_distance()

    def normalized(self) -> np.ndarray:
        """63 признака, инвариантных к сдвигу/масштабу/повороту кисти."""
        if _native.RUST_AVAILABLE:
            return _native.hand_normalized(self.landmarks)
        pts = self.landmarks[:, :3].astype(np.float32).copy()
        pts -= pts[WRIST].copy()
        scale = np.linalg.norm(pts[MIDDLE_MCP][:2]) or 1.0
        pts /= scale
        v = pts[MIDDLE_MCP][:2]
        ang = np.arctan2(v[0], v[1])
        ca, sa = np.cos(ang), np.sin(ang)
        rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
        pts[:, :2] = pts[:, :2] @ rot.T
        return pts.reshape(-1)


def fingers_up(hand: Hand) -> list[int]:
    """Эвристика [большой, указательный, средний, безымянный, мизинец]."""
    if _native.RUST_AVAILABLE:
        return _native.hand_fingers(hand.landmarks)
    p = hand.normalized().reshape(21, 3)
    out = [1 if abs(float(p[THUMB_TIP][0])) > abs(float(p[THUMB_MCP][0])) + 0.35 else 0]
    for tip, pip in ((INDEX_TIP, INDEX_PIP), (MIDDLE_TIP, MIDDLE_PIP),
                     (RING_TIP, RING_PIP), (PINKY_TIP, PINKY_PIP)):
        out.append(1 if float(p[tip][1]) > float(p[pip][1]) + 0.12 else 0)
    return out


class TasksBackend:
    """MediaPipe Tasks API (mediapipe >= 0.10)."""

    def __init__(self, model_path: Path, max_hands: int, det_conf: float, track_conf: float):
        from mediapipe.tasks.python import BaseOptions, vision

        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=det_conf,
            min_hand_presence_confidence=det_conf,
            min_tracking_confidence=track_conf,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(opts)
        import mediapipe as mp
        self._mp = mp
        self._last_ts = -1

    def detect(self, rgb: np.ndarray, ts_ms: int, mirrored: bool = True) -> list[Hand]:
        h, w = rgb.shape[:2]
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts_ms = max(ts_ms, self._last_ts + 1)
        self._last_ts = ts_ms
        res = self._landmarker.detect_for_video(image, ts_ms)
        hands: list[Hand] = []
        for i, lms in enumerate(res.hand_landmarks or []):
            arr = np.array([[lm.x * w, lm.y * h, lm.z * w] for lm in lms], dtype=np.float32)
            label, score = "Right", 1.0
            if res.handedness and i < len(res.handedness) and res.handedness[i]:
                label = res.handedness[i][0].category_name
                score = float(res.handedness[i][0].score)
            hand = Hand(landmarks=arr, handedness=_side_for_display(label, mirrored), score=score)
            hand.fingers = fingers_up(hand)
            hands.append(hand)
        return hands

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception as e:
            logger.warning("Ошибка закрытия HandLandmarker: %s", e)


def _side_for_display(label: str, mirrored: bool) -> str:
    """MediaPipe нумерует руки анатомически; при зеркального кадра стороны меняются."""
    if mirrored:
        return "Left" if label == "Right" else "Right"
    return label


class HandTracker:
    """Фасад: загрузка модели, поток детекции, пропуск кадров."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.max_hands = int(cfg.get("tracking.max_hands", 1))
        self.detect_every_n = max(1, int(cfg.get("tracking.detect_every_n", 1)))
        self.threaded = bool(cfg.get("tracking.threaded", True))
        self.mirrored = bool(cfg.get("tracking.mirrored", cfg.get("camera.flip", True)))
        self._frame_idx = 0
        self._last: list[Hand] = []
        self._backend = self._make_backend()
        self.detect_ms = 0.0

        self._lock = threading.Lock()
        self._job: tuple[np.ndarray, int] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if self.threaded:
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()

    def _make_backend(self) -> TasksBackend:
        det = float(self.cfg.get("tracking.detection_confidence", 0.6))
        trk = float(self.cfg.get("tracking.tracking_confidence", 0.5))
        model = self.cfg.path("tracking.model_path", "models/hand_landmarker.task")
        if not model.exists():
            raise RuntimeError(
                f"Файл модели не найден: {model}\nСкачайте его командой из README."
            )
        try:
            return TasksBackend(model, self.max_hands, det, trk)
        except Exception as e:
            raise RuntimeError(f"Не удалось инициализировать MediaPipe HandLandmarker: {e}") from e

    def _worker(self) -> None:
        import cv2
        while not self._stop.is_set():
            with self._lock:
                job, self._job = self._job, None
            if job is None:
                time.sleep(0.002)
                continue
            bgr, ts = job
            t0 = time.perf_counter()
            try:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                hands = self._backend.detect(rgb, ts, self.mirrored)
            except Exception as e:
                logger.warning("Ошибка детекции рук в потоке: %s", e)
                hands = []
            self.detect_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self._last = hands

    def process(self, frame_bgr: np.ndarray, ts_ms: int) -> list[Hand]:
        import cv2
        self._frame_idx += 1
        if self._frame_idx % self.detect_every_n:
            with self._lock:
                return list(self._last)

        if self.threaded:
            with self._lock:
                # Очередь глубины 1: свежий кадр вытесняет необработанный старый.
                self._job = (frame_bgr.copy(), ts_ms)
                return list(self._last)

        t0 = time.perf_counter()
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        hands = self._backend.detect(rgb, ts_ms, self.mirrored)
        self.detect_ms = (time.perf_counter() - t0) * 1000.0
        self._last = hands
        return hands

    def close(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)
            if self._thread.is_alive():
                logger.warning("Поток детекции не завершился за отведённое время")
        self._backend.close()
