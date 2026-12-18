"""Отслеживание верха корпуса: плечи, ключицы, локти, предплечья.

MediaPipe Pose даёт 33 точки, но нам нужен только верх: ноги и бёдра
не отслеживаются и не рисуются вовсе.

ВАЖНО: Для работы требуется модель MediaPipe Pose. Скачайте 
pose_landmarker_full.task или pose_landmarker_lite.task в папку models/
(см. README.md).

Три вещи, которые делают трекинг устойчивым:

1. **Сглаживание каждой точки** фильтром 1-Euro. Сырые landmark'и заметно
   дрожат от кадра к кадру — особенно локоть, у которого нет чёткого контура.
2. **Вспомогательные точки** (середины плеча и предплечья, основание шеи,
   центр груди). Они не приходят из модели, а строятся из основных, и служат
   визуальными опорами: по ним сразу видно, куда «поехала» конечность.
3. **Сшивка с кистями.** Запястье в позе и запястье в модели кисти
   расходятся на 5-10 px, из-за чего предплечье жило отдельно от ладони.
   Если кисть найдена рядом, конец предплечья притягивается к её запястью.

Численные ядра сглаживания, геометрии и сшивки выполняются на Rust с
Python-fallback; MediaPipe и потоки остаются в Python.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from . import _rust as _native
from .filters import OneEuroFilter

logger = logging.getLogger(__name__)

# --- индексы MediaPipe Pose (только верх корпуса) ---
NOSE = 0
L_EAR, R_EAR = 7, 8
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_PINKY, R_PINKY = 17, 18
L_INDEX, R_INDEX = 19, 20
L_THUMB, R_THUMB = 21, 22

# Точки, которые вообще обрабатываются. Ног и бёдер здесь нет.
TRACKED = [NOSE, L_EAR, R_EAR, L_SHOULDER, R_SHOULDER,
           L_ELBOW, R_ELBOW, L_WRIST, R_WRIST]

# Кости: только руки и линия плеч
BONES = [
    (L_SHOULDER, L_ELBOW), (L_ELBOW, L_WRIST),
    (R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST),
    (L_SHOULDER, R_SHOULDER),
]

ARMS = {"L": (L_SHOULDER, L_ELBOW, L_WRIST), "R": (R_SHOULDER, R_ELBOW, R_WRIST)}

JOINT_LABELS = {
    L_SHOULDER: "плечо", R_SHOULDER: "плечо",
    L_ELBOW: "локоть", R_ELBOW: "локоть",
    L_WRIST: "запястье", R_WRIST: "запястье",
}


class PoseSmoother:
    """1-Euro на каждую координату каждой точки.

    Сырые точки позы дрожат сильнее, чем точки кисти: у локтя нет резкого
    контура, и модель угадывает его с разбросом в несколько пикселей.
    """

    def __init__(self, min_cutoff: float = 0.8, beta: float = 0.02,
                 n: int = 33) -> None:
        self._native_handle = (
            _native.pose_smoother_create(min_cutoff, beta, n)
            if _native.RUST_AVAILABLE else None
        )
        if self._native_handle is None:
            self._fx = [OneEuroFilter(min_cutoff=min_cutoff, beta=beta) for _ in range(n)]
            self._fy = [OneEuroFilter(min_cutoff=min_cutoff, beta=beta) for _ in range(n)]
        else:
            self._fx = None
            self._fy = None
        self._prev: np.ndarray | None = None

    def reset(self) -> None:
        if self._native_handle is not None:
            _native.pose_smoother_reset(self._native_handle)
        else:
            for f in self._fx:
                f.reset()
            for f in self._fy:
                f.reset()
        self._prev = None

    def __call__(self, pts: np.ndarray, vis: np.ndarray, dt: float | None) -> np.ndarray:
        if self._native_handle is not None:
            out = _native.pose_smoother_call(self._native_handle, pts, vis, dt)
            self._prev = out
            return out
        out = pts.copy()
        for i in TRACKED:
            if vis[i] < 0.3:              # точка не видна — фильтр не кормим
                self._fx[i].reset()
                self._fy[i].reset()
                continue
            out[i, 0] = self._fx[i](float(pts[i, 0]), dt)
            out[i, 1] = self._fy[i](float(pts[i, 1]), dt)
        self._prev = out
        return out

    def close(self) -> None:
        handle = getattr(self, "_native_handle", None)
        if handle is not None:
            _native.pose_smoother_destroy(handle)
            self._native_handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


@dataclass
class Pose:
    landmarks: np.ndarray                  # (33, 3) в пикселях
    visibility: np.ndarray                 # (33,)
    mirrored: bool = True                  # кадр зеркалим -> лево/право меняются
    fused: dict = field(default_factory=dict)   # какие запястья притянуты к кистям

    def __post_init__(self) -> None:
        self._measure_cache = None
        self._measure_source = None
        self._measure_visibility_source = None
        self._measure_threshold = None

    # ---------- базовое ----------
    def visible(self, idx: int, thr: float = 0.6) -> bool:
        return bool(self.visibility[idx] >= thr)

    def point(self, idx: int) -> tuple[float, float]:
        """Возвращает координаты точки с проверкой выхода за границы."""
        if idx < 0 or idx >= len(self.landmarks):
            logger.warning(f"Индекс точки позы вне диапазона: {idx}")
            return 0.0, 0.0
        return float(self.landmarks[idx][0]), float(self.landmarks[idx][1])

    def _measure(self, threshold: float = 0.6):
        """Native geometry bundle; None selects the NumPy implementation.

        Source copies make the cache safe for in-place edits by callers.
        """
        if not _native.RUST_AVAILABLE:
            return None
        if (self._measure_cache is not None
                and self._measure_threshold == threshold
                and self._measure_source is not None
                and self._measure_visibility_source is not None
                and np.array_equal(self.landmarks, self._measure_source)
                and np.array_equal(self.visibility, self._measure_visibility_source)):
            return self._measure_cache
        values = _native.pose_measure(self.landmarks, self.visibility, threshold)
        self._measure_cache = values
        self._measure_source = self.landmarks.copy()
        self._measure_visibility_source = self.visibility.copy()
        self._measure_threshold = threshold
        return values

    def arm_visible(self, side: str, thr: float = 0.6) -> bool:
        return all(self.visible(i, thr) for i in ARMS[side])

    def side_name(self, idx: int) -> str:
        """MediaPipe нумерует точки анатомически, но кадр зеркальный:
        анатомически левое плечо видно справа на экране."""
        anatomically_left = idx in (L_SHOULDER, L_ELBOW, L_WRIST, L_EAR)
        if self.mirrored:
            return "Правая" if anatomically_left else "Левая"
        return "Левая" if anatomically_left else "Правая"

    # ---------- вспомогательные точки ----------
    @property
    def neck(self) -> tuple[float, float] | None:
        """Середина между плечами — основание шеи, начало обеих ключиц."""
        measured = self._measure()
        if measured is not None:
            return (float(measured[0]), float(measured[1])) if math.isfinite(measured[0]) else None
        if not (self.visible(L_SHOULDER) and self.visible(R_SHOULDER)):
            return None
        m = (self.landmarks[L_SHOULDER][:2] + self.landmarks[R_SHOULDER][:2]) / 2.0
        return float(m[0]), float(m[1])

    @property
    def chest(self) -> tuple[float, float] | None:
        """Центр груди: ниже шеи на треть ширины плеч, по нормали к их линии.
        Даёт устойчивый ориентир корпуса без бёдер и ног."""
        measured = self._measure()
        if measured is not None:
            return (float(measured[2]), float(measured[3])) if math.isfinite(measured[2]) else None
        n = self.neck
        if n is None:
            return None
        d = self.landmarks[L_SHOULDER][:2] - self.landmarks[R_SHOULDER][:2]
        length = float(np.linalg.norm(d)) or 1.0
        nx, ny = -d[1] / length, d[0] / length      # нормаль к линии плеч
        if ny < 0:                                   # направляем вниз по кадру
            nx, ny = -nx, -ny
        off = length * 0.33
        return float(n[0] + nx * off), float(n[1] + ny * off)

    def mid_upper_arm(self, side: str) -> tuple[float, float] | None:
        """Середина плеча (сустав → локоть)."""
        measured = self._measure()
        if measured is not None:
            slot = 8 if side == "L" else 10
            return (float(measured[slot]), float(measured[slot + 1])) if math.isfinite(measured[slot]) else None
        sh, el, _ = ARMS[side]
        if not (self.visible(sh) and self.visible(el)):
            return None
        m = (self.landmarks[sh][:2] + self.landmarks[el][:2]) / 2.0
        return float(m[0]), float(m[1])

    def mid_forearm(self, side: str) -> tuple[float, float] | None:
        """Середина предплечья (локоть → запястье)."""
        measured = self._measure()
        if measured is not None:
            slot = 12 if side == "L" else 14
            return (float(measured[slot]), float(measured[slot + 1])) if math.isfinite(measured[slot]) else None
        _, el, wr = ARMS[side]
        if not (self.visible(el) and self.visible(wr)):
            return None
        m = (self.landmarks[el][:2] + self.landmarks[wr][:2]) / 2.0
        return float(m[0]), float(m[1])

    def helper_points(self) -> list[tuple[tuple[float, float], str]]:
        """Все вспомогательные точки с подписями — для отрисовки."""
        measured = self._measure()
        if measured is not None:
            out: list[tuple[tuple[float, float], str]] = []
            for slot, name in ((0, "шея"), (2, "грудь"), (8, ""), (12, ""), (10, ""), (14, "")):
                if math.isfinite(measured[slot]):
                    out.append(((float(measured[slot]), float(measured[slot + 1])), name))
            return out
        out = []
        if (n := self.neck) is not None:
            out.append((n, "шея"))
        if (c := self.chest) is not None:
            out.append((c, "грудь"))
        for side in ("L", "R"):
            if (p := self.mid_upper_arm(side)) is not None:
                out.append((p, ""))
            if (p := self.mid_forearm(side)) is not None:
                out.append((p, ""))
        return out

    def clavicles(self) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        """Две «ключицы»: от основания шеи к каждому плечу."""
        n = self.neck
        if n is None:
            return []
        return [(n, self.point(i)) for i in (L_SHOULDER, R_SHOULDER) if self.visible(i)]

    # ---------- измерения ----------
    @property
    def shoulder_width(self) -> float:
        measured = self._measure()
        if measured is not None:
            return float(measured[4])
        if not (self.visible(L_SHOULDER) and self.visible(R_SHOULDER)):
            return 0.0
        return float(np.linalg.norm(
            self.landmarks[L_SHOULDER][:2] - self.landmarks[R_SHOULDER][:2]))

    def elbow_angle(self, side: str) -> float | None:
        """Угол в локте между плечом и предплечьем, градусы (180 — рука прямая)."""
        measured = self._measure()
        if measured is not None:
            value = measured[6 if side == "L" else 7]
            return float(value) if math.isfinite(value) else None
        sh, el, wr = ARMS[side]
        if not all(self.visible(i) for i in (sh, el, wr)):
            return None
        a = self.landmarks[sh][:2] - self.landmarks[el][:2]
        b = self.landmarks[wr][:2] - self.landmarks[el][:2]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-6 or nb < 1e-6:
            return None
        return math.degrees(math.acos(
            float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))))

    @property
    def shoulder_tilt(self) -> float | None:
        """Наклон линии плеч к горизонту: 0 — ровно, знак показывает перекос."""
        measured = self._measure()
        if measured is not None:
            return float(measured[5]) if math.isfinite(measured[5]) else None
        if not (self.visible(L_SHOULDER) and self.visible(R_SHOULDER)):
            return None
        d = self.landmarks[L_SHOULDER][:2] - self.landmarks[R_SHOULDER][:2]
        ang = math.degrees(math.atan2(float(d[1]), float(d[0])))
        if ang > 90.0:
            ang -= 180.0
        elif ang < -90.0:
            ang += 180.0
        return ang

    # ---------- сшивка с кистями ----------
    def fuse_hands(self, hands, max_dist_ratio: float = 0.55) -> None:
        """Притянуть конец предплечья к запястью найденной кисти.

        Иначе предплечье и ладонь живут отдельно: две модели дают запястье
        с расхождением в 5-10 px, и на экране это выглядит разрывом.
        """
        self.fused = {}
        self._measure_cache = None
        if not hands:
            return
        if _native.RUST_AVAILABLE:
            hand_list = list(hands)
            result = _native.pose_fuse_hands(
                self.landmarks, self.visibility, hand_list, max_dist_ratio,
            )
            for slot, idx in enumerate((L_WRIST, R_WRIST)):
                hand_index = int(result[slot * 2 + 1])
                if result[slot * 2] and 0 <= hand_index < len(hand_list):
                    self.fused[idx] = hand_list[hand_index].handedness
            return
        limit = max(40.0, self.shoulder_width * max_dist_ratio)
        for idx in (L_WRIST, R_WRIST):
            if not self.visible(idx, 0.3):
                continue
            pw = self.landmarks[idx][:2]
            best, best_d = None, limit
            for hand in hands:
                hw = hand.landmarks[0][:2]          # запястье кисти
                d = float(np.linalg.norm(hw - pw))
                if d < best_d:
                    best, best_d = hand, d
            if best is not None:
                self.landmarks[idx][:2] = best.landmarks[0][:2]
                self.visibility[idx] = max(float(self.visibility[idx]), 0.9)
                self.fused[idx] = best.handedness


class PoseTracker:
    """Обёртка над MediaPipe Pose: поток, пропуск кадров, сглаживание."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.enabled = bool(cfg.get("pose.enabled", True))
        self.detect_every_n = max(1, int(cfg.get("pose.detect_every_n", 2)))
        self.threaded = bool(cfg.get("pose.threaded", True))
        self.min_visibility = float(cfg.get("pose.min_visibility", 0.6))
        self.fuse = bool(cfg.get("pose.fuse_hands", True))
        self.detect_ms = 0.0
        self.available = False
        self.error = ""
        self.model_name = ""

        self._smoother = PoseSmoother(
            min_cutoff=float(cfg.get("pose.smooth_min_cutoff", 0.8)),
            beta=float(cfg.get("pose.smooth_beta", 0.02)),
        )
        self._frame_idx = 0
        self._last: Pose | None = None
        self._last_t = time.perf_counter()
        self._lock = threading.Lock()
        self._job = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        if self.enabled:
            self._init_backend()
            if self.available and self.threaded:
                self._thread = threading.Thread(target=self._worker, daemon=True)
                self._thread.start()

    def _init_backend(self) -> None:
        # full точнее lite на локтях и стоит всего ~4 мс — берём его, если есть
        candidates = [self.cfg.path("pose.model_path", "models/pose_landmarker_full.task")]
        fallback = self.cfg.path("pose.fallback_model_path",
                                 "models/pose_landmarker_lite.task")
        if fallback not in candidates:
            candidates.append(fallback)
        
        model = next((p for p in candidates if p.exists()), None)
        if model is None:
            self.error = ("нет модели позы. Скачайте её командой из README "
                          "(раздел «Установка»).")
            logger.warning(f"Модели позы не найдены. Проверьте наличие файлов в: {candidates}")
            return
        
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
            logger.info(f"Попытка загрузки модели позы: {model}")
            
            opts = vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model)),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=float(
                    self.cfg.get("pose.detection_confidence", 0.6)),
                min_pose_presence_confidence=float(
                    self.cfg.get("pose.detection_confidence", 0.6)),
                min_tracking_confidence=float(
                    self.cfg.get("pose.tracking_confidence", 0.6)),
            )
            self._landmarker = vision.PoseLandmarker.create_from_options(opts)
            self._mp = mp
            self._last_ts = -1
            self.available = True
            self.model_name = model.stem.replace("pose_landmarker_", "")
            logger.info(f"Модель позы успешно загружена: {self.model_name}")
            
        except ImportError as e:
            self.error = f"MediaPipe не установлен или версия слишком старая: {e}"
            logger.error(f"Ошибка импорта MediaPipe: {e}")
        except Exception as e:
            self.error = f"поза недоступна: {e}"
            logger.error(f"Ошибка инициализации PoseTracker: {e}")

    def _detect(self, rgb: np.ndarray, ts_ms: int) -> Pose | None:
        h, w = rgb.shape[:2]
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts_ms = max(ts_ms, self._last_ts + 1)
        self._last_ts = ts_ms
        res = self._landmarker.detect_for_video(image, ts_ms)
        if not res.pose_landmarks:
            return None
        lms = res.pose_landmarks[0]
        pts = np.array([[p.x * w, p.y * h, p.z * w] for p in lms], np.float32)
        vis = np.array([getattr(p, "visibility", 1.0) for p in lms], np.float32)
        return Pose(landmarks=pts, visibility=vis,
                    mirrored=bool(self.cfg.get("camera.flip", True)))

    def _worker(self) -> None:
        import cv2
        while not self._stop.is_set():
            job = None
            with self._lock:
                if self._job is not None:
                    job, self._job = self._job, None
            if job is None:
                time.sleep(0.003)
                continue
            bgr, ts = job
            t0 = time.perf_counter()
            try:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                pose = self._detect(rgb, ts)
            except Exception as e:
                logger.warning(f"Ошибка детекции позы в потоке: {e}")
                pose = None
            self.detect_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self._last = pose

    def process(self, frame_bgr: np.ndarray, ts_ms: int, hands=None) -> Pose | None:
        if not (self.enabled and self.available):
            return None
        import cv2
        self._frame_idx += 1
        now = time.perf_counter()
        dt = now - self._last_t
        self._last_t = now

        if self._frame_idx % self.detect_every_n:
            with self._lock:
                pose = self._last
        elif self.threaded:
            with self._lock:
                self._job = (frame_bgr.copy(), ts_ms)
                pose = self._last
        else:
            t0 = time.perf_counter()
            self._last = self._detect(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), ts_ms)
            self.detect_ms = (time.perf_counter() - t0) * 1000.0
            pose = self._last

        if pose is None:
            self._smoother.reset()
            return None

        # сглаживание и сшивка применяются каждый кадр, даже когда детекция
        # пропущена: иначе между кадрами детекции скелет «замирает» рывками
        smoothed = Pose(
            landmarks=self._smoother(pose.landmarks, pose.visibility, dt).copy(),
            visibility=pose.visibility.copy(),
            mirrored=pose.mirrored,
        )
        if self.fuse and hands:
            smoothed.fuse_hands(hands)
        return smoothed

    def close(self) -> None:
        self._stop.set()
        if self._thread:
            try:
                self._thread.join(timeout=1.0)
                if self._thread.is_alive():
                    logger.warning("Поток детекции позы не завершился за отведенное время")
            except Exception as e:
                logger.warning(f"Ошибка при ожидании завершения потока позы: {e}")
        
        if self.available:
            try:
                self._landmarker.close()
                logger.info("PoseTracker успешно закрыт")
            except Exception as e:
                logger.warning(f"Ошибка при закрытии PoseLandmarker: {e}")
        self._smoother.close()
