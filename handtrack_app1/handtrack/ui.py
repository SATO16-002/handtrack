"""Визуализация трекинга: скелет руки, HUD, панель телеметрии, журнал событий.

Интерфейс на русском: текст рисуется через модуль text.py (Pillow + кэш
спрайтов), потому что cv2.putText кириллицу не поддерживает.
Все панели рисуются по ROI — копируется прямоугольник, а не весь кадр.

ВАЖНО: Все функции ожидают корректные типы данных. Проверки добавлены
для предотвращения падений при некорректных входных данных.
"""
from __future__ import annotations

import logging
import time

import cv2
import numpy as np

from . import _rust as _native
from . import text as tx
from .gestures import GESTURE_LABELS

logger = logging.getLogger(__name__)

DARK = (32, 30, 34)
LIGHT = (240, 240, 240)
ACCENT = (255, 190, 60)
GOOD = (120, 235, 120)
WARN = (110, 130, 255)
MUTED = (170, 170, 176)

SKELETON = (90, 200, 120)      # один цвет на всю кисть
BODY = (230, 180, 90)          # корпус: плечи, руки, торс
CLAVICLE = (120, 170, 255)     # ключицы (строятся от середины плеч)
ELBOW = (90, 220, 255)         # локти выделены отдельно
HELPER = (200, 200, 210)       # вспомогательные точки (шея, грудь, середины)
FUSED = (120, 235, 120)        # запястье, сшитое с моделью кисти
FINGER_NAMES = ["большой", "указ.", "средний", "безым.", "мизинец"]


def rounded_panel(img: np.ndarray, x0: int, y0: int, x1: int, y1: int,
                  color=DARK, alpha: float = 0.62, radius: int = 14) -> None:
    """Полупрозрачная панель. Копируется только её прямоугольник, а не весь кадр.
    
    Параметры:
        img: Изображение (h, w, 3) uint8
        x0, y0, x1, y1: Координаты прямоугольника
        color: Цвет панели (B, G, R)
        alpha: Прозрачность (0-1)
        radius: Радиус скругления углов
    """
    # Проверка входных данных
    if img is None or len(img.shape) != 3 or img.shape[2] != 3:
        logger.warning(f"Некорректное изображение для rounded_panel: shape={img.shape if img is not None else None}")
        return
    
    h, w = img.shape[:2]
    
    # Корректировка координат с защитой от переполнения
    try:
        x0, y0 = int(max(0, x0)), int(max(0, y0))
        x1, y1 = int(min(w, x1)), int(min(h, y1))
    except (ValueError, TypeError) as e:
        logger.warning(f"Некорректные координаты для rounded_panel: x0={x0}, y0={y0}, x1={x1}, y1={y1}, ошибка: {e}")
        return
    
    if x1 <= x0 or y1 <= y0:
        return
    
    try:
        roi = img[y0:y1, x0:x1]
        overlay = roi.copy()
        pw, ph = x1 - x0, y1 - y0
        
        # Проверка корректности размеров
        if pw <= 0 or ph <= 0:
            logger.warning(f"Некорректные размеры панели: pw={pw}, ph={ph}")
            return
        
        r = max(0, min(radius, pw // 2, ph // 2))
        
        # Рисование скругленного прямоугольника
        cv2.rectangle(overlay, (r, 0), (pw - r, ph), color, -1)
        cv2.rectangle(overlay, (0, r), (pw, ph - r), color, -1)
        
        for cx, cy in ((r, r), (pw - r, r), (r, ph - r), (pw - r, ph - r)):
            cv2.circle(overlay, (cx, cy), r, color, -1)
        
        cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, roi)
    except Exception as e:
        logger.error(f"Ошибка при рисовании rounded_panel: {e}")


def draw_landmarks(img: np.ndarray, hands, connections=None, *,
                   numbers: bool = False) -> None:
    """Скелет кисти: простые линии одного цвета и одинаковые белые точки.
    
    Параметры:
        img: Изображение для рисования
        hands: Список объектов Hand
        connections: Список соединений между точками
        numbers: Показывать номера точек
    """
    # Проверка входных данных
    if img is None or len(img.shape) != 3 or img.shape[2] != 3:
        logger.warning(f"Некорректное изображение для draw_landmarks: shape={img.shape if img is not None else None}")
        return
    
    if connections is None:
        from .tracking import CONNECTIONS as connections
    
    if not hands:
        return
    
    for hand in hands:
        # Проверка корректности landmarks
        if hand.landmarks is None or hand.landmarks.shape != (21, 3):
            logger.warning(f"Некорректные landmarks руки: shape={hand.landmarks.shape if hand.landmarks is not None else None}")
            continue
            
        try:
            pts = hand.landmarks[:, :2].astype(np.int32)
            
            # Проверка наличия NaN или Inf в координатах
            if not np.all(np.isfinite(pts)):
                logger.warning("Обнаружены некорректные значения (NaN/Inf) в координатах руки")
                continue
                
            # Рисование соединений
            for a, b in connections:
                if 0 <= a < len(pts) and 0 <= b < len(pts):
                    cv2.line(img, tuple(pts[a]), tuple(pts[b]), SKELETON, 1, cv2.LINE_AA)
                else:
                    logger.warning(f"Индекс соединения вне диапазона: a={a}, b={b}, pts.shape={pts.shape}")
            
            # Рисование точек
            for i, p in enumerate(pts):
                if not np.all(np.isfinite(p)):
                    continue
                cv2.circle(img, tuple(p), 2, (255, 255, 255), -1, cv2.LINE_AA)
                if numbers:
                    tx.put(img, str(i), (int(p[0]) + 6, int(p[1]) - 6), 12, MUTED)
        except Exception as e:
            logger.error(f"Ошибка при рисовании landmarks: {e}")


def _row(img, items, x, y, gap=18):
    """Строка из блоков: следующий сдвигается по реальной ширине предыдущего.

    Позиции нельзя хардкодить — ширина русского текста заранее неизвестна
    и меняется вместе со значениями (fps, миллисекунды, название жеста).
    """
    for text, size, color, bold in items:
        tx.put(img, text, (x, y), size, color, bold=bold)
        w, _ = tx.text_size(text, size, bold)
        x += w + gap
    return x


def draw_pose(img: np.ndarray, pose, *, labels: bool = True,
              min_vis: float = 0.6, helpers: bool = True) -> None:
    """Скелет верха корпуса: плечи, ключицы, локти, предплечья.

    Рука рисуется одной непрерывной линией плечо → локоть → запястье, а не
    отдельными отрезками: если конец предплечья сшит с кистью (pose.fused),
    линия доходит ровно до ладони и ничего не «гуляет» само по себе.
    Ноги не отслеживаются и не рисуются.
    
    Параметры:
        img: Изображение для рисования
        pose: Объект Pose с landmarks
        labels: Показывать подписи суставов
        min_vis: Минимальная видимость точки для отображения
        helpers: Показывать вспомогательные точки
    """
    # Проверка входных данных
    if img is None or len(img.shape) != 3 or img.shape[2] != 3:
        logger.warning(f"Некорректное изображение для draw_pose: shape={img.shape if img is not None else None}")
        return
    
    if pose is None:
        return
    
    from .pose import (ARMS, JOINT_LABELS, L_ELBOW, L_SHOULDER, L_WRIST,
                       R_ELBOW, R_SHOULDER, R_WRIST)

    # Проверка корректности landmarks
    if pose.landmarks is None or pose.landmarks.shape != (33, 3):
        logger.warning(f"Некорректные landmarks позы: shape={pose.landmarks.shape if pose.landmarks is not None else None}")
        return
    
    try:
        pts = pose.landmarks[:, :2].astype(np.int32)
        
        # Проверка наличия NaN или Inf в координатах
        if not np.all(np.isfinite(pts)):
            logger.warning("Обнаружены некорректные значения (NaN/Inf) в координатах позы")
            return

    except Exception as e:
        logger.error(f"Ошибка подготовки данных для draw_pose: {e}")
        return

    try:
        # линия плеч
        if pose.visible(L_SHOULDER, min_vis) and pose.visible(R_SHOULDER, min_vis):
            cv2.line(img, tuple(pts[L_SHOULDER]), tuple(pts[R_SHOULDER]),
                     BODY, 2, cv2.LINE_AA)

        # руки одной полилинией: плечо -> локоть -> запястье
        for side in ("L", "R"):
            chain = [i for i in ARMS[side] if pose.visible(i, min_vis)]
            if len(chain) >= 2:
                poly = np.array([pts[i] for i in chain], np.int32)
                cv2.polylines(img, [poly], False, BODY, 3, cv2.LINE_AA)

        # ключицы отдельным цветом: в модели их нет, строим от середины плеч
        for (nx, ny), (sx, sy) in pose.clavicles():
            cv2.line(img, (int(nx), int(ny)), (int(sx), int(sy)),
                     CLAVICLE, 2, cv2.LINE_AA)

        # вспомогательные точки: шея, грудь, середины плеча и предплечья
        if helpers:
            for (hx, hy), name in pose.helper_points():
                cv2.circle(img, (int(hx), int(hy)), 3, HELPER, -1, cv2.LINE_AA)
                if name and labels:
                    w, _ = tx.text_size(name, 12)
                    tx.put(img, name, (int(hx) - w // 2, int(hy) - 9), 12, HELPER)

        # суставы
        for idx in (L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST):
            if not pose.visible(idx, min_vis):
                continue
            x, y = pts[idx]
            if idx in (L_ELBOW, R_ELBOW):
                cv2.circle(img, (x, y), 8, ELBOW, -1, cv2.LINE_AA)
                cv2.circle(img, (x, y), 8, (30, 30, 30), 1, cv2.LINE_AA)
                cv2.circle(img, (x, y), 3, (30, 30, 30), -1, cv2.LINE_AA)
            elif idx in (L_SHOULDER, R_SHOULDER):
                cv2.circle(img, (x, y), 6, BODY, -1, cv2.LINE_AA)
                cv2.circle(img, (x, y), 6, (30, 30, 30), 1, cv2.LINE_AA)
            else:
                # запястье: кольцо, закрашенное когда сшито с кистью
                fused = idx in pose.fused
                cv2.circle(img, (x, y), 5, FUSED if fused else BODY,
                           -1 if fused else 2, cv2.LINE_AA)

        if not labels:
            return
        for idx in (L_ELBOW, R_ELBOW, L_SHOULDER, R_SHOULDER):
            if not pose.visible(idx, min_vis):
                continue
            x, y = pts[idx]
            name = JOINT_LABELS[idx]
        col = BODY
        if idx in (L_ELBOW, R_ELBOW):
            col = ELBOW
            ang = pose.elbow_angle("L" if idx == L_ELBOW else "R")
            if ang is not None:
                name = f"{name} {ang:.0f}°"
        w, _ = tx.text_size(name, 13)
        tx.put(img, name, (x - w // 2, y - 14), 13, col)
    except Exception as e:
        logger.error(f"Ошибка при рисовании позы: {e}")


def draw_hud(img: np.ndarray, *, hands_count: int, gesture: str, fps: float,
             detect_ms: float, frame_ms: float, message: str = "",
             tracked_time: float = 0.0, pose_ms: float | None = None,
             pose_ok: bool = False) -> None:
    """Рисование HUD (панели информации) в нижней части экрана.
    
    Параметры:
        img: Изображение для рисования
        hands_count: Количество обнаруженных рук
        gesture: Текущий жест
        fps: Частота кадров
        detect_ms: Время детекции в миллисекундах
        frame_ms: Время обработки кадра в миллисекундах
        message: Сообщение для отображения
        tracked_time: Время отслеживания в секундах
        pose_ms: Время детекции позы (опционально)
        pose_ok: Флаг наличия позы
    """
    # Проверка входных данных
    if img is None or len(img.shape) != 3 or img.shape[2] != 3:
        logger.warning(f"Некорректное изображение для draw_hud: shape={img.shape if img is not None else None}")
        return
    
    h, w = img.shape[:2]
    
    # Нормализация входных параметров
    hands_count = max(0, int(hands_count))
    fps = float(fps) if fps is not None else 0.0
    detect_ms = float(detect_ms) if detect_ms is not None else 0.0
    frame_ms = float(frame_ms) if frame_ms is not None else 0.0
    tracked_time = float(tracked_time) if tracked_time is not None else 0.0
    message = str(message) if message is not None else ""
    gesture = str(gesture) if gesture is not None else "none"

    try:
        top = [("ОТСЛЕЖИВАНИЕ", 20, GOOD, True),
               (f"рук: {hands_count}", 17, LIGHT, False),
               (f"жест: {GESTURE_LABELS.get(gesture, gesture)}", 17, ACCENT, False)]
        if pose_ms is not None:
            top.append(("корпус: есть" if pose_ok else "корпус: нет", 17,
                        BODY if pose_ok else MUTED, False))
        fps_col = GOOD if fps >= 24 else (WARN if fps < 15 else ACCENT)
        bottom = [(f"кадр/с {fps:4.1f}", 16, fps_col, False),
                  (f"детекция {detect_ms:5.1f} мс", 16, LIGHT, False),
                  (f"отрисовка {frame_ms:4.1f} мс", 16, LIGHT, False),
                  (f"в кадре {tracked_time:5.1f} с", 16, LIGHT, False)]
        if pose_ms is not None:
            bottom.append((f"поза {pose_ms:4.1f} мс", 16, BODY, False))

        def row_width(items, gap=18):
            return sum(tx.text_size(t, s, b)[0] for t, s, _, b in items) + gap * (len(items) - 1)

        pw = max(row_width(top), row_width(bottom)) + 36
        rounded_panel(img, 6, h - 80, 6 + pw, h - 6, alpha=0.55)
        _row(img, top, 24, h - 46)
        _row(img, bottom, 24, h - 16)

        if message:
            mw, mh = tx.text_size(message, 24, True)
            rounded_panel(img, w // 2 - mw // 2 - 16, 18, w // 2 + mw // 2 + 16,
                          30 + mh + 12, alpha=0.7)
            tx.put_center(img, message, w // 2, 30 + mh, 24, ACCENT, bold=True)
    except Exception as e:
        logger.error(f"Ошибка при рисовании HUD: {e}")


EVENT_COLORS = {
    "gesture": (150, 230, 255),
    "hand": GOOD,
    "lost": WARN,
    "info": MUTED,
}


class PanelPlacer:
    """Решает, с какой стороны показать панель, и не даёт ей мигать.

    Наивное правило «руки правее середины — панель влево» переключается
    туда-сюда каждый раз, когда среднее пересекает центр. Здесь три защиты:

    * мёртвая зона: сторона меняется, только если центр внимания ушёл
      заметно за середину (по умолчанию на 15% ширины кадра);
    * выдержка: новое положение должно продержатьсяN кадров подряд;
    * пауза после переезда, за которую панель не трогают вовсе.
    """

    def __init__(self, margin: float = 0.15, hold_frames: int = 45,
                 cooldown_frames: int = 90) -> None:
        self.margin = margin
        self.hold_frames = hold_frames
        self.cooldown_frames = cooldown_frames
        self.left = False
        self._want = 0
        self._cooldown = 0

    def update(self, focus_x: float | None, width: int) -> bool:
        if _native.RUST_AVAILABLE:
            self.left, self._want, self._cooldown = _native.panel_update(
                self.margin, self.hold_frames, self.cooldown_frames,
                self.left, self._want, self._cooldown, focus_x, width,
            )
            return self.left
        if self._cooldown > 0:
            self._cooldown -= 1
            return self.left
        if focus_x is None:
            self._want = 0
            return self.left

        # панель должна уходить от точки внимания
        if focus_x > width * (0.5 + self.margin):
            want_left = True
        elif focus_x < width * (0.5 - self.margin):
            want_left = False
        else:
            self._want = 0                    # в мёртвой зоне ничего не меняем
            return self.left

        if want_left == self.left:
            self._want = 0
            return self.left

        self._want += 1
        if self._want >= self.hold_frames:
            self.left = want_left
            self._want = 0
            self._cooldown = self.cooldown_frames
        return self.left

    def reset(self, left: bool = False) -> None:
        self.left = left
        self._want = 0
        self._cooldown = 0


def focus_x(hands, pose=None) -> float | None:
    """Горизонтальный центр того, за чем следим: кисти и суставы рук.
    
    Возвращает среднее X-координат всех видимых рук и суставов позы.
    Если нет видимых точек, возвращает None.
    """
    xs = []
    
    # Сбор координат рук
    if hands:
        for hand in hands:
            try:
                if hand and hasattr(hand, 'center'):
                    x = hand.center[0]
                    if x is not None and np.isfinite(x):
                        xs.append(float(x))
            except (AttributeError, TypeError, ValueError) as e:
                logger.debug(f"Ошибка при получении координат руки: {e}")
                continue
    
    # Сбор координат позы
    if pose is not None:
        try:
            from .pose import L_ELBOW, L_SHOULDER, R_ELBOW, R_SHOULDER
            for i in (L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW):
                if pose.visible(i):
                    x = pose.point(i)[0]
                    if x is not None and np.isfinite(x):
                        xs.append(float(x))
        except (AttributeError, TypeError, ValueError) as e:
            logger.debug(f"Ошибка при получении координат позы: {e}")
    
    # Возврат среднего значения или None
    if xs:
        try:
            return float(np.mean(xs))
        except Exception as e:
            logger.warning(f"Ошибка при вычислении среднего X координат: {e}")
            return None
    
    return None


def draw_telemetry(img: np.ndarray, *, hands, gestures: dict, events,
                   total: int, cursor=None, side: str = "auto", pose=None,
                   left: bool | None = None) -> None:
    """Панель телеметрии: сырое состояние распознавателя + журнал событий.

    Сторону выбирает PanelPlacer (передаётся через left), чтобы решение
    сохранялось между кадрами и панель не прыгала.
    """
    h, w = img.shape[:2]
    pw = 350
    if side == "left":
        left = True
    elif side == "right":
        left = False
    elif left is None:
        left = False
    x0 = 10 if left else w - pw - 10
    y0 = 10
    x1, y1 = x0 + pw, min(h - 92, y0 + (430 if pose is not None else 336))
    rounded_panel(img, x0, y0, x1, y1, alpha=0.88)
    cv2.rectangle(img, (x0, y0), (x1, y1), (80, 78, 86), 1, cv2.LINE_AA)

    y = y0 + 30
    tx.put(img, "ТЕЛЕМЕТРИЯ", (x0 + 16, y), 19, GOOD, bold=True)
    y += 26
    pos = f"({int(cursor[0])}, {int(cursor[1])})" if cursor else "—"
    tx.put(img, f"указательный: {pos}", (x0 + 16, y), 16, LIGHT)

    if not hands:
        y += 26
        tx.put(img, "рук в кадре нет", (x0 + 16, y), 16, WARN)

    for hand in hands[:2]:
        y += 27
        g = gestures.get(hand.handedness, "none")
        name = "Правая" if hand.handedness == "Right" else "Левая"
        tx.put(img, f"{name}: {GESTURE_LABELS.get(g, g)}",
               (x0 + 16, y), 17, EVENT_COLORS["gesture"])
        y += 22
        # состояние каждого пальца — сырой вход распознавателя
        step = (pw - 44) // 5
        fx = x0 + 22 + step // 2
        for fname, up in zip(FINGER_NAMES, hand.fingers or [0] * 5):
            cv2.circle(img, (fx, y - 5), 5, GOOD if up else (70, 70, 76), -1, cv2.LINE_AA)
            lw, _ = tx.text_size(fname, 11)
            tx.put(img, fname, (fx - lw // 2, y + 14), 11,
                   LIGHT if up else (120, 120, 126))
            fx += step
        y += 28
        tx.put(img, f"щипок {hand.pinch_distance():.2f}   ладонь {hand.palm_size:.0f}px"
                    f"   точность {hand.score:.2f}",
               (x0 + 16, y), 14, (190, 190, 196))

    if pose is not None:
        y += 18
        cv2.line(img, (x0 + 14, y), (x1 - 14, y), (90, 88, 94), 1)
        y += 24
        tx.put(img, "КОРПУС", (x0 + 16, y), 16, BODY, bold=True)
        y += 22
        from .pose import L_ELBOW, R_ELBOW
        for key, idx in (("L", L_ELBOW), ("R", R_ELBOW)):
            ang = pose.elbow_angle(key)
            # индексы анатомические, а кадр зеркальный — подписываем как на экране
            shown = f"{pose.side_name(idx).lower()} локоть"
            val = f"{ang:5.0f}°" if ang is not None else "   — "
            tx.put(img, f"{shown}: {val}", (x0 + 16, y), 14,
                   ELBOW if ang is not None else MUTED)
            y += 20
        tilt = pose.shoulder_tilt
        width = pose.shoulder_width
        tx.put(img, f"наклон плеч: {tilt:5.1f}°" if tilt is not None
               else "наклон плеч: —", (x0 + 16, y), 14, LIGHT)
        y += 20
        tx.put(img, f"ширина плеч: {width:.0f}px   ключицы: "
                    f"{len(pose.clavicles())}/2", (x0 + 16, y), 14, LIGHT)

    y += 16
    cv2.line(img, (x0 + 14, y), (x1 - 14, y), (90, 88, 94), 1)
    y += 22
    tx.put(img, f"события ({total})", (x0 + 16, y), 15, MUTED)
    y += 21

    now = time.time()
    max_rows = max(0, (y1 - y - 8) // 20)
    for ts, kind, text in list(events)[-max_rows:]:
        tx.put(img, f"{now - ts:4.1f}с  {text}"[:44], (x0 + 16, y), 14,
               EVENT_COLORS.get(kind, LIGHT))
        y += 20


HELP_LINES = [
    ("ОТСЛЕЖИВАНИЕ РУК — приложение ничего не рисует", GOOD),
    ("", None),
    ("РАСПОЗНАВАЕМЫЕ ЖЕСТЫ", ACCENT),
    ("указательный палец ......... указательный", None),
    ("два пальца (V) ............. два пальца", None),
    ("три пальца ................. три пальца", None),
    ("щипок (большой + указ.) .... щипок", None),
    ("кулак ...................... кулак", None),
    ("раскрытая ладонь ........... ладонь", None),
    ("указательный + мизинец ..... коза", None),
    ("большой + мизинец .......... шака", None),
    ("кольцо ОК .................. окей", None),
    ("", None),
    ("ЧТО ОТСЛЕЖИВАЕТСЯ", ACCENT),
    ("кисти — 21 точка на каждую руку", None),
    ("корпус — плечи, ключицы, локти, предплечья", None),
    ("доп. точки — шея, грудь, середины сегментов рук", None),
    ("ноги не отслеживаются", None),
    ("", None),
    ("КЛАВИШИ (латинская раскладка)", ACCENT),
    ("L — скелет кисти            K — скелет корпуса", None),
    ("N — номера точек            J — подписи суставов", None),
    ("U — нижняя панель           E — телеметрия", None),
    ("P — сторона панели          M — зеркало", None),
    ("S — сохранить кадр и журнал событий", None),
    ("C — очистить журнал         H — эта справка", None),
    ("Q или ESC — выход", None),
]


def draw_help(img: np.ndarray) -> None:
    h, w = img.shape[:2]
    bw, bh = 620, 27 * len(HELP_LINES) + 44
    x0, y0 = (w - bw) // 2, max(10, (h - bh) // 2)
    rounded_panel(img, x0, y0, x0 + bw, y0 + bh, alpha=0.9)
    for i, (line, col) in enumerate(HELP_LINES):
        if not line:
            continue
        tx.put(img, line, (x0 + 26, y0 + 38 + i * 27), 16, col or LIGHT,
               bold=col is not None)
