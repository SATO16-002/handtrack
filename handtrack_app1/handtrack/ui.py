"""Минимальный предпросмотр для бесконтактного управления.

Окно нужно только чтобы видеть, что распознаёт программа и какое действие
было выполнено; само управление работает и без него (`control.preview: false`).
"""
from __future__ import annotations

import cv2
import numpy as np

from . import text as tx
from .gestures import GESTURE_LABELS

DARK = (32, 30, 34)
LIGHT = (240, 240, 240)
ACCENT = (255, 190, 60)
GOOD = (120, 235, 120)
WARN = (110, 130, 255)
MUTED = (170, 170, 176)
SKELETON = (90, 200, 120)

HELP_LINES = [
    ("ЖЕСТОВОЕ УПРАВЛЕНИЕ ПК", GOOD),
    ("", None),
    ("P — пауза / продолжить    M — зеркало", None),
    ("S — сохранить журнал      H — справка", None),
    ("Q или ESC — выход", None),
    ("", None),
    ("Удержание pause_gesture (по умолчанию кулак)", ACCENT),
    ("включает и выключает управление без клавиатуры", None),
]


def _panel(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, alpha: float = 0.7) -> None:
    h, w = img.shape[:2]
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(w, int(x1)), min(h, int(y1))
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    cv2.addWeighted(np.full_like(roi, DARK), alpha, roi, 1 - alpha, 0, roi)


def draw_landmarks(img: np.ndarray, hands, connections) -> None:
    for hand in hands or []:
        pts = hand.landmarks[:, :2].astype(np.int32)
        for a, b in connections:
            cv2.line(img, tuple(pts[a]), tuple(pts[b]), SKELETON, 1, cv2.LINE_AA)
        for p in pts:
            cv2.circle(img, tuple(p), 2, (255, 255, 255), -1, cv2.LINE_AA)


def draw_scroll_wheel(img: np.ndarray, center, direction: int = 0, offset: float = 0.0) -> None:
    """Индикатор колесика мыши рядом с курсором, пока активна прокрутка жестом.

    Рисуется только на время жеста: вызывающий код не вызывает функцию после
    того, как жест убран, поэтому колесико исчезает вместе с жестом.
    direction: +1 — прокрутка вверх, -1 — вниз, 0 — направление ещё не задано.
    """
    if center is None or img is None:
        return
    h, w = img.shape[:2]
    cx = int(min(max(center[0] + 34, 22), max(22, w - 22)))
    cy = int(min(max(center[1], 46), max(46, h - 46)))
    half_w, half_h = 16, 42
    _panel(img, cx - half_w, cy - half_h, cx + half_w, cy + half_h, 0.82)
    cv2.rectangle(img, (cx - half_w, cy - half_h), (cx + half_w, cy + half_h), LIGHT, 1, cv2.LINE_AA)

    up_col = ACCENT if direction > 0 else MUTED
    down_col = ACCENT if direction < 0 else MUTED

    def arrow(tip_y: int, base_y: int, color) -> None:
        pts = np.array([[cx - 7, base_y], [cx + 7, base_y], [cx, tip_y]], np.int32)
        cv2.fillPoly(img, [pts], color, cv2.LINE_AA)

    arrow(cy - 34, cy - 23, up_col)
    arrow(cy + 34, cy + 23, down_col)

    # Само колесико: вертикальная линия и метка, смещённая остатком движения.
    cv2.line(img, (cx, cy - 15), (cx, cy + 15), LIGHT, 2, cv2.LINE_AA)
    tick_y = int(cy + max(-1.0, min(1.0, float(offset))) * 9)
    cv2.line(img, (cx - 6, tick_y), (cx + 6, tick_y), ACCENT, 3, cv2.LINE_AA)


def _status_state(paused: bool, enabled: bool, backend: str) -> tuple[str, tuple[int, int, int]]:
    if paused:
        return "ПАУЗА", WARN
    if not enabled or backend == "dry_run":
        return "СУХОЙ ЗАПУСК", ACCENT
    return "УПРАВЛЕНИЕ", GOOD


def draw_status(img: np.ndarray, *, gesture: str, paused: bool, enabled: bool,
                backend: str, last_action: str = "", cursor=None,
                detect_ms: float = 0.0, message: str = "",
                hand_side: str = "—", fingers: str = "") -> None:
    h, w = img.shape[:2]
    state, state_col = _status_state(paused, enabled, backend)
    top = [(state, 18, state_col, True),
           (f"жест: {GESTURE_LABELS.get(gesture, gesture)}", 16, LIGHT, False),
           (f"backend: {backend}", 15, MUTED, False)]
    bottom = [(f"последнее действие: {last_action or '—'}", 15, LIGHT, False),
              (f"курсор: {f'({int(cursor[0])}, {int(cursor[1])})' if cursor else '—'}", 15, MUTED, False),
              (f"рука: {hand_side} · пальцы: {fingers or '—'}", 15, MUTED, False),
              (f"det {detect_ms:.0f} мс", 15, MUTED, False)]

    def width(items: list[tuple], gap: int = 16) -> int:
        return sum(tx.text_size(t, s, b)[0] for t, s, _, b in items) + gap * (len(items) - 1)

    pw = max(width(top), width(bottom)) + 32
    _panel(img, 6, 6, 6 + pw, 40, 0.72)
    _panel(img, 6, h - 36, 6 + pw, h - 6, 0.72)
    x = 22
    for text, size, col, bold in top:
        tx.put(img, text, (x, 32), size, col, bold=bold)
        x += tx.text_size(text, size, bold)[0] + 16
    x = 22
    for text, size, col, bold in bottom:
        tx.put(img, text, (x, h - 12), size, col, bold=bold)
        x += tx.text_size(text, size, bold)[0] + 16

    if message:
        mw, mh = tx.text_size(message, 22, True)
        _panel(img, w // 2 - mw // 2 - 14, 48, w // 2 + mw // 2 + 14, 60 + mh, 0.8)
        tx.put_center(img, message, w // 2, 56 + mh, 22, ACCENT, bold=True)


def draw_help(img: np.ndarray) -> None:
    h, w = img.shape[:2]
    bw, bh = 560, 27 * len(HELP_LINES) + 40
    x0, y0 = (w - bw) // 2, max(10, (h - bh) // 2)
    _panel(img, x0, y0, x0 + bw, y0 + bh, 0.9)
    for i, (line, col) in enumerate(HELP_LINES):
        if line:
            tx.put(img, line, (x0 + 24, y0 + 36 + i * 27), 16, col or LIGHT, bold=col is not None)
