"""Отрисовка русского текста поверх кадра.

`cv2.putText` использует встроенные векторные шрифты Hershey, где кириллицы
нет — русские строки превращаются в «???». Поэтому текст рендерится через
Pillow, но не покадрово: наивный вариант (перегнать весь кадр в PIL и обратно)
стоит ~11 мс на 720p, что съело бы весь бюджет.

Здесь каждая строка растеризуется один раз и кладётся в кэш уже в виде
премультиплицированного спрайта и инвертированной альфы. Наложение выполняется на Rust, а при его отсутствии —
двумя операциями OpenCV на маленьком ROI: 0.12 мс на 12 строк против 0.09 мс
у putText, то есть кириллица достаётся практически бесплатно.

ВАЖНО: Все ошибки рендеринга текста логируются для упрощения отладки.
"""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import _rust as _native

logger = logging.getLogger(__name__)

# Пути к шрифтам с кириллицей: Linux, Windows, macOS
FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
]
FONT_BOLD_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
]


def _find_font(candidates: list[str]) -> str | None:
    """Поиск шрифта с кириллицей в системе."""
    for p in candidates:
        if Path(p).exists():
            logger.debug(f"Найден шрифт с кириллицей: {p}")
            return p
    
    logger.warning("Не найден шрифт с кириллицей. Будет использован стандартный шрифт OpenCV.")
    logger.debug(f"Искали шрифты по путям: {candidates}")
    return None


FONT_PATH = _find_font(FONT_CANDIDATES)
FONT_BOLD_PATH = _find_font(FONT_BOLD_CANDIDATES) or FONT_PATH
HAS_FONT = FONT_PATH is not None

_font_cache: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}
_sprite_cache: dict[tuple, tuple] = {}
_MAX_SPRITES = 4096


def _font(size: int, bold: bool) -> ImageFont.FreeTypeFont:
    """Получение объекта шрифта из кэша или создание нового."""
    key = (size, bold)
    f = _font_cache.get(key)
    if f is None:
        path = FONT_BOLD_PATH if bold else FONT_PATH
        try:
            f = ImageFont.truetype(path, size)
            _font_cache[key] = f
            logger.debug(f"Создан новый объект шрифта: size={size}, bold={bold}")
        except Exception as e:
            logger.error(f"Ошибка загрузки шрифта {path} размером {size}: {e}")
            # Возвращаем шрифт по умолчанию
            f = ImageFont.load_default()
    return f


def _sprite(text: str, size: int, color: tuple[int, int, int], bold: bool):
    """Премультиплицированный спрайт строки + инвертированная альфа."""
    key = (text, size, color, bold)
    hit = _sprite_cache.get(key)
    if hit is not None:
        return hit

    try:
        font = _font(size, bold)
        x0, y0, x1, y1 = font.getbbox(text)
        w, h = max(1, x1 - x0 + 2), max(1, y1 - y0 + 2)
        im = Image.new("L", (w, h), 0)
        ImageDraw.Draw(im).text((-x0 + 1, -y0 + 1), text, font=font, fill=255)
        alpha = np.array(im, np.uint8)
        if _native.RUST_AVAILABLE:
            premult, inv = _native.prepare_sprite(alpha, color)
        else:
            a3 = cv2.cvtColor(alpha, cv2.COLOR_GRAY2BGR)
            premult = cv2.multiply(np.full((h, w, 3), color, np.uint8), a3, scale=1 / 255.0)
            inv = cv2.bitwise_not(a3)

        if len(_sprite_cache) > _MAX_SPRITES:      # страховка от роста на текучем тексте
            logger.debug(f"Очистка кэша спрайтов (превышен лимит {_MAX_SPRITES})")
            _sprite_cache.clear()
        
        _sprite_cache[key] = (premult, inv, w, h, -y0 + 1)
        logger.debug(f"Создан новый спрайт: '{text[:20]}...', size={size}, bold={bold}")
        return _sprite_cache[key]
    
    except Exception as e:
        logger.error(f"Ошибка создания спрайта для текста '{text[:20]}...': {e}")
        # Возвращаем пустой спрайт в случае ошибки
        empty = np.zeros((1, 1, 3), np.uint8)
        return empty, empty, 1, 1, 0


def text_size(text: str, size: int = 18, bold: bool = False) -> tuple[int, int]:
    if not HAS_FONT:
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size / 32.0, 1)
        return w, h
    pm, inv, w, h, _ = _sprite(text, size, (255, 255, 255), bold)
    return w, h


def put(img: np.ndarray, text: str, org: tuple[int, int],
        size: int = 18, color: tuple[int, int, int] = (255, 255, 255),
        bold: bool = False, baseline: bool = True) -> None:
    """Нарисовать строку. org — левый нижний угол (как у cv2.putText),
    если baseline=True, иначе левый верхний."""
    if not text:
        return
    
    # Проверка входных данных
    if img is None or len(img.shape) != 3 or img.shape[2] != 3:
        logger.warning(f"Некорректное изображение для текста: shape={img.shape if img is not None else None}")
        return
    
    try:
        if not HAS_FONT:      # шрифта нет — не падаем, рисуем чем есть
            cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, size / 32.0,
                        color, 2 if bold else 1, cv2.LINE_AA)
            return

        premult, inv, w, h, _ = _sprite(text, size, color, bold)
        x, y = int(org[0]), int(org[1])
        if baseline:
            y -= h - max(2, size // 4)      # приблизительный переход к верхнему краю

        if _native.RUST_AVAILABLE and _native.blend_sprite(img, premult, inv, x, y):
            return

        H, W = img.shape[:2]
        # обрезаем спрайт по границам кадра, чтобы текст у края не пропадал целиком
        sx0, sy0 = max(0, -x), max(0, -y)
        dx0, dy0 = max(0, x), max(0, y)
        dx1, dy1 = min(W, x + w), min(H, y + h)
        if dx1 <= dx0 or dy1 <= dy0:
            return
        sx1, sy1 = sx0 + (dx1 - dx0), sy0 + (dy1 - dy0)

        roi = img[dy0:dy1, dx0:dx1]
        tmp = cv2.multiply(roi, inv[sy0:sy1, sx0:sx1], scale=1 / 255.0)
        cv2.add(tmp, premult[sy0:sy1, sx0:sx1], roi)
        
    except Exception as e:
        logger.error(f"Ошибка отрисовки текста '{text[:20]}...': {e}")
        # Пытаемся использовать OpenCV как зап��сной вариант
        try:
            cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, size / 32.0,
                        color, 2 if bold else 1, cv2.LINE_AA)
        except Exception as e2:
            logger.error(f"Ошибка и в запасном варианте OpenCV: {e2}")


def put_center(img: np.ndarray, text: str, center_x: int, y: int,
               size: int = 18, color=(255, 255, 255), bold: bool = False) -> None:
    w, _ = text_size(text, size, bold)
    put(img, text, (int(center_x - w / 2), y), size, color, bold)
