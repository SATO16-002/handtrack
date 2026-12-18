#!/usr/bin/env python3
"""Hand Tracker — отслеживание рук и жестов. Ничего не рисует.

    python main.py                     # камера 0
    python main.py --camera 1
    python main.py --source clip.mp4   # воспроизводимый прогон вместо камеры
    python main.py --no-thread         # детекция в основном потоке (отладка)
    python main.py --debug             # вывод отладочной информации
    python main.py --verbose           # подробный вывод
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from handtrack.app import HandTrackerApp
from handtrack.config import Config


def main() -> int:
    ap = argparse.ArgumentParser(description="Hand Tracker — отслеживание рук и жестов")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--camera", type=int)
    ap.add_argument("--source", help="видеофайл вместо камеры")
    ap.add_argument("--width", type=int)
    ap.add_argument("--height", type=int)
    ap.add_argument("--hands", type=int, help="сколько рук отслеживать (1 или 2)")
    ap.add_argument("--no-thread", action="store_true")
    ap.add_argument("--every", type=int, help="детекция каждый N-й кадр")
    ap.add_argument("--debug", action="store_true", help="вывод отладочной информации")
    ap.add_argument("--verbose", "-v", action="store_true", help="подробный вывод")
    args = ap.parse_args()
    
    # Настройка логирования
    log_level = logging.WARNING
    if args.verbose:
        log_level = logging.INFO
    if args.debug:
        log_level = logging.DEBUG
    
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )
    
    logger = logging.getLogger(__name__)
    logger.info(f"Запуск Hand Tracker с уровнем логирования: {logging.getLevelName(log_level)}")

    try:
        cfg = Config.load(args.config)
        logger.info(f"Конфигурация загружена из {args.config}")
    except Exception as e:
        logger.error(f"Ошибка загрузки конфигурации: {e}")
        print(f"Ошибка загрузки конфигурации: {e}", file=sys.stderr)
        return 1
    
    # Применение аргументов командной строки
    if args.camera is not None:
        cfg.set("camera.index", args.camera)
        logger.debug(f"Установлена камера: {args.camera}")
    if args.source:
        cfg.set("camera.source", args.source)
        logger.debug(f"Установлен видеофайл: {args.source}")
    if args.width:
        cfg.set("camera.width", args.width)
        logger.debug(f"Установлена ширина: {args.width}")
    if args.height:
        cfg.set("camera.height", args.height)
        logger.debug(f"Установлена высота: {args.height}")
    if args.hands:
        cfg.set("tracking.max_hands", args.hands)
        logger.debug(f"Установлено количество рук: {args.hands}")
    if args.no_thread:
        cfg.set("tracking.threaded", False)
        logger.debug("Отключены потоки детекции")
    if args.every:
        cfg.set("tracking.detect_every_n", args.every)
        logger.debug(f"Установлена детекция каждый {args.every}-й кадр")

    try:
        logger.info("Инициализация HandTrackerApp...")
        app = HandTrackerApp(cfg)
        logger.info("HandTrackerApp успешно инициализирован")
    except RuntimeError as e:
        logger.error(f"Ошибка запуска приложения: {e}")
        print(f"Ошибка запуска: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        logger.error(f"Неожиданная ошибка запуска: {e}")
        print(f"Критическая ошибка: {e}", file=sys.stderr)
        return 1

    print(f"Отслеживание рук запущено: {app.cap.info()}.  H — справка, Q — выход.")
    logger.info(f"Приложение запущено: {app.cap.info()}")
    
    try:
        app.run()
        logger.info("Приложение успешно завершено")
    except KeyboardInterrupt:
        logger.info("Приложение прервано пользователем (Ctrl+C)")
        print("\nПриложение прервано пользователем.")
    except Exception as e:
        logger.error(f"Неожиданная ошибка во время выполнения: {e}")
        print(f"\nКритическая ошибка во время выполнения: {e}", file=sys.stderr)
        return 1
    
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
