#!/usr/bin/env python3
"""Бесконтактное управление ПК жестами рук.

    python main.py                     # камера 0, реальные действия
    python main.py --dry-run           # ничего не нажимать, только лог команд
    python main.py --source clip.mp4   # проверка на видеофайле
    python main.py --list-actions      # показать привязку жестов и выйти
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from handtrack import _rust
from handtrack.app import ControlApp
from handtrack.config import Config
from handtrack.gestures import GESTURE_LABELS


def main() -> int:
    ap = argparse.ArgumentParser(description="Бесконтактное управление ПК жестами рук")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--camera", type=int, help="индекс камеры")
    ap.add_argument("--source", help="видеофайл вместо камеры")
    ap.add_argument("--width", type=int)
    ap.add_argument("--height", type=int)
    ap.add_argument("--hands", type=int, choices=[1, 2])
    ap.add_argument("--no-thread", action="store_true", help="детекция в основном потоке")
    ap.add_argument("--every", type=int, help="детекция каждый N-й кадр")
    ap.add_argument("--dry-run", action="store_true", help="не выполнять действия ОС")
    ap.add_argument("--no-preview", action="store_true", help="не показывать окно")
    ap.add_argument("--no-cursor", action="store_true", help="не двигать курсор")
    ap.add_argument("--backend", choices=["auto", "pyautogui", "win32", "xdotool", "dry_run"])
    ap.add_argument("--trigger", choices=["edge", "hold"])
    ap.add_argument("--list-actions", action="store_true", help="показать карту жестов и выйти")
    ap.add_argument("--verbose", "-v", action="store_true")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    level = logging.DEBUG if args.debug else (logging.INFO if args.verbose else logging.WARNING)
    logging.basicConfig(level=level, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                        datefmt="%H:%M:%S")

    try:
        cfg = Config.load(args.config)
    except Exception as e:
        print(f"Ошибка загрузки конфигурации: {e}", file=sys.stderr)
        return 1

    for key, value in (
        ("camera.index", args.camera), ("camera.source", args.source),
        ("camera.width", args.width), ("camera.height", args.height),
        ("tracking.max_hands", args.hands), ("tracking.detect_every_n", args.every),
        ("control.backend", args.backend), ("control.trigger", args.trigger),
    ):
        if value is not None:
            cfg.set(key, value)
    if args.no_thread:
        cfg.set("tracking.threaded", False)
    if args.no_preview:
        cfg.set("control.preview", False)
    if args.no_cursor:
        cfg.set("control.cursor.enabled", False)

    if args.list_actions:
        print("Жесты и действия:")
        for gesture, label in GESTURE_LABELS.items():
            print(f"  {gesture:8s} ({label:14s}) → {cfg.get(f'actions.{gesture}')}")
        print(f"Пауза: удерживать {cfg.get('control.pause_gesture')} "
              f"{cfg.get('control.pause_hold_sec')} с")
        return 0

    try:
        app = ControlApp(cfg, dry_run=args.dry_run)
    except Exception as e:
        print(f"Ошибка запуска: {e}", file=sys.stderr)
        return 1

    dry = not app.dispatcher.enabled or app.backend.name == "dry_run"
    print(f"Запущено: {app.cap.info()} | backend={app.backend.name} | "
          f"{'DRY RUN (действия не выполняются)' if dry else 'УПРАВЛЕНИЕ'} | "
          f"ядра={_rust.native_info()}")
    if dry and not args.dry_run:
        print("ВНИМАНИЕ: настоящий бэкенд ОС не запустился, поэтому курсор и клавиши "
              "управляться не будут. Выполните: pip install -r requirements.txt "
              "(на Windows/macOS нужен pyautogui; в строке запуска должно быть "
              "backend=pyautogui/win32 и УПРАВЛЕНИЕ).", file=sys.stderr)
    print("P — пауза, M — зеркало, S — сохранить журнал, H — справка, Q — выход")

    try:
        app.run()
    except KeyboardInterrupt:
        print("\nОстановлено пользователем.")
    except Exception as e:
        print(f"Ошибка во время работы: {e}", file=sys.stderr)
        app.close()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
