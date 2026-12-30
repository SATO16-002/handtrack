"""Исполнители действий ОС: pyautogui, xdotool и безопасный dry_run.

Ни один бэкенд не импортируется при запуске, если он не выбран: программа
остаётся работоспособной в headless-окружении и в тестах.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
from typing import Sequence

logger = logging.getLogger(__name__)

# Человекочитаемые имена → (pyautogui, xdotool)
KEY_ALIASES: dict[str, tuple[str, str]] = {
    "up": ("up", "Up"),
    "down": ("down", "Down"),
    "left": ("left", "Left"),
    "right": ("right", "Right"),
    "enter": ("enter", "Return"),
    "return": ("enter", "Return"),
    "space": ("space", "space"),
    "esc": ("esc", "Escape"),
    "escape": ("esc", "Escape"),
    "tab": ("tab", "Tab"),
    "backspace": ("backspace", "BackSpace"),
    "delete": ("delete", "Delete"),
    "del": ("delete", "Delete"),
    "home": ("home", "Home"),
    "end": ("end", "End"),
    "pageup": ("pageup", "Prior"),
    "pagedown": ("pagedown", "Next"),
    "ctrl": ("ctrl", "Control_L"),
    "control": ("ctrl", "Control_L"),
    "alt": ("alt", "Alt_L"),
    "shift": ("shift", "Shift_L"),
    "win": ("win", "Super_L"),
    "meta": ("win", "Super_L"),
    "cmd": ("win", "Super_L"),
}

MOUSE_BUTTONS = {"left": 1, "middle": 2, "right": 3}


def normalize_key(key: str, backend: str) -> str:
    name = str(key).strip().lower()
    if name in KEY_ALIASES:
        return KEY_ALIASES[name][0 if backend == "pyautogui" else 1]
    if name.startswith("f") and name[1:].isdigit():
        return name if backend == "pyautogui" else name.upper()
    if len(name) == 1:
        return name
    return name if backend == "pyautogui" else name.capitalize()


def _has_display() -> bool:
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


class ActionBackend:
    name = "base"

    def screen_size(self) -> tuple[int, int]:
        raise NotImplementedError

    def move_to(self, x: int, y: int) -> None:
        raise NotImplementedError

    def click(self, button: str = "left", clicks: int = 1) -> None:
        raise NotImplementedError

    def key(self, key: str) -> None:
        raise NotImplementedError

    def hotkey(self, keys: Sequence[str]) -> None:
        raise NotImplementedError

    def scroll(self, clicks: int) -> None:
        """Положительное число — вверх, отрицательное — вниз."""
        raise NotImplementedError

    def command(self, cmd: str) -> None:
        raise NotImplementedError


class DryRunBackend(ActionBackend):
    """Ничего не делает с ОС, только записывает и логирует команды."""

    name = "dry_run"

    def __init__(self, screen: tuple[int, int] = (1920, 1080)) -> None:
        self.screen = screen
        self.history: list[tuple[str, tuple]] = []

    def _record(self, op: str, *args) -> None:
        self.history.append((op, args))
        logger.info("[dry_run] %s %s", op, args)

    def screen_size(self) -> tuple[int, int]:
        return self.screen

    def move_to(self, x: int, y: int) -> None:
        self._record("move_to", int(x), int(y))

    def click(self, button: str = "left", clicks: int = 1) -> None:
        self._record("click", button, int(clicks))

    def key(self, key: str) -> None:
        self._record("key", key)

    def hotkey(self, keys: Sequence[str]) -> None:
        self._record("hotkey", tuple(keys))

    def scroll(self, clicks: int) -> None:
        self._record("scroll", int(clicks))

    def command(self, cmd: str) -> None:
        self._record("command", cmd)


class PyAutoGUIBackend(ActionBackend):
    name = "pyautogui"

    def __init__(self) -> None:
        import pyautogui  # импорт может упасть без X11/Wayland

        self._pg = pyautogui
        pyautogui.FAILSAFE = True      # движение в угол экрана аварийно останавливает
        pyautogui.PAUSE = 0.02

    def screen_size(self) -> tuple[int, int]:
        size = self._pg.size()
        return int(size.width), int(size.height)

    def move_to(self, x: int, y: int) -> None:
        self._pg.moveTo(int(x), int(y), duration=0)

    def click(self, button: str = "left", clicks: int = 1) -> None:
        self._pg.click(button=button, clicks=int(clicks), interval=0.08)

    def key(self, key: str) -> None:
        self._pg.press(normalize_key(key, "pyautogui"))

    def hotkey(self, keys: Sequence[str]) -> None:
        self._pg.hotkey(*(normalize_key(k, "pyautogui") for k in keys))

    def scroll(self, clicks: int) -> None:
        self._pg.scroll(int(clicks))

    def command(self, cmd: str) -> None:
        subprocess.Popen(cmd, shell=True, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)


class XdotoolBackend(ActionBackend):
    """Linux-бэкенд без дополнительных Python-библиотек."""

    name = "xdotool"

    def __init__(self) -> None:
        if not shutil.which("xdotool"):
            raise RuntimeError("xdotool не установлен")

    def _run(self, *args: str) -> str:
        res = subprocess.run(["xdotool", *args], capture_output=True, text=True, timeout=3)
        if res.returncode != 0:
            logger.warning("xdotool %s: %s", " ".join(args), res.stderr.strip())
        return res.stdout.strip()

    def screen_size(self) -> tuple[int, int]:
        parts = self._run("getdisplaygeometry").split()
        if len(parts) == 2:
            return int(parts[0]), int(parts[1])
        return 1920, 1080

    def move_to(self, x: int, y: int) -> None:
        self._run("mousemove", "--sync", str(int(x)), str(int(y)))

    def click(self, button: str = "left", clicks: int = 1) -> None:
        self._run("click", "--repeat", str(int(clicks)), "--delay", "80",
                  str(MOUSE_BUTTONS.get(button, 1)))

    def key(self, key: str) -> None:
        self._run("key", "--clearmodifiers", normalize_key(key, "xdotool"))

    def hotkey(self, keys: Sequence[str]) -> None:
        combo = "+".join(normalize_key(k, "xdotool") for k in keys)
        self._run("key", "--clearmodifiers", combo)

    def scroll(self, clicks: int) -> None:
        button = "4" if clicks > 0 else "5"
        self._run("click", "--repeat", str(abs(int(clicks))), "--delay", "40", button)

    def command(self, cmd: str) -> None:
        subprocess.Popen(cmd, shell=True, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)


def resolve_backend(cfg, dry_run: bool = False) -> ActionBackend:
    """Выбрать бэкенд; при отсутствии реального всегда откатиться на dry_run."""
    screen = tuple(cfg.get("control.cursor.dry_screen", (1920, 1080)))
    name = str(cfg.get("control.backend", "auto")).lower()
    if dry_run or name == "dry_run":
        return DryRunBackend(screen)

    if name == "auto":
        if not _has_display():
            logger.warning("Нет DISPLAY/WAYLAND_DISPLAY — работает сухой запуск (dry_run)")
            return DryRunBackend(screen)
        for candidate in ("pyautogui", "xdotool"):
            try:
                if candidate == "pyautogui":
                    return PyAutoGUIBackend()
                return XdotoolBackend()
            except Exception as exc:
                logger.info("Бэкенд %s недоступен: %s", candidate, exc)
        logger.warning("Реальный бэкенд не найден — работает сухой запуск (dry_run)")
        return DryRunBackend(screen)

    if name == "pyautogui":
        return PyAutoGUIBackend()
    if name == "xdotool":
        return XdotoolBackend()
    raise ValueError(f"Неизвестный control.backend: {name}")
