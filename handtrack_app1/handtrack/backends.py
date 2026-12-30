"""Исполнители действий ОС: pyautogui, xdotool и безопасный dry_run.

Ни один бэкенд не импортируется при запуске, если он не выбран: программа
остаётся работоспособной в headless-окружении и в тестах.
"""
from __future__ import annotations

import ctypes
import logging
import os
import shutil
import subprocess
import sys
import time
from ctypes import wintypes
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
    """Есть ли DISPLAY/WAYLAND_DISPLAY (проверка нужна только под Linux)."""
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _is_windows() -> bool:
    return sys.platform.startswith("win")


def _is_macos() -> bool:
    return sys.platform == "darwin"


def _is_linux() -> bool:
    return sys.platform.startswith("linux")


def _install_hint() -> str:
    if _is_linux():
        return ("установите pyautogui: pip install pyautogui "
                "(для Linux также может понадобиться пакет xdotool)")
    return "установите pyautogui: pip install pyautogui (или pip install -r requirements.txt)"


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
        try:
            import pyautogui  # импорт может упасть без X11/Wayland
        except Exception as exc:
            raise RuntimeError(f"pyautogui недоступен ({exc}); {_install_hint()}") from exc

        self._pg = pyautogui
        pyautogui.FAILSAFE = True      # движение в угол экрана аварийно останавливает
        pyautogui.PAUSE = 0.02
        # Проверяем бэкенд сразу: без этого отсутствие дисплея/прав ОС
        # выглядело бы как «программа работает, но курсором не управляет».
        try:
            width, height = self.screen_size()
        except Exception as exc:
            raise RuntimeError(f"pyautogui не смог определить экран ({exc})") from exc
        if width <= 0 or height <= 0:
            raise RuntimeError(f"pyautogui вернул некорректный размер экрана: {width}x{height}")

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
            raise RuntimeError("xdotool не установлен (Linux: apt install xdotool)")
        # Сразу проверяем, что X11-дисплей отвечает, иначе курсор не двинется.
        parts = self._run("getdisplaygeometry").split()
        if len(parts) != 2:
            raise RuntimeError("xdotool не смог определить размер экрана (нужен X11-дисплей)")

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


_WIN32_VK: dict[str, int] = {
    "backspace": 0x08, "tab": 0x09, "enter": 0x0D, "return": 0x0D,
    "shift": 0x10, "ctrl": 0x11, "control": 0x11, "alt": 0x12,
    "esc": 0x1B, "escape": 0x1B, "space": 0x20,
    "pageup": 0x21, "pagedown": 0x22, "end": 0x23, "home": 0x24,
    "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
    "delete": 0x2E, "del": 0x2E, "win": 0x5B, "meta": 0x5B, "cmd": 0x5B,
}
_WIN32_PUNCT: dict[str, int] = {
    ";": 0xBA, "=": 0xBB, ",": 0xBC, "-": 0xBD, ".": 0xBE, "/": 0xBF,
    "`": 0xC0, "[": 0xDB, "\\": 0xDC, "]": 0xDD, "'": 0xDE,
}
_WIN32_EXTENDED = {0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E}


def _win32_vk(key: str) -> int:
    name = str(key).strip().lower()
    if name in _WIN32_VK:
        return _WIN32_VK[name]
    if len(name) == 1:
        if name.isalnum():
            return ord(name.upper())
        if name in _WIN32_PUNCT:
            return _WIN32_PUNCT[name]
    if name.startswith("f") and name[1:].isdigit():
        number = int(name[1:])
        if 1 <= number <= 24:
            return 0x70 + number - 1
    raise ValueError(f"Неизвестная клавиша для Win32-бэкенда: {key!r}")


def _load_user32():
    if not _is_windows():
        raise RuntimeError("Win32-бэкенд доступен только на Windows")
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        raise RuntimeError("ctypes.windll недоступен")
    user32 = windll.user32
    # По возможности работаем в физических пикселях, а не в масштабе DPI.
    try:
        user32.SetProcessDPIAware()
    except Exception:
        pass
    user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    user32.GetSystemMetrics.restype = ctypes.c_int
    user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
    user32.SetCursorPos.restype = wintypes.BOOL
    user32.mouse_event.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                                   wintypes.DWORD, ctypes.c_void_p]
    user32.keybd_event.argtypes = [wintypes.WORD, wintypes.BYTE, wintypes.DWORD, ctypes.c_void_p]
    return user32


class Win32Backend(ActionBackend):
    """Запасной Windows-бэкенд без внешних пакетов (через ctypes/user32).

    Используется в `auto` после pyautogui: если пакет не установлен, курсор
    и клавиши всё равно работают. Это устаревшие `mouse_event`/`keybd_event`,
    поэтому основной путь — pyautogui; встроенная версия нужна как страховка.
    """

    name = "win32"
    _LEFT_DOWN, _LEFT_UP = 0x0002, 0x0004
    _RIGHT_DOWN, _RIGHT_UP = 0x0008, 0x0010
    _WHEEL = 0x0800
    _KEY_UP = 0x0002
    _KEY_EXTENDED = 0x0001

    def __init__(self, user32=None) -> None:
        self._user32 = user32 if user32 is not None else _load_user32()
        width, height = self.screen_size()
        if width <= 0 or height <= 0:
            raise RuntimeError(f"Win32 вернул некорректный размер экрана: {width}x{height}")

    def screen_size(self) -> tuple[int, int]:
        return (int(self._user32.GetSystemMetrics(0)), int(self._user32.GetSystemMetrics(1)))

    def move_to(self, x: int, y: int) -> None:
        if not self._user32.SetCursorPos(int(x), int(y)):
            raise OSError("SetCursorPos не смог переместить курсор")

    def _mouse(self, flags: int, data: int = 0) -> None:
        self._user32.mouse_event(flags, 0, 0, int(data), None)

    def click(self, button: str = "left", clicks: int = 1) -> None:
        down, up = ((self._RIGHT_DOWN, self._RIGHT_UP) if button == "right"
                    else (self._LEFT_DOWN, self._LEFT_UP))
        for index in range(max(1, int(clicks))):
            self._mouse(down)
            self._mouse(up)
            if index + 1 < int(clicks):
                time.sleep(0.08)

    def _key(self, vk: int, down: bool) -> None:
        flags = 0 if down else self._KEY_UP
        if vk in _WIN32_EXTENDED:
            flags |= self._KEY_EXTENDED
        self._user32.keybd_event(vk, 0, flags, None)

    def key(self, key: str) -> None:
        vk = _win32_vk(key)
        self._key(vk, True)
        self._key(vk, False)

    def hotkey(self, keys: Sequence[str]) -> None:
        vks = [_win32_vk(key) for key in keys]
        pressed: list[int] = []
        try:
            for vk in vks:
                self._key(vk, True)
                pressed.append(vk)
        finally:
            for vk in reversed(pressed):
                self._key(vk, False)

    def scroll(self, clicks: int) -> None:
        self._mouse(self._WHEEL, 120 * int(clicks))

    def command(self, cmd: str) -> None:
        subprocess.Popen(cmd, shell=True, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)


def _make_backend(name: str) -> ActionBackend:
    if name == "pyautogui":
        return PyAutoGUIBackend()
    if name == "win32":
        return Win32Backend()
    if name == "xdotool":
        return XdotoolBackend()
    raise ValueError(f"Неизвестный бэкенд: {name}")


def _auto_candidates() -> list[str]:
    """Кандидаты настоящего бэкенда для текущей ОС в порядке пробы.

    Windows и macOS не нуждаются в DISPLAY: там pyautogui работает напрямую.
    Под Linux дисплей нужен (X11 — pyautogui/xdotool; чистый Wayland без
    XWayland обычно не даёт двигать курсор этими средствами).
    """
    if _is_windows():
        return ["pyautogui", "win32"]
    if _is_macos():
        return ["pyautogui"]
    if _is_linux():
        if _has_display():
            return ["pyautogui", "xdotool"]
        return []
    return ["pyautogui"]


def resolve_backend(cfg, dry_run: bool = False) -> ActionBackend:
    """Выбрать бэкенд действий ОС.

    Явно выбранный бэкенд обязан запуститься: при ошибке исключение уходит
    вызывающему коду с понятной причиной. В режиме `auto` пробуются
    платформенные кандидаты; если ни один не работает, происходит откат на
    безопасный `dry_run`, но с громкой ошибкой в логе — иначе программа
    выглядела бы запущенной, хотя курсором и клавишами не управляет.
    """
    screen_w, screen_h = cfg.get("control.cursor.dry_screen", (1920, 1080))
    screen = (int(screen_w), int(screen_h))
    name = str(cfg.get("control.backend", "auto") or "auto").lower()
    if dry_run or name == "dry_run":
        return DryRunBackend(screen)

    if name == "auto":
        errors: list[str] = []
        candidates = _auto_candidates()
        if not candidates:
            errors.append("нет X11/WAYLAND-дисплея (Linux)")
        for candidate in candidates:
            try:
                backend = _make_backend(candidate)
                logger.info("Выбран бэкенд действий ОС: %s", backend.name)
                return backend
            except Exception as exc:
                errors.append(f"{candidate}: {exc}")
                logger.warning("Бэкенд %s недоступен: %s", candidate, exc)
        logger.error(
            "Не удалось запустить реальный бэкенд управления (%s). "
            "Включён сухой запуск dry_run: жесты будут распознаваться, но "
            "курсор и клавиши ОС НЕ изменятся. %s",
            "; ".join(errors) or "нет кандидатов", _install_hint(),
        )
        return DryRunBackend(screen)

    if name in ("pyautogui", "win32", "xdotool"):
        try:
            return _make_backend(name)
        except Exception as exc:
            raise RuntimeError(f"Бэкенд {name} не запустился: {exc}") from exc
    raise ValueError(f"Неизвестный control.backend: {name}")
