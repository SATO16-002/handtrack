"""Захват видео с низкой задержкой.

Основная причина ощущения «лагов» — не FPS, а латентность:

1. Драйвер копит очередь кадров. `cap.read()` отдаёт самый старый, поэтому
   рука на экране отстаёт на 2-4 кадра (100+ мс) даже при 60 FPS рендера.
   Лечится `CAP_PROP_BUFFERSIZE=1` и потоком, который постоянно вычитывает
   очередь, отдавая приложению только последний кадр.
2. Формат по умолчанию у многих USB-камер — YUYV, и на 1280x720 он
   ограничен 5-10 FPS. MJPG на том же железе даёт 30 FPS.
3. Автоэкспозиция в темноте снижает частоту кадров: 30 → 15 FPS.
   Её можно зафиксировать (`auto_exposure: false`).

ВАЖНО: Все ошибки работы с камерой логируются для упрощения отладки.
"""
from __future__ import annotations

import logging
import threading
import time

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class CameraStream:
    """Читает камеру в отдельном потоке и всегда отдаёт свежайший кадр."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.source = cfg.get("camera.source")
        self.is_file = bool(self.source)
        self.flip = bool(cfg.get("camera.flip", True))
        self.threaded = bool(cfg.get("camera.threaded", True)) and not self.is_file
        
        logger.info(f"Инициализация CameraStream: source={self.source}, "
                   f"is_file={self.is_file}, flip={self.flip}, threaded={self.threaded}")

        try:
            self.cap = self._open()
            self._lock = threading.Lock()
            self._frame: np.ndarray | None = None
            self._seq = 0
            self._last_seq = -1
            self._stop = threading.Event()
            self._thread: threading.Thread | None = None
            self.dropped = 0

            ok, frame = self.cap.read()
            if not ok or frame is None:
                error_msg = "Камера не отдала кадр. Проверьте camera.index в config.yaml."
                logger.error(error_msg)
                raise RuntimeError(error_msg)
            
            # Проверка корректности кадра
            if len(frame.shape) != 3 or frame.shape[2] != 3:
                error_msg = f"Некорректный формат кадра: shape={frame.shape}"
                logger.error(error_msg)
                raise RuntimeError(error_msg)
            
            self._frame = self._post(frame)
            self._seq = 1
            logger.info(f"Камера успешно инициализирована: {self.info()}")

            if self.threaded:
                self._thread = threading.Thread(target=self._worker, daemon=True)
                self._thread.start()
                logger.info("Поток захвата камеры запущен")
                
        except RuntimeError:
            raise  # Пропускаем уже залогированные RuntimeError
        except Exception as e:
            logger.error(f"Критическая ошибка инициализации CameraStream: {e}")
            if hasattr(self, 'cap') and self.cap is not None:
                try:
                    self.cap.release()
                except:
                    pass
            raise

    # ---------- настройка ----------
    def _open(self) -> cv2.VideoCapture:
        cfg = self.cfg
        if self.source:
            source_str = str(self.source)
            logger.info(f"Открытие видеофайла: {source_str}")
            cap = cv2.VideoCapture(source_str)
            if not cap.isOpened():
                error_msg = f"Не удалось открыть файл: {source_str}"
                logger.error(error_msg)
                raise RuntimeError(error_msg)
            logger.info(f"Видеофайл успешно открыт: {source_str}")
            return cap

        index = int(cfg.get("camera.index", 0))
        backend = str(cfg.get("camera.backend", "auto")).lower()
        api = {"auto": cv2.CAP_ANY, "v4l2": cv2.CAP_V4L2,
               "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF,
               "avfoundation": cv2.CAP_AVFOUNDATION}.get(backend, cv2.CAP_ANY)
        
        logger.info(f"Открытие камеры: index={index}, backend={backend}, api={api}")
        
        try:
            cap = cv2.VideoCapture(index, api)
        except Exception as e:
            logger.error(f"Ошибка создания VideoCapture: {e}")
            raise RuntimeError(f"Ошибка создания объекта камеры: {e}")
        
        if not cap.isOpened():
            error_msg = ("Не удалось открыть камеру. Укажите camera.index или camera.source "
                        "в config.yaml.")
            logger.error(error_msg)
            raise RuntimeError(error_msg)

        logger.info("Камера успешно открыта, настройка параметров...")
        
        # MJPG до установки размера: иначе YUYV режет FPS на больших разрешениях
        if cfg.get("camera.mjpg", True):
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                logger.debug("Установлен кодек MJPG")
            except Exception as e:
                logger.warning(f"Не удалось установить кодек MJPG: {e}")
        
        width = int(cfg.get("camera.width", 1280))
        height = int(cfg.get("camera.height", 720))
        
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            logger.debug(f"Установлено разрешение: {width}x{height}")
        except Exception as e:
            logger.warning(f"Не удалось установить разрешение {width}x{height}: {e}")
        
        fps = cfg.get("camera.fps")
        if fps:
            try:
                cap.set(cv2.CAP_PROP_FPS, float(fps))
                logger.debug(f"Установлена частота кадров: {fps} FPS")
            except Exception as e:
                logger.warning(f"Не удалось установить частоту кадров {fps}: {e}")
        
        # очередь глубиной 1 — ключ к низкой задержке
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            logger.debug("Установлен размер буфера камеры: 1")
        except cv2.error as e:
            logger.debug(f"OpenCV не поддерживает CAP_PROP_BUFFERSIZE: {e}")
        except Exception as e:
            logger.debug(f"Ошибка установки размера буфера камеры: {e}")
        
        if cfg.get("camera.auto_exposure") is False:
            try:
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)   # ручной режим (V4L2)
                logger.debug("Автоэкспозиция отключена")
                exp = cfg.get("camera.exposure")
                if exp is not None:
                    cap.set(cv2.CAP_PROP_EXPOSURE, float(exp))
                    logger.debug(f"Установлена экспозиция: {exp}")
            except Exception as e:
                logger.warning(f"Не удалось настроить экспозицию: {e}")
        
        logger.info("Параметры камеры успешно настроены")
        return cap

    def info(self) -> str:
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        fourcc = int(self.cap.get(cv2.CAP_PROP_FOURCC))
        cc = "".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4)) if fourcc else "?"
        return f"{w}x{h} @ {fps:.0f} fps [{cc.strip()}]"

    # ---------- поток ----------
    def _post(self, frame: np.ndarray) -> np.ndarray:
        return cv2.flip(frame, 1) if self.flip else frame

    def _worker(self) -> None:
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue
            frame = self._post(frame)
            with self._lock:
                if self._seq != self._last_seq:
                    self.dropped += 1      # приложение не успело забрать прошлый кадр
                self._frame = frame
                self._seq += 1

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Возвращает последний доступный кадр (без очереди устаревших)."""
        if not self.threaded:
            with self._lock:
                if self._last_seq < self._seq and self._frame is not None:
                    self._last_seq = self._seq
                    return True, self._frame
            ok, frame = self.cap.read()
            if not ok or frame is None:
                return False, None
            return True, self._post(frame)
        with self._lock:
            frame = self._frame
            self._last_seq = self._seq
        return (frame is not None), frame

    def wait_new(self, timeout: float = 0.5) -> tuple[bool, np.ndarray | None]:
        """Ждёт кадр, которого приложение ещё не видело (не крутит цикл впустую)."""
        if not self.threaded:
            return self.read()
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            with self._lock:
                if self._seq != self._last_seq and self._frame is not None:
                    self._last_seq = self._seq
                    return True, self._frame
            time.sleep(0.001)
        return self.read()

    def isOpened(self) -> bool:  # noqa: N802 (совместимость с VideoCapture)
        return self.cap.isOpened()

    def release(self) -> None:
        """Освобождение ресурсов камеры."""
        logger.info("Закрытие CameraStream")
        self._stop.set()
        
        if self._thread:
            try:
                self._thread.join(timeout=1.0)
                if self._thread.is_alive():
                    logger.warning("Поток захвата камеры не завершился за отведенное время")
                else:
                    logger.debug("Поток захвата камеры успешно завершен")
            except Exception as e:
                logger.warning(f"Ошибка при ожидании завершения потока камеры: {e}")
        
        if hasattr(self, 'cap') and self.cap is not None:
            try:
                self.cap.release()
                logger.info("Камера успешно закрыта")
            except Exception as e:
                logger.warning(f"Ошибка при закрытии камеры: {e}")
        else:
            logger.debug("Камера уже закрыта или не была инициализирована")
