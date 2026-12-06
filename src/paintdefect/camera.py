"""Źródła obrazu i wątek pobierający klatki (trzyma tylko najnowszą klatkę).

Źródła:
    csi   - kamera MIPI CSI-2 na Jetsonie (Arducam B0249 / IMX477) przez GStreamer ``nvarguscamerasrc``
    usb   - kamera V4L2/UVC (indeks /dev/videoN)
    video - plik wideo albo folder ze zdjęciami (praca na PC bez kamery, testy)
    none  - brak kamery (tylko wgrywanie zdjęć)

Jeśli kamera nie da się otworzyć, aplikacja i tak startuje - w trybie "tylko wgrywanie zdjęć"
z czytelnym komunikatem (``Camera.error``).
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .data.yolo_io import IMAGE_EXTS

log = logging.getLogger(__name__)


def gstreamer_csi_pipeline(sensor_id: int = 0, width: int = 4032, height: int = 3040, fps: int = 15,
                           flip_method: int = 0) -> str:
    """Potok GStreamer: nvarguscamerasrc -> nvvidconv -> BGR -> appsink (stare bufory odrzucane)."""
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM), width=(int){width}, height=(int){height}, "
        f"framerate=(fraction){fps}/1, format=(string)NV12 ! "
        f"nvvidconv flip-method={flip_method} ! video/x-raw, format=(string)BGRx ! "
        "videoconvert ! video/x-raw, format=(string)BGR ! "
        "appsink drop=true max-buffers=1 sync=false"
    )


class FrameSource:
    """Źródło klatek. ``read`` zwraca obraz BGR albo None."""

    name = "base"
    live = True  # czy to strumień na żywo (False dla 'none')

    def open(self) -> None:
        pass

    def read(self) -> Optional[np.ndarray]:  # pragma: no cover
        raise NotImplementedError

    def release(self) -> None:
        pass

    def describe(self) -> str:
        return self.name


class OpenCVSource(FrameSource):
    """CSI (GStreamer) albo USB (V4L2) przez cv2.VideoCapture."""

    def __init__(self, kind: str, csi=None, usb=None):
        self.kind = kind
        self.name = kind
        self.csi = csi
        self.usb = usb
        self.cap = None

    def open(self) -> None:
        import cv2

        if self.kind == "csi":
            pipe = gstreamer_csi_pipeline(self.csi.sensor_id, self.csi.width, self.csi.height, self.csi.fps,
                                          self.csi.flip_method)
            log.info("Otwieram kamerę CSI: %s", pipe)
            cap = cv2.VideoCapture(pipe, cv2.CAP_GSTREAMER)
        else:
            cap = cv2.VideoCapture(int(self.usb.index), cv2.CAP_V4L2) if hasattr(cv2, "CAP_V4L2") \
                else cv2.VideoCapture(int(self.usb.index))
            if self.usb.width and self.usb.height:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.usb.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.usb.height)
            if self.usb.fps:
                cap.set(cv2.CAP_PROP_FPS, self.usb.fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            cap.release()
            hint = (
                "Sprawdź: scripts/check_jetson.sh (sterownik IMX477 dla Twojej wersji JetPack, "
                "OpenCV z obsługą GStreamer)." if self.kind == "csi"
                else f"Sprawdź, czy istnieje /dev/video{self.usb.index} (v4l2-ctl --list-devices)."
            )
            raise RuntimeError(f"Nie udało się otworzyć kamery {self.kind.upper()}. {hint}")
        self.cap = cap

    def read(self) -> Optional[np.ndarray]:
        if self.cap is None:
            return None
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def describe(self) -> str:
        if self.kind == "csi":
            return f"CSI sensor-id={self.csi.sensor_id} {self.csi.width}x{self.csi.height}@{self.csi.fps}"
        return f"USB /dev/video{self.usb.index}"


class VideoSource(FrameSource):
    """Plik wideo albo folder ze zdjęciami; tempo ``fps``, opcjonalnie w pętli."""

    name = "video"

    def __init__(self, path: str, fps: float = 10.0, loop: bool = True):
        self.path = Path(path)
        self.fps = float(fps)
        self.loop = loop
        self.images: List[Path] = []
        self.idx = 0
        self.cap = None
        self._next_t = 0.0

    def open(self) -> None:
        import cv2

        if self.path.is_dir():
            self.images = sorted(p for p in self.path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
            if not self.images:
                raise RuntimeError(f"Folder {self.path} nie zawiera zdjęć.")
        elif self.path.is_file() and self.path.suffix.lower() in IMAGE_EXTS:
            self.images = [self.path]
        elif self.path.is_file():
            self.cap = cv2.VideoCapture(str(self.path))
            if not self.cap.isOpened():
                raise RuntimeError(f"Nie można otworzyć pliku wideo {self.path}.")
        else:
            raise RuntimeError(f"Źródło 'video': ścieżka {self.path} nie istnieje.")

    def _pace(self) -> None:
        if self.fps <= 0:
            return
        now = time.monotonic()
        if self._next_t > now:
            time.sleep(self._next_t - now)
        self._next_t = max(now, self._next_t) + 1.0 / self.fps

    def read(self) -> Optional[np.ndarray]:
        import cv2

        self._pace()
        if self.images:
            if self.idx >= len(self.images):
                if not self.loop:
                    return None
                self.idx = 0
            p = self.images[self.idx]
            self.idx += 1
            return cv2.imread(str(p))
        if self.cap is None:
            return None
        ok, frame = self.cap.read()
        if not ok and self.loop:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        return frame if ok else None

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def describe(self) -> str:
        return f"plik/folder: {self.path}"


class NoneSource(FrameSource):
    name = "none"
    live = False

    def read(self) -> Optional[np.ndarray]:
        return None

    def describe(self) -> str:
        return "brak kamery (tylko wgrywanie zdjęć)"


def make_source(camera_cfg, base_dir: Optional[Path] = None) -> FrameSource:
    src = camera_cfg.source
    if src == "csi":
        return OpenCVSource("csi", csi=camera_cfg.csi)
    if src == "usb":
        return OpenCVSource("usb", usb=camera_cfg.usb)
    if src == "video":
        p = Path(camera_cfg.video.path)
        if base_dir is not None and not p.is_absolute():
            p = base_dir / p
        return VideoSource(str(p), camera_cfg.video.fps, camera_cfg.video.loop)
    return NoneSource()


class Camera:
    """Wątek pobierający klatki; ``latest()`` zwraca zawsze najnowszą (stare są porzucane)."""

    def __init__(self, source: FrameSource, open_timeout_s: float = 5.0):
        self.source = source
        self.open_timeout_s = open_timeout_s
        self.error: Optional[str] = None
        self._frame: Optional[np.ndarray] = None
        self._frame_id = 0
        self._frame_t = 0.0
        self._lock = threading.Lock()
        self._new = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.fps = 0.0

    @property
    def available(self) -> bool:
        return self.error is None and self.source.live

    def start(self) -> bool:
        """Otwiera źródło i uruchamia wątek. Zwraca False (i ustawia ``error``) przy błędzie."""
        if not self.source.live:
            self.error = None
            return False
        try:
            self.source.open()
        except Exception as e:  # noqa: BLE001 - każdy błąd kamery = tryb tylko-wgrywanie
            self.error = str(e)
            log.error("Kamera niedostępna: %s", e)
            return False
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="camera-grabber", daemon=True)
        self._thread.start()
        # czekamy na pierwszą klatkę
        with self._new:
            if self._frame is None:
                self._new.wait(timeout=self.open_timeout_s)
        if self._frame is None:
            self.error = (f"Kamera ({self.source.describe()}) nie dostarczyła klatki w ciągu "
                          f"{self.open_timeout_s:.0f} s.")
            self.stop()
            return False
        return True

    def _loop(self) -> None:
        last = time.monotonic()
        fails = 0
        while not self._stop.is_set():
            frame = self.source.read()
            if frame is None:
                fails += 1
                if fails > 50:
                    with self._lock:
                        self.error = "Utracono obraz z kamery (brak klatek)."
                    break
                time.sleep(0.02)
                continue
            fails = 0
            now = time.monotonic()
            dt = now - last
            last = now
            with self._new:
                self._frame = frame
                self._frame_id += 1
                self._frame_t = time.time()
                if dt > 0:
                    self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt) if self.fps else 1.0 / dt
                self._new.notify_all()

    def latest(self) -> Tuple[Optional[np.ndarray], int, float]:
        """(klatka, numer, czas). Klatka NIE jest kopiowana - nie modyfikuj jej w miejscu."""
        with self._lock:
            return self._frame, self._frame_id, self._frame_t

    def wait_new(self, last_id: int, timeout: float = 1.0) -> Tuple[Optional[np.ndarray], int, float]:
        with self._new:
            if self._frame_id == last_id:
                self._new.wait(timeout=timeout)
            return self._frame, self._frame_id, self._frame_t

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
        self._thread = None
        self.source.release()

    def status(self) -> dict:
        return {
            "zrodlo": self.source.name,
            "opis": self.source.describe(),
            "dostepna": self.available and self._frame is not None,
            "blad": self.error,
            "fps": round(self.fps, 1),
        }
