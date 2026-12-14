"""Podgląd na żywo: jedna klatka kamery -> JPEG z ramkami + stan wskaźnika "wada / brak wady".

``LivePreview.render(klatka)`` to cały krok Podglądu bez wątków i bez serwera: detekcja szybka
(``mode="fast"``, bez czekania na GPU), pomniejszenie do strumienia, ramki albo baner, kodowanie JPEG,
wygładzony licznik FPS. Pętla w aplikacji tylko pobiera klatki z kamery i publikuje wynik.
Klatki Podglądu NIE są zapisywane - wiążąca jest wyłącznie Ocena (``paintdefect.inspection``).
"""

from __future__ import annotations

import logging
import time
from typing import Callable, List, Optional, Tuple

import numpy as np

from .config import LiveConfig
from .drawing import draw_detections, encode_jpeg
from .inference.detector import Detection, Detector, resize_long_side
from .inspection import decide

log = logging.getLogger(__name__)

BANNERS = {"ocena_w_toku": "OCENA W TOKU...", "brak_modelu": "BRAK MODELU - tylko podglad"}


def idle_status(state: str) -> dict:
    """Stan wskaźnika, gdy nie ma jeszcze klatki (start, brak kamery, błąd kamery)."""
    return {"stan": state, "wada": False, "liczba": 0, "fps": 0.0, "czas": time.time()}


class LivePreview:
    """Krok Podglądu. ``busy`` mówi, czy trwa Ocena (wtedy klatka idzie bez detekcji, z banerem).

    Stany (pole ``"stan"``): ``podglad``, ``podglad_bez_detekcji`` (detekcja wyłączona w configu), ``brak_modelu``,
    ``ocena_w_toku`` (GPU zajęte Oceną), ``blad_detekcji: ...`` (wyjątek detektora - Podgląd działa dalej).
    """

    def __init__(self, detector: Optional[Detector], cfg: LiveConfig,
                 busy: Callable[[], bool] = lambda: False, clock: Callable[[], float] = time.monotonic):
        self.detector = detector
        self.cfg = cfg
        self._busy = busy
        self._clock = clock
        self._fps = 0.0
        self._last_t: Optional[float] = None

    def render(self, frame: np.ndarray) -> Tuple[bytes, dict]:
        """Zwraca (JPEG do strumienia, stan wskaźnika)."""
        dets, state = self._detect(frame)
        small, scale = resize_long_side(frame, int(self.cfg.stream_max_width))
        if dets is not None:
            scaled = [Detection(d.x1 / scale, d.y1 / scale, d.x2 / scale, d.y2 / scale, d.conf) for d in dets]
            img = draw_detections(small, scaled, copy=small is frame)
        elif state in BANNERS:
            img = draw_detections(small, [], banner=BANNERS[state], copy=small is frame)
        else:
            img = small
        jpeg = encode_jpeg(img, self.cfg.jpeg_quality)
        return jpeg, {
            "stan": state,
            "wada": dets is not None and decide(dets),
            "liczba": len(dets) if dets is not None else 0,
            "fps": round(self._tick(), 1),
            "czas": time.time(),
        }

    def _detect(self, frame: np.ndarray) -> Tuple[Optional[List[Detection]], str]:
        if self.detector is None:
            return None, "brak_modelu"
        if not self.cfg.enabled:
            return None, "podglad_bez_detekcji"
        if self._busy():
            return None, "ocena_w_toku"
        try:
            dets = self.detector.detect(frame, mode="fast", blocking=False)
        except Exception as e:  # noqa: BLE001 - Podgląd nie może zatrzymać aplikacji
            log.exception("Błąd detekcji w podglądzie")
            return None, f"blad_detekcji: {e}"
        return (None, "ocena_w_toku") if dets is None else (dets, "podglad")

    def _tick(self) -> float:
        now = self._clock()
        if self._last_t is not None:
            dt = now - self._last_t
            if dt > 0:
                self._fps = 0.8 * self._fps + 0.2 * (1.0 / dt) if self._fps else 1.0 / dt
        self._last_t = now
        return self._fps
