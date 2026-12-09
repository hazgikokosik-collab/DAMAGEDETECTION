"""Ocena - wiążące sprawdzenie jednego zdjęcia części (patrz ``CONTEXT.md``).

Jedno wejście: ``Inspector.inspect(obraz, id_czesci, zrodlo)``. Moduł odpowiada za całą Ocenę:

1. reguły ID części (wymagane / maks. długość),
2. jedna Ocena naraz + flaga ``busy`` (Podgląd na żywo pomija wtedy detekcję),
3. rozmiar obrazu (limit kafelków) - sprawdzany przed detekcją, dla wgranego pliku już z nagłówka,
4. detekcja w trybie kafelkowym z progiem z konfiguracji i **Decyzja** (``decide``) - jedyne miejsce,
   gdzie wynik detekcji zamienia się w wada / brak wady; obraz z ramkami, JSON i CSV tylko ją przenoszą,
5. zapis: oryginał (wgrany plik bajt w bajt), obraz z ramkami, JSON, wiersz w logu CSV (``ResultStore``).

Aplikacja webowa jest tylko adapterem: tłumaczy ``InvalidInspection`` -> HTTP 400,
``InspectionUnavailable`` -> HTTP 503.
"""

from __future__ import annotations

import threading
import time
from typing import Optional, Sequence

import numpy as np

from .drawing import draw_detections
from .inference.detector import Detector
from .inference.tiling import TooManyTiles
from .storage import InspectionRecord, ResultStore

MAX_PART_ID_LEN = 100

# źródło obrazu -> tryb zapisywany w wyniku
SOURCES = {"kamera": "zatrzymaj_i_ocen", "wgrane": "wgrane_zdjecie"}


def decide(detections: Sequence) -> bool:
    """Decyzja: ``True`` (wada), gdy jest >= 1 wykrycie powyżej Progu. Wykrycia muszą być już odfiltrowane
    progiem (``Detector.detect`` / ``Candidates.at``). Podgląd używa tej samej reguły (orientacyjnie)."""
    return len(detections) > 0


class InvalidInspection(ValueError):
    """Ocena odrzucona przez regułę (np. brak ID części). Komunikat dla operatora."""


class InspectionUnavailable(RuntimeError):
    """Ocena niemożliwa, bo brak modelu."""


class Inspector:
    def __init__(self, detector: Optional[Detector], store: ResultStore, require_part_id: bool = True,
                 detector_error: Optional[str] = None):
        self.detector = detector
        self.store = store
        self.require_part_id = require_part_id
        self.detector_error = detector_error or ("model wyłączony" if detector is None else None)
        self._lock = threading.Lock()
        self._busy = threading.Event()

    @property
    def busy(self) -> bool:
        """Czy trwa Ocena (Podgląd na żywo ma wtedy ustąpić GPU)."""
        return self._busy.is_set()

    @property
    def available(self) -> bool:
        return self.detector is not None

    def check_part_id(self, part_id: Optional[str]) -> str:
        """Normalizuje ID części i sprawdza reguły. Pozwala odrzucić żądanie przed pobraniem klatki."""
        pid = (part_id or "").strip()
        if self.require_part_id and not pid:
            raise InvalidInspection("Wpisz ID części przed oceną.")
        if len(pid) > MAX_PART_ID_LEN:
            raise InvalidInspection(f"ID części jest za długie (maks. {MAX_PART_ID_LEN} znaków).")
        return pid

    def check_image_size(self, width: int, height: int) -> None:
        """Odrzuca obraz za duży dla trybu kafelkowego. Wystarczą wymiary - adapter woła to z nagłówka
        wgranego pliku, zanim go zdekoduje."""
        if self.detector is None:
            return  # i tak skończy się InspectionUnavailable
        try:
            self.detector.check_size(width, height)
        except TooManyTiles as e:
            raise InvalidInspection(f"Zdjęcie jest za duże do oceny. {e}") from e

    def inspect(self, image: np.ndarray, part_id: Optional[str], source: str = "kamera",
                upload_name: str = "", original_file: Optional[bytes] = None) -> dict:
        """Wiążąca Ocena obrazu. Zwraca zapisany wynik (słownik jak w pliku JSON, z polem ``pliki``).

        ``source``: ``"kamera"`` (Zatrzymaj i oceń) albo ``"wgrane"`` (wgrane zdjęcie). Obraz nie jest
        modyfikowany. Wywołania są serializowane - druga Ocena czeka na zakończenie pierwszej.
        ``original_file``: bajty wgranego pliku - zapisywane jako oryginał bez ponownego kodowania (z EXIF).
        Za duży obraz (więcej kafelków niż ``tiling.max_tiles``) -> ``InvalidInspection``.
        """
        if source not in SOURCES:
            raise ValueError(f"Nieznane źródło oceny: {source!r} (dozwolone: {sorted(SOURCES)})")
        pid = self.check_part_id(part_id)
        if self.detector is None:
            raise InspectionUnavailable(f"Model nie jest załadowany: {self.detector_error}")
        if image is None or getattr(image, "ndim", 0) != 3:
            raise InvalidInspection("Nieprawidłowy obraz do oceny.")
        h, w = image.shape[:2]
        self.check_image_size(w, h)
        with self._lock:
            self._busy.set()
            try:
                t0 = time.perf_counter()
                dets = self.detector.detect(image, mode="tiled", blocking=True) or []
                ms = (time.perf_counter() - t0) * 1000.0
            finally:
                self._busy.clear()
            is_defect = decide(dets)
            annotated = draw_detections(image, dets, decision=is_defect)
            rec = InspectionRecord(
                detections=[d.to_dict() for d in dets],
                is_defect=is_defect,
                threshold=self.detector.conf_threshold,
                mode=SOURCES[source],
                source=source,
                part_id=pid,
                model=self.detector.model_info(),
                width=w,
                height=h,
                inference_ms=ms,
                upload_name=upload_name,
            )
            return self.store.save(image, annotated, rec, original_file)
