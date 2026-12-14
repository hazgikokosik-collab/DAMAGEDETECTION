"""Detektor wad: opakowanie modelu YOLO (Ultralytics: .pt / .engine / .onnx) z dwoma trybami.

* ``fast`` (podgląd na żywo): klatka pomniejszona tak, by dłuższy bok = imgsz, jedno przejście modelu.
* ``tiled`` ("Zatrzymaj i oceń" i wgrane zdjęcia): pełna rozdzielczość pocięta na kafelki + jedno
  przejście pomniejszonego całego obrazu, potem scalanie (``tiling.merge_detections``).
  Wynik trybu ``tiled`` jest wiążący i zapisywany.

Model jest za interfejsem ``Backend`` (metoda ``predict`` zwracająca tablicę Nx6), dzięki czemu testy
podstawiają atrapę i nie potrzebują GPU ani wag.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence

import numpy as np

from .. import DEFECT_CLASS_NAME
from ..data.remap import normalize_name
from . import tiling
from .tiling import RawDetection, TooManyTiles

if TYPE_CHECKING:  # config importuje TilingParams z tego modułu
    from ..config import AppConfig

log = logging.getLogger(__name__)


MODES = ("fast", "tiled")


@dataclass
class Detection:
    """Wykrycie po scaleniu, we współrzędnych pikselowych obrazu wejściowego."""

    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    label: str = DEFECT_CLASS_NAME

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("x1", "y1", "x2", "y2"):
            d[k] = round(float(d[k]), 1)
        d["conf"] = round(float(d["conf"]), 4)
        return d


class Backend:
    """Interfejs modelu. ``predict`` zwraca tablicę (N, 6): x1, y1, x2, y2, conf, cls - w pikselach ``img``."""

    names: Dict[int, str] = {0: DEFECT_CLASS_NAME}

    def predict(self, img: np.ndarray, imgsz: int, conf: float, iou: float) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def warmup(self, imgsz: int) -> None:
        pass


class UltralyticsBackend(Backend):
    """Model Ultralytics YOLO. Działa z .pt (PyTorch), .engine (TensorRT), .onnx."""

    def __init__(self, model_path: str, device=None, half: bool = True):
        from ultralytics import YOLO  # import tu - testy i aplikacja bez modelu nie potrzebują ultralytics

        self.model = YOLO(str(model_path), task="detect")
        self.device = device
        self.half = half
        names = getattr(self.model, "names", None) or {0: DEFECT_CLASS_NAME}
        self.names = dict(names) if isinstance(names, dict) else dict(enumerate(names))

    def predict(self, img: np.ndarray, imgsz: int, conf: float, iou: float) -> np.ndarray:
        kwargs = dict(imgsz=imgsz, conf=conf, iou=iou, verbose=False, agnostic_nms=True, max_det=300)
        if self.device is not None:
            kwargs["device"] = self.device
        if self.half:
            kwargs["half"] = True
        r = self.model.predict(img, **kwargs)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return np.zeros((0, 6), dtype=np.float32)
        xyxy = r.boxes.xyxy.cpu().numpy()
        cf = r.boxes.conf.cpu().numpy().reshape(-1, 1)
        cl = r.boxes.cls.cpu().numpy().reshape(-1, 1)
        return np.concatenate([xyxy, cf, cl], axis=1).astype(np.float32)

    def warmup(self, imgsz: int) -> None:
        self.predict(np.zeros((imgsz, imgsz, 3), dtype=np.uint8), imgsz, 0.5, 0.5)


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


@dataclass
class TilingParams:
    tile_size: int = 1280
    overlap: float = 0.2
    full_pass: bool = True
    nms_iou: float = 0.5
    fuse_ios: float = 0.6
    edge_margin: float = 8.0
    seam_tol: float = 2.0
    max_tiles: int = 64


def resize_long_side(img: np.ndarray, long_side: int):
    """Pomniejsza obraz tak, by dłuższy bok = long_side (nie powiększa). Zwraca (obraz, skala oryg/nowy)."""
    import cv2

    h, w = img.shape[:2]
    s = long_side / float(max(h, w))
    if s >= 1.0:
        return img, 1.0
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA), w / float(nw)


class Detector:
    """Detektor z dwoma trybami pracy i filtrem klas uznawanych za wadę."""

    def __init__(
        self,
        backend: Backend,
        imgsz: int = 1280,
        conf_threshold: float = 0.1,
        iou: float = 0.5,
        defect_classes: Optional[Sequence[str]] = None,
        tiling_params: Optional[TilingParams] = None,
        model_path: Optional[str] = None,
        model_version: str = "",
    ):
        self.backend = backend
        self.imgsz = int(imgsz)
        self.conf_threshold = float(conf_threshold)
        self.iou = float(iou)
        self.tiling = tiling_params or TilingParams()
        self.model_path = str(model_path) if model_path else ""
        self.model_version = model_version
        self.model_sha256 = ""
        if model_path and Path(model_path).is_file():
            self.model_sha256 = file_sha256(Path(model_path))
        names = backend.names or {0: DEFECT_CLASS_NAME}
        if defect_classes:
            wanted = {normalize_name(n) for n in defect_classes}
            self.defect_ids = {i for i, n in names.items() if normalize_name(str(n)) in wanted}
            if not self.defect_ids:
                raise ValueError(f"Żadna z klas {list(defect_classes)} nie występuje w modelu: {names}")
        else:
            self.defect_ids = set(names)
        self.names = names
        # Jedna detekcja naraz: Podgląd (blocking=False) pomija klatkę, gdy GPU zajmuje Ocena.
        self._gpu_lock = threading.Lock()

    def model_info(self) -> dict:
        return {
            "plik": Path(self.model_path).name if self.model_path else "",
            "sciezka": self.model_path,
            "sha256": self.model_sha256,
            "wersja": self.model_version,
            "imgsz": self.imgsz,
            "klasy_wady": sorted(str(self.names[i]) for i in self.defect_ids),
        }

    # ------------------------------------------------------------------ wykrywanie
    def detect(self, img: np.ndarray, mode: str = "tiled", blocking: bool = True) -> Optional[List[Detection]]:
        """Wykrycia z progiem z konfiguracji (``conf_threshold``). ``mode``: ``"fast"`` (Podgląd) albo
        ``"tiled"`` (Ocena). Przy ``blocking=False`` zwraca None, jeśli GPU jest zajęte inną detekcją."""
        cands = self.candidates(img, mode, floor=self.conf_threshold, blocking=blocking)
        return None if cands is None else cands.at(self.conf_threshold)

    def candidates(self, img: np.ndarray, mode: str = "tiled", floor: float = 0.01,
                   blocking: bool = True) -> Optional[Candidates]:
        """Jeden przebieg modelu z niskim progiem ``floor``; wynik dla dowolnego progu >= floor daje
        ``.at(prog)`` bez ponownego uruchamiania modelu - identycznie jak ``detect`` z tym progiem.
        Przy ``blocking=False`` zwraca None, jeśli GPU jest zajęte."""
        if mode not in MODES:
            raise ValueError(f"Nieznany tryb detekcji: {mode!r} (dozwolone: {MODES})")
        if not self._gpu_lock.acquire(blocking=blocking):
            return None
        try:
            raw = self._raw_tiled(img, floor) if mode == "tiled" else self._raw_fast(img, floor)
        finally:
            self._gpu_lock.release()
        return Candidates(raw, mode, float(floor), self.tiling)

    # ------------------------------------------------------------------ wnętrze: surowe wykrycia
    def _run(self, img: np.ndarray, conf: float) -> np.ndarray:
        out = self.backend.predict(img, self.imgsz, conf, self.iou)
        out = np.asarray(out, dtype=np.float32).reshape(-1, 6)
        if len(out):
            out = out[np.isin(out[:, 5].astype(int), list(self.defect_ids))]
        return out

    def _raw_fast(self, img: np.ndarray, conf: float) -> List[RawDetection]:
        small, scale = resize_long_side(img, self.imgsz)
        out = self._run(small, conf)
        return [RawDetection(*(float(v) * scale for v in r[:4]), conf=float(r[4]), cls=int(r[5]), source="full")
                for r in out]

    def check_size(self, width: int, height: int) -> None:
        """Czy obraz zmieści się w limicie kafelków trybu ``tiled``; inaczej ``TooManyTiles``.
        Wystarczą wymiary (np. z nagłówka pliku) - obraz nie musi być zdekodowany."""
        p = self.tiling
        n = 0 if max(width, height) <= p.tile_size else tiling.tile_count(width, height, p.tile_size, p.overlap)
        if n > p.max_tiles:
            raise TooManyTiles(f"Obraz {width}x{height} px dałby {n} kafelków (limit {p.max_tiles}). "
                               "Zmniejsz zdjęcie albo zwiększ tiling.tile_size / max_tiles w configu.")

    def _raw_tiled(self, img: np.ndarray, conf: float) -> List[RawDetection]:
        h, w = img.shape[:2]
        self.check_size(w, h)  # przed jakimkolwiek przebiegiem modelu
        p = self.tiling
        dets: List[RawDetection] = []
        if p.full_pass or max(h, w) <= p.tile_size:
            dets += self._raw_fast(img, conf)
        if max(h, w) > p.tile_size:
            for tile in tiling.tile_grid(w, h, p.tile_size, p.overlap):
                x0, y0, x1, y1 = tile
                crop = np.ascontiguousarray(img[y0:y1, x0:x1])
                for r in self._run(crop, conf):
                    box = (float(r[0]) + x0, float(r[1]) + y0, float(r[2]) + x0, float(r[3]) + y0)
                    cut = tiling.cut_sides(box, tile, w, h, p.edge_margin)
                    dets.append(RawDetection(*box, conf=float(r[4]), cls=int(r[5]), source="tile", cut=cut))
        return dets


def load_detector(cfg: AppConfig, warmup: bool = False) -> Detector:
    """Detektor z konfiguracji aplikacji - jedyne miejsce, gdzie ``model.*`` i ``tiling.*`` zamieniają się
    w ``Detector`` (aplikacja, ewaluacja).

    Ścieżka modelu względna jest liczona od ``cfg.base_dir``; brak pliku -> ``FileNotFoundError`` (zamiast
    próby pobrania wag przez Ultralytics). ``warmup=True`` - jeden przebieg na pustym obrazie (pierwsza
    Ocena nie płaci za inicjalizację silnika).
    """
    mc = cfg.model
    path = cfg.resolve(mc.path)
    if not path.exists():
        raise FileNotFoundError(f"brak pliku {path}")
    det = Detector(
        UltralyticsBackend(str(path), device=mc.device, half=mc.half),
        imgsz=mc.imgsz,
        conf_threshold=mc.conf_threshold,
        iou=mc.iou,
        defect_classes=mc.defect_classes,
        tiling_params=cfg.tiling,
        model_path=str(path),
        model_version=mc.version,
    )
    if warmup:
        det.backend.warmup(mc.imgsz)
    return det


class Candidates:
    """Wykrycia z jednego przebiegu modelu, przed progiem i scalaniem.

    ``at(prog)`` filtruje progiem i (w trybie ``tiled``) scala kafelki - scalanie zależy od progu, dlatego
    nie da się po prostu odfiltrować gotowego wyniku. Szczegóły kafelkowania (ramki ucięte na Szwach)
    zostają w środku.
    """

    def __init__(self, raw: List[RawDetection], mode: str, floor: float, tiling_params: TilingParams):
        self._raw = raw
        self.mode = mode
        self.floor = floor
        self._tiling = tiling_params

    def __len__(self) -> int:
        return len(self._raw)

    def at(self, threshold: float) -> List[Detection]:
        if threshold < self.floor - 1e-12:
            raise ValueError(f"Próg {threshold} jest niższy niż próg przebiegu modelu {self.floor}")
        dets = tiling.filter_conf(self._raw, threshold)
        if self.mode == "tiled":
            p = self._tiling
            dets = tiling.merge_detections(dets, p.nms_iou, p.fuse_ios, p.seam_tol)
        else:
            dets = sorted(dets, key=lambda d: -d.conf)
        return [Detection(d.x1, d.y1, d.x2, d.y2, d.conf, DEFECT_CLASS_NAME) for d in dets]
