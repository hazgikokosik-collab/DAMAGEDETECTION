"""Ewaluacja detektora na zbiorze YOLO w trybie ``fast`` (podgląd) albo ``tiled`` (Zatrzymaj i oceń).

Model jest uruchamiany RAZ z bardzo niskim progiem (``conf_floor``); surowe wykrycia są potem filtrowane
i scalane dla każdego progu z przeglądu - wynik dla danego progu jest identyczny z tym, co zwróciłaby
aplikacja z tym progiem w configu.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from .data.dataset import YoloDataset
from .inference.detector import Candidates, Detector
from .metrics import Metrics, best_threshold, compute_metrics, default_thresholds

log = logging.getLogger(__name__)


def read_image(path: Path):
    """Jedyny odczyt zdjęcia w ewaluacji. Obraz w orientacji z EXIF (tak, jak go widać i oznacza się w CVAT,
    tak samo jak przy treningu Ultralytics i wgrywaniu w aplikacji) - ramki GT i wykrycia są wtedy w tym
    samym układzie współrzędnych."""
    import cv2

    return cv2.imread(str(path), cv2.IMREAD_COLOR)


@dataclass
class EvalItem:
    image: Path
    gt: np.ndarray  # (N, 4) piksele
    candidates: Optional[Candidates] = None


def load_split(dataset_dir: Path, split: str = "test") -> List[EvalItem]:
    """Wczytuje obrazy i ramki GT (wszystkie klasy traktowane jako wada - zbiór po remapie)."""
    items = []
    for smp in YoloDataset(dataset_dir).samples(split):
        img = read_image(smp.image)
        if img is None:
            log.warning("Pomijam nieczytelny plik %s", smp.image)
            continue
        h, w = img.shape[:2]
        items.append(EvalItem(smp.image, smp.pixel_boxes(w, h)))
    if not items:
        raise FileNotFoundError(f"Brak zdjęć w podziale {split!r} zbioru {dataset_dir}")
    return items


def collect_candidates(detector: Detector, items: Sequence[EvalItem], mode: str, conf_floor: float = 0.01) -> None:
    for i, it in enumerate(items, 1):
        img = read_image(it.image)
        it.candidates = detector.candidates(img, mode, floor=conf_floor)
        if i % 20 == 0:
            log.info("  %d / %d obrazów", i, len(items))


def predictions_at(items: Sequence[EvalItem], thr: float) -> List[np.ndarray]:
    """Ramki (na obraz) przy progu ``thr`` - identyczne z wynikiem aplikacji przy tym progu."""
    out = []
    for it in items:
        dets = it.candidates.at(thr) if it.candidates is not None else []
        out.append(np.array([[d.x1, d.y1, d.x2, d.y2] for d in dets], dtype=np.float64).reshape(-1, 4))
    return out


def evaluate(detector: Detector, items: Sequence[EvalItem], mode: str, thresholds: Optional[Sequence[float]] = None,
             iou_thr: float = 0.3, target_recall: float = 0.95, conf_floor: float = 0.01) -> dict:
    conf_floor = min(conf_floor, detector.conf_threshold)
    if any(it.candidates is None or it.candidates.mode != mode or it.candidates.floor > conf_floor for it in items):
        collect_candidates(detector, items, mode, conf_floor)
    gts = [it.gt for it in items]
    thresholds = [t for t in (thresholds or default_thresholds()) if t >= conf_floor]
    sweep: List[Metrics] = [compute_metrics(gts, predictions_at(items, t), t, iou_thr)
                            for t in thresholds]
    cfg_thr = detector.conf_threshold
    at_cfg = compute_metrics(gts, predictions_at(items, cfg_thr), cfg_thr, iou_thr)
    best = best_threshold(sweep, target_recall)
    return {
        "tryb": mode,
        "iou_trafienia": iou_thr,
        "cel_recall": target_recall,
        "prog_z_configu": at_cfg.to_dict(),
        "najwyzszy_prog_spelniajacy_cel": best.to_dict() if best else None,
        "przeglad": [m.to_dict() for m in sweep],
    }


def per_image_report(detector: Detector, items: Sequence[EvalItem], mode: str, thr: float,
                     iou_thr: float = 0.3) -> List[dict]:
    """Lista obrazów z pominiętymi wadami / fałszywymi alarmami przy danym progu (do przeglądu błędów)."""
    from .metrics import match_image

    rows = []
    for it, pr in zip(items, predictions_at(items, thr)):
        m = match_image(it.gt, pr, iou_thr)
        if m.gt_hit < m.n_gt or m.fp > 0:
            rows.append({"obraz": it.image.name, "wady": m.n_gt, "trafione": m.gt_hit, "fp": m.fp})
    return rows


def save_report(report: dict, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
