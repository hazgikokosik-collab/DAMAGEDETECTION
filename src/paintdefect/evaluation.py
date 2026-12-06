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

from .data import yolo_io
from .inference.detector import Detector
from .inference.tiling import RawDetection
from .metrics import Metrics, best_threshold, compute_metrics, default_thresholds

log = logging.getLogger(__name__)


@dataclass
class EvalItem:
    image: Path
    gt: np.ndarray  # (N, 4) piksele
    raw: Optional[List[RawDetection]] = None


def load_split(dataset_dir: Path, split: str = "test") -> List[EvalItem]:
    """Wczytuje obrazy i ramki GT (wszystkie klasy traktowane jako wada - zbiór po remapie)."""
    import cv2

    split_dir = Path(dataset_dir) / split / "images"
    if not split_dir.is_dir() and split == "valid":
        split_dir = Path(dataset_dir) / "val" / "images"
    images = yolo_io.list_images(split_dir)
    if not images:
        raise FileNotFoundError(f"Brak zdjęć w {split_dir}")
    items = []
    for p in images:
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            log.warning("Pomijam nieczytelny plik %s", p)
            continue
        h, w = img.shape[:2]
        boxes = yolo_io.read_labels(yolo_io.label_path_for(p))
        gt = np.array([[b.xyxy_norm()[0] * w, b.xyxy_norm()[1] * h, b.xyxy_norm()[2] * w, b.xyxy_norm()[3] * h]
                       for b in boxes], dtype=np.float64).reshape(-1, 4)
        items.append(EvalItem(p, gt))
    return items


def collect_raw(detector: Detector, items: Sequence[EvalItem], mode: str, conf_floor: float = 0.01) -> None:
    import cv2

    for i, it in enumerate(items, 1):
        img = cv2.imread(str(it.image))
        it.raw = detector.raw_tiled(img, conf_floor) if mode == "tiled" else detector.raw_fast(img, conf_floor)
        if i % 20 == 0:
            log.info("  %d / %d obrazów", i, len(items))


def predictions_at(detector: Detector, items: Sequence[EvalItem], mode: str, thr: float) -> List[np.ndarray]:
    out = []
    for it in items:
        dets = detector.finalize(it.raw or [], mode, thr)
        out.append(np.array([[d.x1, d.y1, d.x2, d.y2] for d in dets], dtype=np.float64).reshape(-1, 4))
    return out


def evaluate(detector: Detector, items: Sequence[EvalItem], mode: str, thresholds: Optional[Sequence[float]] = None,
             iou_thr: float = 0.3, target_recall: float = 0.95, conf_floor: float = 0.01) -> dict:
    if any(it.raw is None for it in items):
        collect_raw(detector, items, mode, conf_floor)
    gts = [it.gt for it in items]
    thresholds = [t for t in (thresholds or default_thresholds()) if t >= conf_floor]
    sweep: List[Metrics] = [compute_metrics(gts, predictions_at(detector, items, mode, t), t, iou_thr)
                            for t in thresholds]
    cfg_thr = detector.conf_threshold
    at_cfg = compute_metrics(gts, predictions_at(detector, items, mode, cfg_thr), cfg_thr, iou_thr)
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
    for it, pr in zip(items, predictions_at(detector, items, mode, thr)):
        m = match_image(it.gt, pr, iou_thr)
        if m.gt_hit < m.n_gt or m.fp > 0:
            rows.append({"obraz": it.image.name, "wady": m.n_gt, "trafione": m.gt_hit, "fp": m.fp})
    return rows


def save_report(report: dict, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
