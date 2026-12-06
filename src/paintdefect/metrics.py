"""Metryki ewaluacji zgodne z decyzją Q24.

* Wada (ramka GT) jest **trafiona**, jeśli jakakolwiek przewidziana ramka ma z nią IoU >= 0.3.
* Główna metryka: **recall wad** = trafione GT / wszystkie GT (cel >= 95 %).
* Fałszywe alarmy: przewidziane ramki bez IoU >= 0.3 z żadną GT, liczone na obraz.
* Na poziomie obrazu: recall obrazów z wadą (>= 1 wykrycie na obrazie z wadą) i odsetek fałszywych alarmów
  na obrazach bez wady (>= 1 wykrycie na obrazie bez wady).
* Przegląd progów: najwyższy próg pewności, przy którym recall wad >= cel.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .boxes import as_boxes, iou_matrix


@dataclass
class ImageMatch:
    n_gt: int
    gt_hit: int
    n_pred: int
    fp: int


def match_image(gt_boxes, pred_boxes, iou_thr: float = 0.3) -> ImageMatch:
    """Dopasowanie na jednym obrazie (bez wymuszania 1:1 - jedna długa ramka może trafić kilka GT)."""
    gt = as_boxes(gt_boxes)
    pr = as_boxes(pred_boxes)
    if len(gt) == 0:
        return ImageMatch(0, 0, len(pr), len(pr))
    if len(pr) == 0:
        return ImageMatch(len(gt), 0, 0, 0)
    m = iou_matrix(gt, pr) >= iou_thr
    return ImageMatch(len(gt), int(m.any(axis=1).sum()), len(pr), int((~m.any(axis=0)).sum()))


def wilson_lower(k: int, n: int, z: float = 1.96) -> float:
    """Dolna granica 95 % przedziału Wilsona - przy małej liczbie wad recall jest niepewny."""
    if n == 0:
        return float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - margin) / den)


@dataclass
class Metrics:
    threshold: float
    n_images: int
    n_gt: int
    gt_hit: int
    recall: float
    recall_wilson_low: float
    fp_boxes: int
    fp_per_image: float
    defect_images: int
    defect_images_detected: int
    image_recall: float
    clean_images: int
    clean_images_alarm: int
    image_false_alarm_rate: float

    def to_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) and not math.isnan(v) else v) for k, v in asdict(self).items()}


def _safe_div(a: float, b: float) -> float:
    return a / b if b else float("nan")


def compute_metrics(gts: Sequence, preds: Sequence, threshold: float = 0.0, iou_thr: float = 0.3) -> Metrics:
    """``gts``: lista (na obraz) ramek GT (N,4). ``preds``: lista (na obraz) ramek (M,4)
    już przefiltrowanych progiem ``threshold`` (próg tylko do raportu)."""
    if len(gts) != len(preds):
        raise ValueError("Liczba obrazów GT i predykcji musi być równa")
    n_gt = hit = fp = 0
    d_img = d_det = c_img = c_alarm = 0
    for g, p in zip(gts, preds):
        m = match_image(g, p, iou_thr)
        n_gt += m.n_gt
        hit += m.gt_hit
        fp += m.fp
        if m.n_gt > 0:
            d_img += 1
            d_det += int(m.n_pred > 0)
        else:
            c_img += 1
            c_alarm += int(m.n_pred > 0)
    n = len(gts)
    return Metrics(
        threshold=float(threshold), n_images=n, n_gt=n_gt, gt_hit=hit, recall=_safe_div(hit, n_gt),
        recall_wilson_low=wilson_lower(hit, n_gt), fp_boxes=fp, fp_per_image=_safe_div(fp, n),
        defect_images=d_img, defect_images_detected=d_det, image_recall=_safe_div(d_det, d_img),
        clean_images=c_img, clean_images_alarm=c_alarm, image_false_alarm_rate=_safe_div(c_alarm, c_img),
    )


def default_thresholds(step: float = 0.01, lo: float = 0.01, hi: float = 0.95) -> List[float]:
    n = int(round((hi - lo) / step)) + 1
    return [round(lo + i * step, 4) for i in range(n)]


def threshold_sweep(
    gts: Sequence,
    predict_at: Callable[[float], Sequence],
    thresholds: Optional[Sequence[float]] = None,
    iou_thr: float = 0.3,
) -> List[Metrics]:
    """Liczy metryki dla każdego progu. ``predict_at(thr)`` zwraca listę ramek (na obraz) dla tego progu
    (w trybie kafelkowym scalanie zależy od progu, więc predykcje są wyliczane osobno dla każdego progu)."""
    out = []
    for t in thresholds or default_thresholds():
        out.append(compute_metrics(gts, predict_at(t), threshold=t, iou_thr=iou_thr))
    return out


def best_threshold(sweep: Sequence[Metrics], target_recall: float = 0.95) -> Optional[Metrics]:
    """Najwyższy próg, przy którym recall wad >= cel. None, jeśli cel nie jest osiągalny."""
    ok = [m for m in sweep if not math.isnan(m.recall) and m.recall >= target_recall]
    if not ok:
        return None
    return max(ok, key=lambda m: m.threshold)


def filter_by_conf(boxes_with_conf: np.ndarray, thr: float) -> np.ndarray:
    """(N,5) x1,y1,x2,y2,conf -> (M,4) z conf >= thr."""
    a = np.asarray(boxes_with_conf, dtype=np.float64).reshape(-1, 5)
    return a[a[:, 4] >= thr, :4]


def format_table(rows: Sequence[Metrics]) -> str:
    head = f"{'próg':>6} {'recall':>7} {'(Wilson↓)':>9} {'FP/obraz':>9} {'recall obr.':>11} {'fałsz. alarm obr.':>17}"
    lines = [head, "-" * len(head)]

    def f(v):
        return "   -" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.3f}"

    for m in rows:
        lines.append(f"{m.threshold:>6.2f} {f(m.recall):>7} {f(m.recall_wilson_low):>9} {f(m.fp_per_image):>9} "
                     f"{f(m.image_recall):>11} {f(m.image_false_alarm_rate):>17}")
    return "\n".join(lines)


def metrics_dict_list(rows: Sequence[Metrics]) -> List[Dict]:
    return [m.to_dict() for m in rows]
