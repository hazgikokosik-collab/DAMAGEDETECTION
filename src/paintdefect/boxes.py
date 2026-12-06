"""Podstawowe operacje na ramkach w formacie ``(x1, y1, x2, y2)`` w pikselach.

Celowo czysty numpy - bez torcha - żeby działało w testach i na każdym komputerze.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def as_boxes(boxes) -> np.ndarray:
    """Zamienia listę/tablicę ramek na tablicę float64 o kształcie (N, 4)."""
    arr = np.asarray(boxes, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 4), dtype=np.float64)
    return arr.reshape(-1, 4)


def area(boxes) -> np.ndarray:
    b = as_boxes(boxes)
    return np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)


def intersection(a, b) -> np.ndarray:
    """Macierz pól przecięcia (len(a), len(b))."""
    a = as_boxes(a)
    b = as_boxes(b)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    return np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)


def iou_matrix(a, b) -> np.ndarray:
    """Macierz IoU (len(a), len(b))."""
    inter = intersection(a, b)
    union = area(a)[:, None] + area(b)[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(union > 0, inter / union, 0.0)
    return out


def ios_matrix(a, b) -> np.ndarray:
    """Przecięcie podzielone przez pole MNIEJSZEJ ramki (intersection over smaller)."""
    inter = intersection(a, b)
    smaller = np.minimum(area(a)[:, None], area(b)[None, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(smaller > 0, inter / smaller, 0.0)
    return out


def nms(boxes, scores, iou_threshold: float) -> list:
    """Klasyczne NMS niezależne od klasy. Zwraca indeksy zachowanych ramek (od najpewniejszej)."""
    b = as_boxes(boxes)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    order = list(np.argsort(-s, kind="stable"))
    keep = []
    while order:
        i = order.pop(0)
        keep.append(int(i))
        if not order:
            break
        ious = iou_matrix(b[i : i + 1], b[order])[0]
        order = [j for j, v in zip(order, ious) if v < iou_threshold]
    return keep


def clip_boxes(boxes, width: float, height: float) -> np.ndarray:
    b = as_boxes(boxes).copy()
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, width)
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, height)
    return b


def union_box(a: Sequence[float], b: Sequence[float]) -> tuple:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def yolo_to_xyxy(cx: float, cy: float, w: float, h: float, img_w: float, img_h: float) -> tuple:
    """Ramka YOLO (znormalizowana, środek + rozmiar) -> piksele (x1, y1, x2, y2)."""
    return (
        (cx - w / 2) * img_w,
        (cy - h / 2) * img_h,
        (cx + w / 2) * img_w,
        (cy + h / 2) * img_h,
    )


def xyxy_to_yolo(x1: float, y1: float, x2: float, y2: float, img_w: float, img_h: float) -> tuple:
    """Piksele (x1, y1, x2, y2) -> ramka YOLO (znormalizowana)."""
    return (
        (x1 + x2) / 2 / img_w,
        (y1 + y2) / 2 / img_h,
        (x2 - x1) / img_w,
        (y2 - y1) / img_h,
    )
