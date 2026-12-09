"""Podstawowe operacje na ramkach w formacie ``(x1, y1, x2, y2)`` w pikselach.

Celowo czysty numpy - bez torcha - żeby działało w testach i na każdym komputerze.
"""

from __future__ import annotations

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
