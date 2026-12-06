from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paintdefect.inference.detector import Backend  # noqa: E402


class FakeBackend(Backend):
    """Atrapa modelu: zwraca ramki zależnie od obrazu.

    ``fn(img, imgsz) -> lista (x1, y1, x2, y2, conf, cls)`` we współrzędnych obrazu ``img``.
    Domyślnie: wykrywa jasne prostokąty (piksele > 200) jako wady z pewnością 0.9.
    """

    def __init__(self, fn=None, names=None):
        self.fn = fn
        self.names = names or {0: "wada"}
        self.calls = []

    def predict(self, img, imgsz, conf, iou):
        self.calls.append((img.shape, imgsz, conf))
        if self.fn is not None:
            rows = self.fn(img, imgsz)
        else:
            rows = bright_boxes(img)
        arr = np.array(rows, dtype=np.float32).reshape(-1, 6)
        return arr[arr[:, 4] >= conf] if len(arr) else arr


def bright_boxes(img, thr=200, conf=0.9):
    """Ramka obejmująca jasne piksele (jedna na obraz) - wystarczy do testów."""
    gray = img if img.ndim == 2 else img.max(axis=2)
    ys, xs = np.nonzero(gray > thr)
    if len(xs) == 0:
        return []
    return [(xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, conf, 0)]


@pytest.fixture
def fake_backend():
    return FakeBackend()


def write_img(path: Path, img) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), img)
