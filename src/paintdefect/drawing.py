"""Rysowanie ramek i paska decyzji na obrazie (OpenCV, BGR)."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

RED = (40, 40, 230)
GREEN = (60, 170, 60)
AMBER = (40, 150, 220)
WHITE = (255, 255, 255)


def draw_detections(img: np.ndarray, dets: Sequence, decision: Optional[bool] = None,
                    banner: Optional[str] = None, copy: bool = True) -> np.ndarray:
    """Rysuje ramki (z pewnością) i opcjonalnie pasek z decyzją u góry."""
    import cv2

    out = img.copy() if copy else img
    h, w = out.shape[:2]
    scale = max(w, h) / 1280.0
    thick = max(2, int(round(3.5 * scale)))
    font = 0.8 * max(1.0, scale)
    for i, d in enumerate(dets, 1):
        x1, y1, x2, y2 = (int(round(v)) for v in (d.x1, d.y1, d.x2, d.y2))
        cv2.rectangle(out, (x1, y1), (x2, y2), RED, thick)
        label = f"{i}: {d.conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font, max(1, thick // 2))
        ty = y1 - 4 if y1 - th - 6 > 0 else y2 + th + 4
        cv2.rectangle(out, (x1, ty - th - 4), (x1 + tw + 4, ty + 2), RED, -1)
        cv2.putText(out, label, (x1 + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, font, WHITE, max(1, thick // 2),
                    cv2.LINE_AA)
    if decision is not None or banner:
        text = banner or ("WADA" if decision else "BRAK WADY")
        color = AMBER if decision is None else (RED if decision else GREEN)
        bh = int(48 * max(1.0, scale))
        cv2.rectangle(out, (0, 0), (w, bh), color, -1)
        cv2.putText(out, text, (10, int(bh * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, 1.1 * max(1.0, scale), WHITE,
                    max(2, thick), cv2.LINE_AA)
    return out


def encode_jpeg(img: np.ndarray, quality: int = 85) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("Nie udało się zakodować JPEG")
    return buf.tobytes()
