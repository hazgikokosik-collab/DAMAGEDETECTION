"""Augmentacja offline: "przemalowanie" zdjęcia na inny kolor lakieru.

Zbiór z Roboflow to prawie szary panel (nasycenie ~0). Augmentacja HSV w Ultralytics MNOŻY nasycenie, więc
z szarego obrazu nie zrobi koloru - zmiana odcienia (hsv_h) nic nie daje. Ta funkcja nadaje obrazowi losowy
odcień i nasycenie, zachowując jasność (kształt wad, odbicia). Jasne odbicia światła zostają białawe
(nasycenie maleje przy wysokiej jasności), jak na prawdziwym lakierze.
"""

from __future__ import annotations

import random
from typing import Optional

import numpy as np


def recolor(img_bgr: np.ndarray, rng: Optional[random.Random] = None, hue: Optional[float] = None,
            sat: Optional[float] = None, value_gain: Optional[float] = None) -> np.ndarray:
    """Zwraca kopię obrazu w innym kolorze. ``hue`` w [0, 180) (OpenCV), ``sat`` w [0, 1]."""
    import cv2

    rng = rng or random.Random()
    hue = rng.uniform(0, 180) if hue is None else hue
    sat = rng.uniform(0.25, 0.85) if sat is None else sat
    value_gain = rng.uniform(0.6, 1.3) if value_gain is None else value_gain
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    v = np.clip(hsv[..., 2] * value_gain, 0, 255)
    highlight = np.clip((v - 200.0) / 55.0, 0, 1)  # odbicia: mniej koloru
    hsv[..., 0] = hue
    hsv[..., 1] = np.clip(np.maximum(hsv[..., 1], sat * 255.0 * (1.0 - highlight)), 0, 255)
    hsv[..., 2] = v
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
