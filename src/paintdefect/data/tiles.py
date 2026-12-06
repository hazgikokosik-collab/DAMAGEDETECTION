"""Generator kafelkowanego zbioru treningowego.

Cel: model w trybie "Zatrzymaj i oceń" widzi kafelki 1280 px wycięte z obrazu w pełnej rozdzielczości,
więc wady mają tam inną skalę niż na całym pomniejszonym zdjęciu. Trening na mieszance pełnych obrazów
i kafelków (ta sama siatka co przy inferencji) utrzymuje spójność skali.

Zasady dla ramek przy cięciu:
* ramka jest przycinana do kafelka,
* zostaje, jeśli zachowała >= ``min_area_frac`` swojego pola,
* ALBO jeśli jest długa i dobrze widoczna: długi bok widocznej części >= ``long_min_px`` ORAZ wzdłuż każdej
  osi, w której ramka została ucięta, widać >= min(``min_cut_px``, połowa oryginalnego wymiaru)
  - typowo fragment długiej rysy, który nadal jednoznacznie jest wadą (a nie wąski skrawek plamy przy krawędzi),
* w pozostałych przypadkach ramka jest pomijana (zbyt mały skrawek wady),
* kafelki bez ramek (tło, obrazy negatywne) są zachowywane z prawdopodobieństwem ``empty_keep_frac``.
"""

from __future__ import annotations

import logging
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from ..inference.tiling import tile_grid
from .augment import recolor
from .dataset import DatasetWriter, YoloDataset
from .yolo_io import LabelBox

log = logging.getLogger(__name__)


@dataclass
class TileParams:
    tile_size: int = 1280
    overlap: float = 0.2
    min_area_frac: float = 0.4
    long_min_px: int = 96
    min_cut_px: int = 48
    empty_keep_frac: float = 0.3
    include_full: bool = True
    recolor_copies: int = 0
    seed: int = 0
    jpeg_quality: int = 95


def clip_boxes_to_tile(
    boxes_px: List[Tuple[int, float, float, float, float]],
    tile: Tuple[int, int, int, int],
    min_area_frac: float = 0.4,
    long_min_px: float = 96,
    min_cut_px: float = 48,
) -> Tuple[List[Tuple[int, float, float, float, float]], int]:
    """Przycina ramki (cls, x1, y1, x2, y2 w pikselach obrazu) do kafelka.

    Zwraca (ramki we współrzędnych kafelka, liczba pominiętych częściowo widocznych ramek).
    """
    tx0, ty0, tx1, ty1 = tile
    out = []
    dropped = 0
    for c, x1, y1, x2, y2 in boxes_px:
        cx1, cy1, cx2, cy2 = max(x1, tx0), max(y1, ty0), min(x2, tx1), min(y2, ty1)
        cw, ch = cx2 - cx1, cy2 - cy1
        if cw <= 0 or ch <= 0:
            continue  # ramka poza kafelkiem
        orig_area = max(1e-9, (x2 - x1) * (y2 - y1))
        frac = cw * ch / orig_area
        ow, oh = x2 - x1, y2 - y1
        x_ok = cw >= ow - 1e-6 or cw >= min(min_cut_px, 0.5 * ow)
        y_ok = ch >= oh - 1e-6 or ch >= min(min_cut_px, 0.5 * oh)
        long_ok = max(cw, ch) >= long_min_px and x_ok and y_ok
        if frac >= min_area_frac or long_ok:
            out.append((c, cx1 - tx0, cy1 - ty0, cx2 - tx0, cy2 - ty0))
        else:
            dropped += 1
    return out, dropped


def _to_label(c: int, x1, y1, x2, y2, w, h) -> LabelBox:
    return LabelBox.from_xyxy_norm(c, x1 / w, y1 / h, x2 / w, y2 / h)


def tile_image(img: np.ndarray, boxes: List[LabelBox], p: TileParams, rng: random.Random,
               stats: Optional[Counter] = None):
    """Generator (nazwa_sufiksu, obraz_kafelka, etykiety) dla jednego obrazu."""
    stats = stats if stats is not None else Counter()
    h, w = img.shape[:2]
    px = []
    for b in boxes:
        x1, y1, x2, y2 = b.xyxy_norm()
        px.append((b.cls, x1 * w, y1 * h, x2 * w, y2 * h))
    if max(h, w) <= p.tile_size:
        return
    for tile in tile_grid(w, h, p.tile_size, p.overlap):
        tb, dropped = clip_boxes_to_tile(px, tile, p.min_area_frac, p.long_min_px, p.min_cut_px)
        stats["ramki_pominiete_przy_cieciu"] += dropped
        if not tb:
            if rng.random() >= p.empty_keep_frac:
                stats["puste_kafelki_odrzucone"] += 1
                continue
            stats["puste_kafelki_zachowane"] += 1
        x0, y0, x1, y1 = tile
        tw, th = x1 - x0, y1 - y0
        labels = [_to_label(c, a, b_, c2, d, tw, th) for c, a, b_, c2, d in tb]
        stats["kafelki"] += 1
        stats["ramki_w_kafelkach"] += len(labels)
        yield f"__t{x0}_{y0}", img[y0:y1, x0:x1], labels


def make_tiled_dataset(src_dir: Path, out_dir: Path, params: Optional[TileParams] = None,
                       splits: Tuple[str, ...] = ("train",), overwrite: bool = False) -> Counter:
    """Tworzy zbiór: kafelki (+ opcjonalnie pełne obrazy) dla wskazanych podziałów.

    Podziały spoza ``splits`` (domyślnie valid/test) są kopiowane bez zmian - ewaluacja odbywa się na pełnych
    obrazach tym samym trybem co w aplikacji (``scripts/evaluate.py --mode tiled``).
    """
    import cv2

    p = params or TileParams()
    src_dir = Path(src_dir)
    source = YoloDataset(src_dir)
    if not source.is_split:
        raise FileNotFoundError(f"Brak folderów train|valid|test/images w {src_dir}")
    writer = DatasetWriter(out_dir, overwrite, jpeg_quality=p.jpeg_quality)
    rng = random.Random(p.seed)
    stats: Counter = Counter()
    for smp in source.samples():
        split, boxes = smp.split, smp.boxes
        if split not in splits:
            writer.add(split, smp.name, smp.image, boxes)
            stats[f"{split}:kopie"] += 1
            continue
        img = cv2.imread(str(smp.image))
        if img is None:
            log.warning("Nie mogę wczytać %s", smp.image)
            continue
        variants = [("", img)]
        for k in range(p.recolor_copies):
            variants.append((f"__kolor{k}", recolor(img, rng)))
        for vsuf, vimg in variants:
            if p.include_full:
                # oryginał kopiowany bez ponownej kompresji, kopie kolorystyczne jako JPEG
                writer.add(split, smp.name + vsuf, vimg if vsuf else smp.image, boxes)
                stats[f"{split}:pelne_obrazy"] += 1
            for suf, timg, labels in tile_image(vimg, boxes, p, rng, stats):
                writer.add(split, smp.name + vsuf + suf, timg, labels)
                stats[f"{split}:kafelki"] += 1
    writer.finish(source.names, (
        f"Zbiór kafelkowy z {src_dir.name}: tile={p.tile_size}, overlap={p.overlap}, "
        f"pełne obrazy={p.include_full}, kopie kolorystyczne={p.recolor_copies}"))
    return stats
