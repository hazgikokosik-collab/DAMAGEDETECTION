"""Kafelkowanie obrazu w pełnej rozdzielczości i scalanie wykryć z kafelków.

Tryb "Zatrzymaj i oceń": klatka 12 Mpx jest cięta na zachodzące kafelki (domyślnie 1280 px, 20 % zakładki)
+ jedno przejście całego obrazu pomniejszonego do imgsz. Wykrycia są przeliczane do współrzędnych całego
obrazu, a następnie:

1. NMS niezależne od klasy (duplikaty tej samej wady z sąsiednich kafelków),
2. łączenie fragmentów (powtarzane aż do braku zmian):
   a) ramki, których przecięcie / pole mniejszej >= ``fuse_ios`` (np. fragment rysy wewnątrz ramki
      z przejścia całego obrazu) -> suma ramek,
   b) "szwy": ramka ucięta przez wewnętrzną krawędź kafelka (np. prawą krawędź kafelka A) i ramka ucięta
      przez przeciwną krawędź sąsiedniego kafelka (lewą krawędź kafelka B), które się przecinają
      w strefie zakładki -> suma ramek. Tak jedna długa rysa przechodząca przez kilka kafelków
      zostaje jedną ramką (zasada oznaczania: jedna ciągła rysa = jedna ramka).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from ..boxes import nms


class TooManyTiles(ValueError):
    """Obraz dałby więcej kafelków niż ``max_tiles`` (ochrona przed bardzo długą Oceną)."""


OPPOSITE = {"left": "right", "right": "left", "top": "bottom", "bottom": "top"}


def tile_starts(length: int, tile: int, overlap: float) -> List[int]:
    """Początki kafelków wzdłuż jednej osi.

    Kafelki są rozłożone równomiernie tak, że pierwszy zaczyna się na 0, ostatni kończy dokładnie na krawędzi
    obrazu, a zakładka między sąsiednimi kafelkami jest >= ``overlap * tile``.
    """
    if tile <= 0:
        raise ValueError("Rozmiar kafelka musi być > 0")
    if not 0 <= overlap < 1:
        raise ValueError("Zakładka musi być w przedziale [0, 1)")
    if length <= tile:
        return [0]
    stride = max(1.0, tile * (1.0 - overlap))
    n = int(math.ceil((length - tile) / stride)) + 1
    span = length - tile
    return [int(round(i * span / (n - 1))) for i in range(n)]


def tile_grid(width: int, height: int, tile: int, overlap: float) -> List[Tuple[int, int, int, int]]:
    """Lista kafelków ``(x0, y0, x1, y1)`` pokrywających cały obraz (również krawędzie)."""
    xs = tile_starts(width, tile, overlap)
    ys = tile_starts(height, tile, overlap)
    return [(x, y, min(x + tile, width), min(y + tile, height)) for y in ys for x in xs]


@dataclass
class RawDetection:
    """Wykrycie we współrzędnych całego obrazu, przed scalaniem.

    ``cut``: dla ramek z kafelków - które boki ramki leżą na WEWNĘTRZNEJ krawędzi kafelka
    (czyli obiekt mógł zostać ucięty); wartość = współrzędna tej krawędzi.
    """

    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls: int = 0
    source: str = "full"  # "full" albo "tile"
    cut: Dict[str, float] = field(default_factory=dict)

    @property
    def box(self) -> Tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)


def cut_sides(box: Sequence[float], tile: Sequence[int], img_w: int, img_h: int, margin: float) -> Dict[str, float]:
    """Które boki ramki dotykają wewnętrznej krawędzi kafelka (nie krawędzi obrazu)."""
    x1, y1, x2, y2 = box
    tx0, ty0, tx1, ty1 = tile
    out: Dict[str, float] = {}
    if tx0 > 0 and x1 <= tx0 + margin:
        out["left"] = float(tx0)
    if ty0 > 0 and y1 <= ty0 + margin:
        out["top"] = float(ty0)
    if tx1 < img_w and x2 >= tx1 - margin:
        out["right"] = float(tx1)
    if ty1 < img_h and y2 >= ty1 - margin:
        out["bottom"] = float(ty1)
    return out


def _intersects(a: RawDetection, b: RawDetection, tol: float) -> bool:
    return (min(a.x2, b.x2) - max(a.x1, b.x1) > -tol) and (min(a.y2, b.y2) - max(a.y1, b.y1) > -tol)


def _ios(a: RawDetection, b: RawDetection) -> float:
    """Przecięcie / pole mniejszej ramki - wersja skalarna (szybsza niż numpy dla pojedynczej pary)."""
    iw = min(a.x2, b.x2) - max(a.x1, b.x1)
    ih = min(a.y2, b.y2) - max(a.y1, b.y1)
    if iw <= 0 or ih <= 0:
        return 0.0
    smaller = min((a.x2 - a.x1) * (a.y2 - a.y1), (b.x2 - b.x1) * (b.y2 - b.y1))
    return iw * ih / smaller if smaller > 0 else 0.0


def _seam_match(a: RawDetection, b: RawDetection, tol: float) -> bool:
    """a ucięta np. z prawej na krawędzi X_a, b ucięta z lewej na krawędzi X_b < X_a, i się przecinają."""
    if not _intersects(a, b, tol):
        return False
    for first, second in ((a, b), (b, a)):
        for side, coord in first.cut.items():
            opp = OPPOSITE[side]
            if opp not in second.cut:
                continue
            c2 = second.cut[opp]
            # krawędzie kafelków muszą tworzyć strefę zakładki: dla prawej/dolnej coord > c2
            if side in ("right", "bottom") and coord > c2:
                return True
            if side in ("left", "top") and coord < c2:
                return True
    return False


def _union(a: RawDetection, b: RawDetection) -> RawDetection:
    x1, y1, x2, y2 = min(a.x1, b.x1), min(a.y1, b.y1), max(a.x2, b.x2), max(a.y2, b.y2)
    cut: Dict[str, float] = {}
    # bok połączonej ramki dziedziczy znacznik ucięcia od ramki, która ten bok wyznacza
    for side, val, getter in (
        ("left", x1, lambda d: d.x1),
        ("top", y1, lambda d: d.y1),
        ("right", x2, lambda d: d.x2),
        ("bottom", y2, lambda d: d.y2),
    ):
        for d in (a, b):
            if side in d.cut and abs(getter(d) - val) < 1e-6:
                cut[side] = d.cut[side]
    best = a if a.conf >= b.conf else b
    return RawDetection(x1, y1, x2, y2, max(a.conf, b.conf), best.cls,
                        "full" if "full" in (a.source, b.source) else "tile", cut)


def merge_detections(
    dets: List[RawDetection],
    nms_iou: float = 0.5,
    fuse_ios: float = 0.6,
    seam_tol: float = 2.0,
    max_iter: int = 50,
) -> List[RawDetection]:
    """NMS niezależne od klasy, potem łączenie fragmentów aż do stabilizacji (patrz opis modułu)."""
    if not dets:
        return []
    keep = nms([d.box for d in dets], [d.conf for d in dets], nms_iou)
    cur = [dets[i] for i in keep]
    for _ in range(max_iter):
        changed = False
        cur.sort(key=lambda d: -d.conf)
        i = 0
        while i < len(cur):
            j = i + 1
            while j < len(cur):
                a, b = cur[i], cur[j]
                if _intersects(a, b, seam_tol) and (_ios(a, b) >= fuse_ios or _seam_match(a, b, seam_tol)):
                    cur[i] = _union(a, b)
                    del cur[j]
                    changed = True
                    j = i + 1  # ramka i urosła - sprawdź ponownie pozostałe
                else:
                    j += 1
            i += 1
        if not changed:
            break
    cur.sort(key=lambda d: -d.conf)
    return cur


def filter_conf(dets: List[RawDetection], conf: float) -> List[RawDetection]:
    return [d for d in dets if d.conf >= conf]


def tile_offsets_for_image(width: int, height: int, tile: int, overlap: float,
                           max_tiles: Optional[int] = None) -> List[Tuple[int, int, int, int]]:
    grid = tile_grid(width, height, tile, overlap)
    if max_tiles is not None and len(grid) > max_tiles:
        raise TooManyTiles(f"Obraz {width}x{height} px dałby {len(grid)} kafelków (limit {max_tiles}). "
                           "Zmniejsz zdjęcie albo zwiększ tiling.tile_size / max_tiles w configu.")
    return grid
