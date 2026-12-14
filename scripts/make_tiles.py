"""Kafelkowany zbiór treningowy z obrazów w natywnej rozdzielczości (ta sama siatka co w aplikacji).

Wynik: pełne obrazy + kafelki (train), valid/test kopiowane bez zmian (ewaluacja: evaluate.py --mode tiled).

Przykład:
  python scripts/make_tiles.py --src datasets/wlasne_split --out datasets/wlasne_tiles \\
      --tile 1280 --overlap 0.2 --empty-keep 0.3
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import _bootstrap  # noqa: F401
from paintdefect.data.tiles import TileParams, make_tiled_dataset


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tile", type=int, default=1280, help="rozmiar kafelka [px] (jak tiling.tile_size w app.yaml)")
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--min-area-frac", type=float, default=0.4,
                    help="zachowaj ramkę, jeśli w kafelku zostało >= tyle jej pola")
    ap.add_argument("--long-min-px", type=int, default=96,
                    help="...albo jeśli jej widoczna część ma długi bok >= tyle px (fragment długiej rysy)")
    ap.add_argument("--min-cut-px", type=int, default=48,
                    help="i wzdłuż uciętej osi widać >= tyle px (albo połowę wymiaru ramki)")
    ap.add_argument("--empty-keep", type=float, default=0.3, help="odsetek zachowanych pustych kafelków")
    ap.add_argument("--no-full", action="store_true", help="nie dołączaj pełnych obrazów (same kafelki)")
    ap.add_argument("--recolor-copies", type=int, default=0,
                    help="ile 'przemalowanych' kopii (inny kolor lakieru) każdego obrazu dodać")
    ap.add_argument("--splits", nargs="+", default=["train"], help="które podziały kafelkować")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = TileParams(tile_size=a.tile, overlap=a.overlap, min_area_frac=a.min_area_frac, long_min_px=a.long_min_px,
                   min_cut_px=a.min_cut_px, empty_keep_frac=a.empty_keep, include_full=not a.no_full,
                   recolor_copies=a.recolor_copies, seed=a.seed)
    stats = make_tiled_dataset(a.src, a.out, p, tuple(a.splits), overwrite=a.overwrite)
    for k, v in sorted(stats.items()):
        print(f"  {k}: {v}")
    print(f"Gotowe: {a.out / 'data.yaml'}")


if __name__ == "__main__":
    main()
