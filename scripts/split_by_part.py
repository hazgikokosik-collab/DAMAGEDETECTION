"""Podział własnych zdjęć (eksport YOLO z CVAT) na train/valid/test WEDŁUG CZĘŚCI.

Żadna część nie trafia do dwóch podziałów (inaczej wynik na teście byłby zawyżony).
ID części jest brane z nazwy pliku wyrażeniem regularnym z grupą (?P<part>...).

Przykład (nazwy plików typu P017_ujecie03.jpg):
  python scripts/split_by_part.py --src datasets/cvat_export --out datasets/wlasne_split \\
      --part-regex "^(?P<part>[^_]+)_" --ratios 0.7 0.15 0.15
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import _bootstrap  # noqa: F401
from paintdefect.data.remap import ClassMapper
from paintdefect.data.split_by_part import DEFAULT_PART_REGEX, split_dataset


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--part-regex", default=DEFAULT_PART_REGEX)
    ap.add_argument("--ratios", nargs=3, type=float, default=[0.7, 0.15, 0.15], metavar=("TRAIN", "VALID", "TEST"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--class-name", action="append", default=None,
                    help="nazwa klasy z CVAT mapowana na 'wada' (domyślnie: wada)")
    ap.add_argument("--unmatched", choices=["error", "own"], default="error",
                    help="pliki niepasujące do wzorca: błąd albo każdy jako osobna część")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    names = a.class_name or ["wada"]
    mapper = ClassMapper(keep={n: "wada" for n in names}, drop=(), unknown="error")
    rep = split_dataset(a.src, a.out, a.part_regex, tuple(a.ratios), a.seed, mapper, a.unmatched, a.overwrite)
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
