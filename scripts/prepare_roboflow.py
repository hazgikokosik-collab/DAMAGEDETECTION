"""Przygotowanie zbioru z Roboflow (eksport YOLO) do treningu jednej klasy ``wada``.

Co robi:
  * scratch, runs -> wada (klasa 0); ramki dirt i water marks usuwane, zdjęcia zostają jako negatywy,
  * poligony w etykietach -> ramki,
  * kopie tego samego zdjęcia (DSC_xxxx w nazwie Roboflow) scalane, a grupy trzymane w jednym podziale,
  * opcjonalnie cofnięcie rozciągnięcia 640x640 (--restore-aspect),
  * raport: <wyjście>/prepare_report.json.

Przykłady:
  # lokalny eksport (np. fork bez resize, pobrany ręcznie jako "YOLOv8"):
  python scripts/prepare_roboflow.py --src datasets/raw/final-year-car-paint-defect-1 --out datasets/roboflow_wada

  # pobranie przez API (klucz tylko w zmiennej środowiskowej!):
  export ROBOFLOW_API_KEY=...        # Windows: set ROBOFLOW_API_KEY=...
  python scripts/prepare_roboflow.py --download --workspace NASZ_WORKSPACE \\
      --project final-year-car-paint-defect --version 2 --src datasets/raw/rf_v2 --out datasets/roboflow_wada
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import _bootstrap  # noqa: F401
from paintdefect.data.remap import download_roboflow, parse_mapping_args, prepare_dataset


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="folder eksportu YOLO (data.yaml + train/valid/test)")
    ap.add_argument("--out", required=True, type=Path, help="folder wynikowy")
    ap.add_argument("--keep", action="append", help="klasa do zachowania, np. scratch=wada (domyślnie scratch, runs)")
    ap.add_argument("--drop", action="append", help="klasa do usunięcia (domyślnie dirt, 'water marks')")
    ap.add_argument("--unknown", choices=["error", "drop"], default="error", help="co z klasami spoza list")
    ap.add_argument("--no-dedupe", action="store_true", help="nie scalaj kopii / nie poprawiaj podziału")
    ap.add_argument("--restore-aspect", type=float, default=None,
                    help="proporcje szer./wys. oryginałów (np. 1.5 dla 3:2), cofa rozciągnięcie 640x640")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--download", action="store_true", help="najpierw pobierz z Roboflow do --src")
    ap.add_argument("--workspace", default="poli-h7nww")
    ap.add_argument("--project", default="final-year-car-paint-defect")
    ap.add_argument("--version", type=int, default=1)
    ap.add_argument("--format", default="yolov8", help="format eksportu Roboflow")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    src = a.src
    if a.download:
        src = download_roboflow(a.workspace, a.project, a.version, a.src, a.format)
        print(f"Pobrano do: {src}")
    mapper = parse_mapping_args(a.keep, a.drop, a.unknown)
    rep = prepare_dataset(src, a.out, mapper, dedupe=not a.no_dedupe, restore_aspect=a.restore_aspect,
                          overwrite=a.overwrite)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    print(f"\nGotowe: {a.out / 'data.yaml'}")


if __name__ == "__main__":
    main()
