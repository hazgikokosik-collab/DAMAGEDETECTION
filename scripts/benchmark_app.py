"""Wgrywa cały folder zdjęć do DZIAŁAJĄCEJ aplikacji i mierzy czas reakcji oraz trafność.

Najpierw uruchom aplikację (w innym terminalu), np.:
  python3 scripts/run_app.py --config configs/app_probny.yaml --source none

Potem:
  # zbiór z etykietami (data.yaml + test/images + test/labels) -> czas + jak często się myli
  python3 scripts/benchmark_app.py --data datasets/test_probny --split test
  # dowolny folder zdjęć bez etykiet -> tylko czas
  python3 scripts/benchmark_app.py --data ~/zdjecia_z_kamery

Każde zdjęcie jest zapisywane przez aplikację jak zwykła Ocena (ID części: TEST-<nazwa>), więc trafia też
do results/ i log.csv. Wynik dla każdego zdjęcia: runs/benchmark/<data>_<godzina>.csv.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path

import _bootstrap  # noqa: F401
from _bootstrap import REPO_ROOT
from paintdefect.benchmark import load_items, run, save_csv, summary


def make_sender(url: str, prefix: str):
    def send(path: Path):
        boundary = uuid.uuid4().hex
        part_id = f"{prefix}-{re.sub(r'[^0-9A-Za-z._-]+', '_', path.stem)}"[:100]
        body = (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"part_id\"\r\n\r\n{part_id}\r\n"
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{path.name}\"\r\n"
            "Content-Type: application/octet-stream\r\n\r\n"
        ).encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(url.rstrip("/") + "/api/upload", data=body, method="POST",
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                data = json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")
            raise SystemExit(f"Aplikacja odrzuciła {path.name}: HTTP {e.code} {detail}") from None
        except urllib.error.URLError as e:
            raise SystemExit(f"Brak połączenia z aplikacją pod {url} ({e.reason}). Czy run_app.py działa?") from None
        return data, time.perf_counter() - t0

    return send


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="zbiór YOLO z data.yaml albo zwykły folder zdjęć")
    ap.add_argument("--split", default="test", help="podział zbioru (gdy zbiór ma train/valid/test)")
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="adres działającej aplikacji")
    ap.add_argument("--limit", type=int, help="tylko pierwsze N zdjęć")
    ap.add_argument("--iou", type=float, default=0.3, help="IoU trafienia wady (projekt: 0.3)")
    ap.add_argument("--part-prefix", default="TEST", help="początek ID części w zapisanych wynikach")
    ap.add_argument("--out", type=Path, help="plik CSV z wynikiem dla każdego zdjęcia")
    a = ap.parse_args()

    items = load_items(a.data, a.split, a.limit)
    with_labels = items[0].labels is not None
    print(f"{len(items)} zdjęć z {a.data} ({'z etykietami' if with_labels else 'bez etykiet - tylko czas'}) "
          f"-> {a.url}\n")

    def progress(i, n, r):
        mark = {"pominieta_wada": "  <- POMINIĘTA WADA", "falszywy_alarm": "  <- FAŁSZYWY ALARM",
                "niepelne_trafienie": "  <- część wad bez ramki"}.get(r.blad, "")
        print(f"[{i:3d}/{n}] {r.obraz[:48]:48s} {r.czas_s:6.2f} s  {r.decyzja:9s}{mark}")

    results, metrics = run(items, make_sender(a.url, a.part_prefix), a.iou, progress)
    print("\n" + summary(results, metrics))
    out = a.out or REPO_ROOT / "runs" / "benchmark" / f"{datetime.now():%Y%m%d_%H%M%S}.csv"
    save_csv(results, out)
    print(f"\nWynik dla każdego zdjęcia: {out}")


if __name__ == "__main__":
    main()
