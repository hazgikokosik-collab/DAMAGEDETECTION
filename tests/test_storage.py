from __future__ import annotations

import csv
import json

import numpy as np

from paintdefect.storage import InspectionRecord, ResultStore, sanitize_part_id


def _rec(dets, part="P-01/ąę", mode="zatrzymaj_i_ocen"):
    return InspectionRecord(detections=dets, is_defect=bool(dets), threshold=0.1, mode=mode, source="kamera",
                            part_id=part,
                            model={"plik": "best.engine", "sha256": "abc", "wersja": "v1"}, width=64, height=48,
                            inference_ms=12.3)


def test_sanitize_part_id():
    assert sanitize_part_id(" P-01/ąę ") == "P-01"
    assert sanitize_part_id("../../etc") == "etc"
    assert sanitize_part_id("") == ""


def test_save_writes_all_files_and_csv(tmp_path):
    store = ResultStore(tmp_path / "res")
    img = np.zeros((48, 64, 3), np.uint8)
    d = store.save(img, img, _rec([{"x1": 1, "y1": 2, "x2": 10, "y2": 20, "conf": 0.55, "label": "wada"}]))
    root = tmp_path / "res"
    for k in ("oryginal", "ramki", "json"):
        assert (root / d["pliki"][k]).exists()
    js = json.loads((root / d["pliki"]["json"]).read_text(encoding="utf-8"))
    assert js["decyzja"] == "wada" and js["liczba_wad"] == 1 and js["prog"] == 0.1
    assert js["model"]["sha256"] == "abc" and js["tryb"] == "zatrzymaj_i_ocen"
    assert js["id_czesci"] == "P-01/ąę" and js["czas"]
    assert js["wykrycia"][0]["conf"] == 0.55

    d2 = store.save(img, img, _rec([], part="P2", mode="wgrane_zdjecie"))
    assert d2["decyzja"] == "brak_wady"
    with open(root / "log.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 and rows[0]["decyzja"] == "wada" and rows[1]["tryb"] == "wgrane_zdjecie"
    rec = store.recent(10)
    assert [r["id"] for r in rec] == [d2["id"], d["id"]]
    assert store.load(d["id"])["id"] == d["id"]
    assert store.load("../../x") is None and store.load("20990101_000000_000") is None


def test_unique_ids_same_timestamp(tmp_path):
    store = ResultStore(tmp_path)
    img = np.zeros((8, 8, 3), np.uint8)
    r = _rec([], part="X")
    ids = {store.save(img, img, r)["id"] for _ in range(3)}
    assert len(ids) == 3


def test_png_original(tmp_path):
    store = ResultStore(tmp_path, original_format="png")
    img = np.zeros((8, 8, 3), np.uint8)
    d = store.save(img, img, _rec([]))
    assert d["pliki"]["oryginal"].endswith(".png")


def test_uploaded_original_saved_byte_for_byte(tmp_path):
    import cv2

    store = ResultStore(tmp_path / "res", original_format="jpg")
    img = np.zeros((48, 64, 3), np.uint8)
    for ext in (".png", ".jpg", ".bmp", ".tif"):
        ok, buf = cv2.imencode(ext, img)
        raw = buf.tobytes() + b"EXIF-i-inne-dane-pliku" if ext == ".jpg" else buf.tobytes()
        d = store.save(img, img, _rec([]), original_file=raw)
        p = tmp_path / "res" / d["pliki"]["oryginal"]
        assert p.suffix == {".tif": ".tif"}.get(ext, ext) and p.read_bytes() == raw
    # nieznany format -> oryginał kodowany wg configu (jak klatka z kamery)
    d = store.save(img, img, _rec([]), original_file=b"????")
    assert d["pliki"]["oryginal"].endswith("_oryginal.jpg")


def test_store_records_decision_it_is_given(tmp_path):
    # Decyzję podejmuje Ocena; zapis jej nie przelicza (jedno źródło prawdy)
    store = ResultStore(tmp_path / "res")
    img = np.zeros((48, 64, 3), np.uint8)
    rec = _rec([{"x1": 1, "y1": 2, "x2": 10, "y2": 20, "conf": 0.55, "label": "wada"}])
    rec.is_defect = False
    d = store.save(img, img, rec)
    assert d["decyzja"] == "brak_wady" and store.recent(1)[0]["decyzja"] == "brak_wady"
