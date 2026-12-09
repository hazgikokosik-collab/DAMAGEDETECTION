from __future__ import annotations

import json
import threading

import numpy as np
import pytest

from conftest import FakeBackend
from paintdefect.inference.detector import Detector
from paintdefect.inspection import InspectionUnavailable, Inspector, InvalidInspection
from paintdefect.storage import ResultStore


def scratch_image():
    img = np.zeros((1500, 2000, 3), np.uint8)
    img[600:640, 300:1700] = 255  # rysa przez szew kafelków
    return img


def make_inspector(tmp_path, backend=None, **kw):
    det = Detector(backend or FakeBackend(), imgsz=1280, conf_threshold=0.2, model_version="v-test")
    return Inspector(det, ResultStore(tmp_path / "wyniki"), **kw)


def test_camera_inspection_saves_binding_result(tmp_path):
    insp = make_inspector(tmp_path)
    img = scratch_image()
    before = img.copy()
    res = insp.inspect(img, "  P017 ", "kamera")
    assert np.array_equal(img, before)  # obraz wejściowy nie jest zmieniany
    assert res["decyzja"] == "wada" and res["liczba_wad"] == 1
    assert res["tryb"] == "zatrzymaj_i_ocen" and res["zrodlo"] == "kamera" and res["id_czesci"] == "P017"
    assert res["prog"] == 0.2 and res["model"]["wersja"] == "v-test"
    w = res["wykrycia"][0]
    assert (w["x1"], w["y1"], w["x2"], w["y2"]) == pytest.approx((300, 600, 1700, 640), abs=1)
    root = tmp_path / "wyniki"
    for k in ("oryginal", "ramki", "json"):
        assert (root / res["pliki"][k]).is_file()
    assert json.loads((root / res["pliki"]["json"]).read_text(encoding="utf-8"))["id"] == res["id"]
    assert insp.store.recent(1)[0]["id"] == res["id"]


def test_upload_inspection_without_defect(tmp_path):
    res = make_inspector(tmp_path).inspect(np.zeros((300, 400, 3), np.uint8), "P1", "wgrane", "zdj.png")
    assert res["decyzja"] == "brak_wady" and res["tryb"] == "wgrane_zdjecie"
    assert res["nazwa_wgranego_pliku"] == "zdj.png"


def test_part_id_rules(tmp_path):
    insp = make_inspector(tmp_path)
    with pytest.raises(InvalidInspection, match="ID części"):
        insp.inspect(scratch_image(), "   ", "kamera")
    with pytest.raises(InvalidInspection, match="za długie"):
        insp.inspect(scratch_image(), "x" * 101, "kamera")
    assert insp.store.recent(5) == []  # odrzucona Ocena niczego nie zapisuje
    optional = make_inspector(tmp_path, require_part_id=False)
    assert optional.inspect(np.zeros((10, 10, 3), np.uint8), None, "wgrane")["id_czesci"] == ""


def test_invalid_source_and_image(tmp_path):
    insp = make_inspector(tmp_path)
    with pytest.raises(ValueError):
        insp.inspect(scratch_image(), "P1", "podglad")
    with pytest.raises(InvalidInspection):
        insp.inspect(np.zeros((10, 10), np.uint8), "P1", "wgrane")


def test_unavailable_without_model(tmp_path):
    insp = Inspector(None, ResultStore(tmp_path), detector_error="brak pliku best.engine")
    assert not insp.available
    with pytest.raises(InspectionUnavailable, match="brak pliku"):
        insp.inspect(scratch_image(), "P1", "kamera")


def test_busy_during_inspection_and_serialized(tmp_path):
    gate = threading.Event()
    entered = threading.Event()

    def slow(img, imgsz):
        entered.set()
        gate.wait(5)
        return []

    insp = make_inspector(tmp_path, FakeBackend(slow))
    results = []
    threads = [threading.Thread(target=lambda i=i: results.append(insp.inspect(scratch_image(), f"P{i}", "kamera")))
               for i in range(2)]
    assert not insp.busy
    for t in threads:
        t.start()
    assert entered.wait(5)
    assert insp.busy
    gate.set()
    for t in threads:
        t.join(10)
    assert not insp.busy
    assert len(results) == 2 and len({r["id"] for r in results}) == 2


def test_too_large_image_is_rejected_before_model_runs(tmp_path):
    be = FakeBackend()
    det = Detector(be, imgsz=1280, conf_threshold=0.2)
    det.tiling.max_tiles = 4  # 2000x1500 przy kafelku 1280 -> 4 kafelki; większy obraz przekroczy limit
    insp = Inspector(det, ResultStore(tmp_path / "wyniki"))
    with pytest.raises(InvalidInspection, match="za duże"):
        insp.check_image_size(4032, 3040)  # same wymiary (np. z nagłówka pliku)
    with pytest.raises(InvalidInspection, match="za duże"):
        insp.inspect(np.zeros((3040, 4032, 3), np.uint8), "P1", "wgrane")
    assert be.calls == []  # model nie został uruchomiony ani razu
    assert not insp.busy and insp.store.recent(1) == []  # nic nie zapisano, Podgląd nie zablokowany
    insp.check_image_size(2000, 1500)  # w limicie - bez wyjątku
    assert insp.inspect(scratch_image(), "P1")["decyzja"] == "wada"


def test_upload_original_file_kept(tmp_path):
    import cv2

    img = scratch_image()
    raw = cv2.imencode(".png", img)[1].tobytes()
    res = make_inspector(tmp_path).inspect(img, "P1", "wgrane", "zdj.png", original_file=raw)
    assert (tmp_path / "wyniki" / res["pliki"]["oryginal"]).read_bytes() == raw


def test_decision_is_single_rule_shared_by_image_json_and_csv(tmp_path):
    from paintdefect.inspection import decide

    assert decide([]) is False and decide([object()]) is True
    insp = make_inspector(tmp_path)
    for img, expected in ((scratch_image(), "wada"), (np.zeros((300, 400, 3), np.uint8), "brak_wady")):
        res = insp.inspect(img, "P1")
        assert res["decyzja"] == expected and insp.store.recent(1)[0]["decyzja"] == expected
