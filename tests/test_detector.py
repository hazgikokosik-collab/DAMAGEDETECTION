from __future__ import annotations

import threading

import numpy as np
import pytest

from conftest import FakeBackend, bright_boxes
from paintdefect.inference.detector import Detector, TilingParams, resize_long_side


def scene(h=3040, w=4032):
    img = np.zeros((h, w, 3), np.uint8)
    img[1000:1040, 500:3500] = 255  # długa rysa przez kilka kafelków
    return img


def test_resize_long_side():
    img = np.zeros((3040, 4032, 3), np.uint8)
    small, s = resize_long_side(img, 1280)
    assert max(small.shape[:2]) == 1280 and s == pytest.approx(4032 / 1280)
    same, s2 = resize_long_side(np.zeros((100, 50, 3), np.uint8), 1280)
    assert s2 == 1.0 and same.shape == (100, 50, 3)


def test_fast_mode_downscales_and_maps_back():
    be = FakeBackend()
    det = Detector(be, imgsz=1280, conf_threshold=0.5)
    out = det.detect(scene(), mode="fast")
    assert len(be.calls) == 1 and max(be.calls[0][0][:2]) == 1280
    assert len(out) == 1
    d = out[0]
    assert d.x1 == pytest.approx(500, abs=8) and d.x2 == pytest.approx(3500, abs=8)
    assert d.y1 == pytest.approx(1000, abs=8) and d.label == "wada"


def test_tiled_mode_runs_tiles_plus_full_and_fuses_scratch():
    be = FakeBackend()
    det = Detector(be, imgsz=1280, conf_threshold=0.5, tiling_params=TilingParams(full_pass=False))
    out = det.detect(scene(), mode="tiled")
    assert len(be.calls) == 12  # 4 x 3 kafelki, bez przejścia całego obrazu
    assert len(out) == 1, out
    d = out[0]
    assert (d.x1, d.y1, d.x2, d.y2) == pytest.approx((500, 1000, 3500, 1040), abs=1)

    be2 = FakeBackend()
    det2 = Detector(be2, imgsz=1280, conf_threshold=0.5)
    out2 = det2.detect(scene(), mode="tiled")
    assert len(be2.calls) == 13 and len(out2) == 1


def test_two_separate_defects_stay_separate_in_tiled_mode():
    def fn(img, imgsz):
        # wykrywa osobno każdy jasny obszar w lewej i prawej połowie kafelka
        h, w = img.shape[:2]
        rows = []
        for xs in (slice(0, w // 2), slice(w // 2, w)):
            r = bright_boxes(img[:, xs])
            for x1, y1, x2, y2, c, k in r:
                rows.append((x1 + xs.start, y1, x2 + xs.start, y2, c, k))
        return rows

    img = np.zeros((2000, 2000, 3), np.uint8)
    img[100:150, 100:150] = 255
    img[1800:1850, 1800:1850] = 255
    det = Detector(FakeBackend(fn), imgsz=1280, conf_threshold=0.5, tiling_params=TilingParams(full_pass=False))
    out = det.detect(img, mode="tiled")
    assert len(out) == 2


def test_conf_threshold_and_defect_class_filter():
    def fn(img, imgsz):
        return [(0, 0, 10, 10, 0.3, 0), (20, 20, 30, 30, 0.8, 1), (40, 40, 50, 50, 0.9, 2)]

    be = FakeBackend(fn, names={0: "dirt", 1: "scratch", 2: "water marks"})
    det = Detector(be, imgsz=640, conf_threshold=0.2, defect_classes=["Scratch"])
    out = det.detect(np.zeros((100, 100, 3), np.uint8), mode="fast")
    assert [(d.x1, d.conf) for d in out] == [(20, pytest.approx(0.8))]
    with pytest.raises(ValueError):
        Detector(be, defect_classes=["wada"])


def test_candidates_threshold_without_rerun():
    be = FakeBackend(lambda img, s: [(0, 0, 10, 10, 0.3, 0), (50, 50, 60, 60, 0.7, 0)])
    det = Detector(be, imgsz=640, conf_threshold=0.5)
    img = np.zeros((100, 100, 3), np.uint8)
    cands = det.candidates(img, "fast", floor=0.01)
    assert len(cands) == 2
    assert len(cands.at(0.5)) == 1 and len(cands.at(0.1)) == 2
    assert len(be.calls) == 1
    assert [(d.x1, d.conf) for d in cands.at(0.5)] == [(d.x1, d.conf) for d in det.detect(img, "fast")]
    with pytest.raises(ValueError):
        cands.at(0.005)  # poniżej progu przebiegu - wynik byłby niepełny


def test_candidates_match_detect_in_tiled_mode():
    det = Detector(FakeBackend(), imgsz=1280, conf_threshold=0.5)
    cands = det.candidates(scene(), "tiled", floor=0.01)
    assert cands.mode == "tiled"
    a = [(d.x1, d.y1, d.x2, d.y2) for d in cands.at(0.5)]
    b = [(d.x1, d.y1, d.x2, d.y2) for d in det.detect(scene(), "tiled")]
    assert a == b and len(a) == 1


def test_unknown_mode_rejected():
    det = Detector(FakeBackend(), imgsz=64)
    with pytest.raises(ValueError):
        det.detect(np.zeros((10, 10, 3), np.uint8), mode="szybki")


def test_non_blocking_returns_none_when_gpu_busy():
    gate, entered = threading.Event(), threading.Event()

    def slow(img, imgsz):
        entered.set()
        gate.wait(5)
        return []

    det = Detector(FakeBackend(slow), imgsz=64)
    img = np.zeros((10, 10, 3), np.uint8)
    t = threading.Thread(target=det.detect, args=(img, "tiled"))
    t.start()
    try:
        assert entered.wait(5)
        assert det.detect(img, mode="fast", blocking=False) is None
    finally:
        gate.set()
        t.join(5)
    assert det.detect(img, mode="fast", blocking=False) == []


def test_model_info_hash(tmp_path):
    p = tmp_path / "m.pt"
    p.write_bytes(b"abc")
    det = Detector(FakeBackend(), model_path=str(p), model_version="v7")
    info = det.model_info()
    assert info["plik"] == "m.pt" and info["wersja"] == "v7"
    assert info["sha256"] == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_load_detector_resolves_model_path_against_base_dir(tmp_path):
    from paintdefect.config import AppConfig
    from paintdefect.inference.detector import load_detector

    cfg = AppConfig(base_dir=str(tmp_path))
    cfg.model.path = "weights/brak.engine"
    with pytest.raises(FileNotFoundError) as e:
        load_detector(cfg)  # bez pliku: czytelny błąd zamiast próby pobrania wag przez Ultralytics
    assert str(tmp_path / "weights" / "brak.engine") in str(e.value)


def test_size_limit_checked_before_any_model_pass():
    from paintdefect.inference.tiling import TooManyTiles

    be = FakeBackend()
    det = Detector(be, imgsz=1280, tiling_params=TilingParams(max_tiles=4))
    det.check_size(1280, 1280)  # jeden kafelek = tylko przejście całego obrazu
    det.check_size(2000, 1500)  # 2 x 2 = 4 kafelki
    with pytest.raises(TooManyTiles):
        det.check_size(4032, 3040)  # 4 x 3 = 12 kafelków
    with pytest.raises(TooManyTiles):
        det.detect(np.zeros((3040, 4032, 3), np.uint8), mode="tiled")
    assert be.calls == []  # także przejście całego obrazu nie ruszyło
    assert det.detect(np.zeros((3040, 4032, 3), np.uint8), mode="fast") == []  # Podgląd bez limitu kafelków
