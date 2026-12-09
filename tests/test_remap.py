from __future__ import annotations

import json

import numpy as np
import pytest

from conftest import write_img
from paintdefect.data import yolo_io
from paintdefect.data.remap import ClassMapper, normalize_name, parse_mapping_args, prepare_dataset

NAMES = ["Dirt", "runs", "scratch", "water_marks"]  # celowo inna wielkość liter / podkreślnik


def _img(seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)


def make_export(root, files):
    """files: {(split, name): (seed, [label lines])}"""
    (root).mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text(f"train: train/images\nval: valid/images\nnc: 4\nnames: {NAMES}\n")
    for (split, name), (seed, lines) in files.items():
        write_img(root / split / "images" / f"{name}.jpg", _img(seed))
        lab = root / split / "labels" / f"{name}.txt"
        lab.parent.mkdir(parents=True, exist_ok=True)
        lab.write_text("\n".join(lines) + "\n")


def labels(out, split, name):
    return yolo_io.read_labels(out / split / "labels" / f"{name}.txt")


def test_normalize_name():
    assert normalize_name("Water Marks") == normalize_name("water_marks") == "water_marks"


def test_mapper_index_map_and_unknown():
    m = ClassMapper()
    assert m.build_index_map(NAMES) == {0: None, 1: 0, 2: 0, 3: None}
    with pytest.raises(ValueError):
        ClassMapper().build_index_map(["scratch", "dent"])
    assert ClassMapper(unknown="drop").build_index_map(["scratch", "dent"]) == {0: 0, 1: None}
    m2 = parse_mapping_args(["scratch=wada", "runs"], ["dirt"], "drop")
    assert m2.keep == {"scratch": "wada", "runs": "wada"} and m2.drop == ("dirt",)


def test_prepare_remap_polygons_and_negatives(tmp_path):
    src = tmp_path / "rf"
    make_export(src, {
        # polygon scratch + bbox dirt w jednym pliku (problem z eksportu Roboflow)
        ("train", "A_jpg.rf.aaa111"): (1, ["2 0.1 0.1 0.3 0.1 0.3 0.4 0.1 0.4", "0 0.8 0.8 0.05 0.05"]),
        # tylko dirt + water marks -> obraz zostaje jako negatyw z pustym plikiem
        ("train", "B_jpg.rf.bbb222"): (2, ["0 0.5 0.5 0.1 0.1", "3 0.2 0.2 0.1 0.1"]),
        ("valid", "C_jpg.rf.ccc333"): (3, ["1 0.5 0.5 0.2 0.2", "3 0.1 0.1 0.05 0.05"]),
    })
    out = tmp_path / "out"
    rep = prepare_dataset(src, out)
    a = labels(out, "train", "A_jpg.rf.aaa111")
    assert len(a) == 1 and a[0].cls == 0
    assert a[0].xyxy_norm() == pytest.approx((0.1, 0.1, 0.3, 0.4), abs=1e-5)
    assert (out / "train" / "images" / "B_jpg.rf.bbb222.jpg").exists()
    assert labels(out, "train", "B_jpg.rf.bbb222") == []
    c = labels(out, "valid", "C_jpg.rf.ccc333")
    assert len(c) == 1 and c[0].cls == 0
    assert yolo_io.read_names(out) == ["wada"]
    st = rep["statystyki"]
    assert st["poligony_zamienione_na_ramki"] == 1
    assert st["usuniete:Dirt"] == 2 and st["usuniete:water_marks"] == 2
    assert st["negatywy:train"] == 1
    assert json.loads((out / "prepare_report.json").read_text())["klasy_docelowe"] == ["wada"]


def test_prepare_merges_duplicates_and_fixes_leakage(tmp_path):
    src = tmp_path / "rf"
    make_export(src, {
        # ta sama fotografia DSC_0001 w train i test z różnymi adnotacjami
        ("train", "DSC_0001_JPG.rf.111"): (7, ["2 0.2 0.2 0.1 0.1"]),
        ("train", "DSC_0001_JPG.rf.222"): (7, ["2 0.2 0.2 0.1 0.1", "1 0.7 0.7 0.2 0.2"]),
        ("test", "DSC_0001_JPG.rf.333"): (7, []),
        ("test", "DSC_0002_JPG.rf.444"): (8, ["1 0.5 0.5 0.3 0.3"]),
    })
    out = tmp_path / "out"
    rep = prepare_dataset(src, out)
    train_imgs = [p.name for p in yolo_io.list_images(out / "train" / "images")]
    test_imgs = [p.name for p in yolo_io.list_images(out / "test" / "images")]
    assert len(train_imgs) == 1 and train_imgs[0].startswith("DSC_0001")
    assert test_imgs == ["DSC_0002_JPG.rf.444.jpg"]
    merged = labels(out, "train", train_imgs[0][:-4])
    assert len(merged) == 2  # suma adnotacji bez podwójnej ramki
    assert rep["scalone_kopie"] == 2 and rep["przeniesione_grupy"] == 1


def test_prepare_no_dedupe_and_restore_aspect(tmp_path):
    src = tmp_path / "rf"
    make_export(src, {("train", "X_jpg.rf.1"): (1, ["2 0.5 0.5 0.2 0.2"])})
    out = tmp_path / "out"
    prepare_dataset(src, out, dedupe=False, restore_aspect=1.5)
    import cv2

    img = cv2.imread(str(out / "train" / "images" / "X_jpg.rf.1.jpg"))
    assert img.shape[:2] == (64, 96)
    with pytest.raises(FileExistsError):
        prepare_dataset(src, out)
