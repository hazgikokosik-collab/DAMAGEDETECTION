from __future__ import annotations

import numpy as np
import pytest

from conftest import write_img
from paintdefect.data import yolo_io
from paintdefect.data.dataset import UNSPLIT, DatasetWriter, YoloDataset
from paintdefect.data.yolo_io import LabelBox


def make_split(root):
    (root / "data.yaml").parent.mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text("names:\n  0: wada\n")
    write_img(root / "train" / "images" / "a.jpg", np.zeros((40, 80, 3), np.uint8))
    (root / "train" / "labels").mkdir(parents=True)
    # poligon w etykiecie -> ramka
    (root / "train" / "labels" / "a.txt").write_text("0 0.25 0.25 0.75 0.25 0.75 0.75\n")
    write_img(root / "val" / "images" / "b.png", np.zeros((10, 10, 3), np.uint8))  # bez pliku etykiet


def test_reads_split_dataset_with_val_alias_and_polygons(tmp_path):
    make_split(tmp_path)
    ds = YoloDataset(tmp_path)
    assert ds.names == ["wada"] and ds.is_split and ds.splits == ["train", "valid"]
    samples = list(ds.samples())
    assert [(s.split, s.name) for s in samples] == [("train", "a"), ("valid", "b")]
    a, b = samples
    assert a.boxes[0].from_polygon and a.has_label_file
    assert a.pixel_boxes(80, 40) == pytest.approx(np.array([[20, 10, 60, 30]]))
    assert b.boxes == [] and not b.has_label_file and b.pixel_boxes(10, 10).shape == (0, 4)
    assert [s.name for s in ds.samples("val")] == ["b"]  # alias val == valid
    with pytest.raises(FileNotFoundError):
        list(ds.samples("test"))


def test_reads_cvat_export_without_splits(tmp_path):
    (tmp_path / "obj.names").write_text("wada\n")
    write_img(tmp_path / "obj_train_data" / "P1_a.jpg", np.zeros((8, 8, 3), np.uint8))
    (tmp_path / "obj_train_data" / "P1_a.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    write_img(tmp_path / "__MACOSX" / "P1_a.jpg", np.zeros((8, 8, 3), np.uint8))  # śmieci z archiwum
    ds = YoloDataset(tmp_path)
    assert not ds.is_split and ds.splits == [UNSPLIT]
    s = list(ds.samples())
    assert len(s) == 1 and s[0].split == UNSPLIT and len(s[0].boxes) == 1


def test_missing_dataset(tmp_path):
    with pytest.raises(FileNotFoundError):
        YoloDataset(tmp_path / "brak")
    with pytest.raises(FileNotFoundError):
        YoloDataset(tmp_path)  # brak data.yaml / obj.names


def test_writer_copies_files_writes_arrays_and_yaml(tmp_path):
    src = tmp_path / "x.png"
    write_img(src, np.zeros((5, 5, 3), np.uint8))
    out = tmp_path / "out"
    w = DatasetWriter(out)
    p1 = w.add("train", "kopia", src, [LabelBox(0, 0.5, 0.5, 0.2, 0.2)])
    p2 = w.add("valid", "nowy", np.full((6, 6, 3), 9, np.uint8), [])
    assert p1 == out / "train" / "images" / "kopia.png" and p1.read_bytes() == src.read_bytes()
    assert p2 == out / "valid" / "images" / "nowy.jpg" and p2.is_file()
    assert (out / "valid" / "labels" / "nowy.txt").read_text() == ""
    w.finish(["wada"], "test")
    ds = YoloDataset(out)
    assert ds.names == ["wada"] and [len(s.boxes) for s in ds.samples()] == [1, 0]
    assert w.counts["obrazy:train"] == 1 and w.counts["ramki:train"] == 1
    assert yolo_io.read_names(out) == ["wada"]


def test_writer_overwrite_guard(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "stary.txt").write_text("x")
    with pytest.raises(FileExistsError):
        DatasetWriter(out)
    DatasetWriter(out, overwrite=True)
    assert not (out / "stary.txt").exists()
