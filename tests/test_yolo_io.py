from __future__ import annotations

import pytest

from paintdefect.boxes import iou_matrix, nms
from paintdefect.data.yolo_io import label_path_for, parse_label_line, read_names, roboflow_original_stem


def test_bbox_line_passthrough():
    b = parse_label_line("2 0.5 0.5 0.2 0.4")
    assert b.cls == 2 and not b.from_polygon
    assert b.cx == pytest.approx(0.5) and b.w == pytest.approx(0.2) and b.h == pytest.approx(0.4)


def test_polygon_line_to_bbox():
    # trójkąt: x w [0.1, 0.5], y w [0.2, 0.6]
    b = parse_label_line("1 0.1 0.2 0.5 0.3 0.3 0.6")
    assert b.from_polygon
    x1, y1, x2, y2 = b.xyxy_norm()
    assert (x1, y1, x2, y2) == pytest.approx((0.1, 0.2, 0.5, 0.6))


def test_polygon_clipped_to_image():
    b = parse_label_line("0 -0.1 0.2 0.5 0.2 0.5 1.2 -0.1 1.2")
    assert b.xyxy_norm() == pytest.approx((0.0, 0.2, 0.5, 1.0))


def test_bad_lines():
    assert parse_label_line("") is None
    assert parse_label_line("   # komentarz") is None
    with pytest.raises(ValueError):
        parse_label_line("0 0.1 0.2 0.3")  # za mało wartości
    with pytest.raises(ValueError):
        parse_label_line("0 0.1 0.2 0.3 0.4 0.5 0.6 0.7")  # nieparzysta liczba współrzędnych poligonu
    with pytest.raises(ValueError):
        parse_label_line("0 0.5 0.5 0 0.1")  # zerowa szerokość


def test_read_names_list_dict_and_objnames(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "data.yaml").write_text("names: ['dirt', 'runs']\n")
    assert read_names(tmp_path / "a") == ["dirt", "runs"]
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "data.yaml").write_text("names:\n  1: runs\n  0: dirt\n")
    assert read_names(tmp_path / "b") == ["dirt", "runs"]
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / "obj.names").write_text("wada\n")
    assert read_names(tmp_path / "c") == ["wada"]


def test_label_path_and_roboflow_stem(tmp_path):
    p = tmp_path / "train" / "images" / "x.jpg"
    assert label_path_for(p) == tmp_path / "train" / "labels" / "x.txt"
    q = tmp_path / "obj_train_data" / "y.png"
    assert label_path_for(q) == tmp_path / "obj_train_data" / "y.txt"
    assert roboflow_original_stem("DSC_0044_JPG.rf.7b9e176dfdab84fdb926b758747e79f8") == "DSC_0044"
    assert roboflow_original_stem("P01_a") == "P01_a"


def test_iou_and_nms():
    a = [[0, 0, 10, 10]]
    b = [[5, 0, 15, 10], [20, 20, 30, 30]]
    m = iou_matrix(a, b)
    assert m[0, 0] == pytest.approx(50 / 150)
    assert m[0, 1] == 0
    keep = nms([[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60]], [0.5, 0.9, 0.3], 0.5)
    assert keep == [1, 2]
