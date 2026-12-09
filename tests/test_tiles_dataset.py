from __future__ import annotations

import random
from collections import Counter

import numpy as np
import pytest

from conftest import write_img
from paintdefect.data import yolo_io
from paintdefect.data.augment import recolor
from paintdefect.data.tiles import TileParams, clip_boxes_to_tile, make_tiled_dataset, tile_image
from paintdefect.data.yolo_io import LabelBox


def test_clip_keeps_mostly_inside_box():
    out, dropped = clip_boxes_to_tile([(0, 100, 100, 200, 200)], (0, 0, 1280, 1280))
    assert out == [(0, 100, 100, 200, 200)] and dropped == 0


def test_clip_box_cut_by_tile_coordinates_relative():
    # ramka 1200..1400 x 100..200, kafelek zaczyna się na x=1024 -> cała w środku
    out, _ = clip_boxes_to_tile([(0, 1200, 100, 1400, 200)], (1024, 0, 2304, 1280))
    assert out == [(0, 176, 100, 376, 200)]


def test_clip_drops_small_remainder():
    # ramka 100x100, w kafelku zostaje skrawek 10x100 (10 % pola) -> pominięta
    out, dropped = clip_boxes_to_tile([(0, 1270, 500, 1370, 600)], (0, 0, 1280, 1280))
    assert out == [] and dropped == 1


def test_clip_keeps_long_thin_visible_part():
    # długa ukośna rysa: ramka 2000x1000, w kafelku zostaje 280x1000 (14 % pola) - ale długa i widoczna
    out, dropped = clip_boxes_to_tile([(0, 1000, 0, 3000, 1000)], (0, 0, 1280, 1280))
    assert out == [(0, 1000, 0, 1280, 1000)] and dropped == 0


def test_clip_drops_thin_sliver_of_wide_box():
    # skrawek 4 px szerokości z szerokiej ramki: długi bok 300, ale wzdłuż cięcia widać tylko 4 px -> pominięty
    out, dropped = clip_boxes_to_tile([(0, 1276, 100, 1600, 400)], (0, 0, 1280, 1280))
    assert out == [] and dropped == 1


def test_clip_ignores_boxes_outside_tile():
    out, dropped = clip_boxes_to_tile([(0, 2000, 2000, 2100, 2100)], (0, 0, 1280, 1280))
    assert out == [] and dropped == 0


def test_tile_image_labels_normalized_and_empty_fraction():
    img = np.zeros((3040, 4032, 3), np.uint8)
    boxes = [LabelBox.from_xyxy_norm(0, 100 / 4032, 100 / 3040, 300 / 4032, 200 / 3040)]
    stats = Counter()
    p = TileParams(empty_keep_frac=0.0)
    tiles = list(tile_image(img, boxes, p, random.Random(0), stats))
    assert len(tiles) == 1  # tylko kafelek z wadą (puste odrzucone)
    suffix, timg, labels = tiles[0]
    assert suffix == "__t0_0" and timg.shape == (1280, 1280, 3)
    assert labels[0].xyxy_norm() == pytest.approx((100 / 1280, 100 / 1280, 300 / 1280, 200 / 1280))
    all_tiles = list(tile_image(img, boxes, TileParams(empty_keep_frac=1.0), random.Random(0)))
    assert len(all_tiles) == 12  # 4 x 3 kafelki


def test_make_tiled_dataset(tmp_path):
    src = tmp_path / "src"
    img = np.zeros((1500, 2000, 3), np.uint8)
    img[700:760, 900:1500] = 255  # rysa na granicy kafelków
    write_img(src / "train" / "images" / "P1_a.jpg", img)
    yolo_io.write_labels(src / "train" / "labels" / "P1_a.txt",
                         [LabelBox.from_xyxy_norm(0, 900 / 2000, 700 / 1500, 1500 / 2000, 760 / 1500)])
    write_img(src / "valid" / "images" / "P2_a.jpg", img)
    yolo_io.write_labels(src / "valid" / "labels" / "P2_a.txt", [])
    (src / "data.yaml").write_text("names: ['wada']\n")
    out = tmp_path / "out"
    stats = make_tiled_dataset(src, out, TileParams(tile_size=1280, empty_keep_frac=0.0, recolor_copies=1))
    train = sorted(p.name for p in yolo_io.list_images(out / "train" / "images"))
    assert "P1_a.jpg" in train and "P1_a__kolor0.jpg" in train
    assert any("__t" in n for n in train)
    for n in train:
        lab = yolo_io.read_labels(out / "train" / "labels" / (n.rsplit(".", 1)[0] + ".txt"), strict=True)
        for b in lab:
            assert all(0 <= v <= 1 for v in b.xyxy_norm())
    assert [p.name for p in yolo_io.list_images(out / "valid" / "images")] == ["P2_a.jpg"]
    assert stats["train:kafelki"] > 0
    assert yolo_io.read_names(out) == ["wada"]


def test_recolor_keeps_shape_and_adds_color():
    gray = np.full((32, 32, 3), 120, np.uint8)
    out = recolor(gray, random.Random(1), hue=0, sat=0.8, value_gain=1.0)
    assert out.shape == gray.shape and out.dtype == np.uint8
    assert out[..., 2].mean() > out[..., 0].mean() + 30  # czerwony odcień (BGR)


def test_clip_long_horizontal_scratch_cut_vertically():
    # pozioma rysa 3000x20, kafelek ucina ją z prawej (widać 980 px) - zostaje
    out, _ = clip_boxes_to_tile([(0, 300, 500, 3300, 520)], (0, 0, 1280, 1280))
    assert out == [(0, 300, 500, 1280, 520)]
    # ta sama rysa ucięta też od góry tak, że widać tylko 4 z 20 px wysokości - pominięta
    out, dropped = clip_boxes_to_tile([(0, 300, 1276, 3300, 1296)], (0, 0, 1280, 1280))
    assert out == [] and dropped == 1
