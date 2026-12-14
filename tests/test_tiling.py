from __future__ import annotations

import numpy as np
import pytest

from paintdefect.inference.tiling import (
    RawDetection,
    cut_sides,
    merge_detections,
    tile_grid,
    tile_starts,
)


@pytest.mark.parametrize("length,tile,overlap", [
    (4032, 1280, 0.2), (3040, 1280, 0.2), (1280, 1280, 0.2), (1000, 1280, 0.2), (1281, 1280, 0.2),
    (5000, 1000, 0.0), (2560, 1280, 0.5),
])
def test_tile_starts_cover_and_overlap(length, tile, overlap):
    s = tile_starts(length, tile, overlap)
    assert s[0] == 0
    assert min(s[-1] + tile, length) == length  # ostatni kafelek dochodzi do krawędzi
    covered = np.zeros(length, bool)
    for x in s:
        covered[x:x + tile] = True
    assert covered.all()
    for a, b in zip(s, s[1:]):
        assert b > a
        assert (a + tile) - b >= int(overlap * tile) - 1  # zakładka co najmniej zadana


def test_tile_grid_covers_whole_image_including_edges():
    w, h = 4032, 3040
    grid = tile_grid(w, h, 1280, 0.2)
    cover = np.zeros((h, w), bool)
    for x0, y0, x1, y1 in grid:
        assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h
        assert x1 - x0 == 1280 and y1 - y0 == 1280
        cover[y0:y1, x0:x1] = True
    assert cover.all()
    assert any(t[2] == w for t in grid) and any(t[3] == h for t in grid)


def test_small_image_single_tile():
    assert tile_grid(800, 600, 1280, 0.2) == [(0, 0, 800, 600)]


def test_invalid_params():
    with pytest.raises(ValueError):
        tile_starts(100, 0, 0.2)
    with pytest.raises(ValueError):
        tile_starts(100, 10, 1.0)


def test_cut_sides_ignores_image_border():
    assert cut_sides((0, 0, 100, 100), (0, 0, 1280, 1280), 4032, 3040, 8) == {}
    c = cut_sides((1200, 10, 1278, 50), (0, 0, 1280, 1280), 4032, 3040, 8)
    assert c == {"right": 1280.0}
    c2 = cut_sides((1030, 10, 1200, 50), (1024, 0, 2304, 1280), 4032, 3040, 8)
    assert c2 == {"left": 1024.0}


def _tile_det(box, tile, conf=0.8, w=4032, h=3040):
    return RawDetection(*box, conf=conf, source="tile", cut=cut_sides(box, tile, w, h, 8))


def test_long_scratch_fragments_fused_across_seams():
    # Rysa pozioma y=500..540 od x=300 do x=3500, przechodzi przez 3 kafelki w rzędzie.
    grid = [t for t in tile_grid(4032, 3040, 1280, 0.2) if t[1] == 0]
    dets = []
    for t in grid:
        x0, _, x1, _ = t
        a, b = max(300, x0), min(3500, x1)
        if b > a:
            dets.append(_tile_det((a, 500, b, 540), t))
    assert len(dets) >= 3
    merged = merge_detections(dets)
    assert len(merged) == 1
    m = merged[0]
    assert (m.x1, m.x2) == (300, 3500)


def test_diagonal_scratch_fragments_fused():
    t1, t2 = (0, 0, 1280, 1280), (1024, 0, 2304, 1280)
    a = _tile_det((300, 100, 1280, 600), t1)  # ucięta z prawej
    b = _tile_det((1024, 500, 2000, 1000), t2)  # ucięta z lewej, przecina się z a w strefie zakładki
    merged = merge_detections([a, b])
    assert len(merged) == 1 and merged[0].box == (300, 100, 2000, 1000)


def test_fragment_inside_full_pass_box_fused_and_duplicates_suppressed():
    full = RawDetection(100, 100, 3000, 400, conf=0.6, source="full")
    frag = RawDetection(1200, 150, 1900, 350, conf=0.9, source="tile")
    dup = RawDetection(1205, 152, 1902, 352, conf=0.7, source="tile")
    merged = merge_detections([full, frag, dup])
    assert len(merged) == 1
    assert merged[0].box == (100, 100, 3000, 400)
    assert merged[0].conf == pytest.approx(0.9)


def test_separate_defects_not_fused():
    t1, t2 = (0, 0, 1280, 1280), (1024, 0, 2304, 1280)
    a = _tile_det((100, 100, 200, 200), t1)
    b = _tile_det((1500, 100, 1600, 200), t2)
    # ucięte, ale się nie przecinają -> osobne
    c = _tile_det((1200, 800, 1280, 850), t1)
    d = _tile_det((1024, 1000, 1100, 1100), t2)
    merged = merge_detections([a, b, c, d])
    assert len(merged) == 4


def test_same_side_cut_boxes_not_seam_fused():
    # dwie różne wady ucięte tą samą krawędzią i lekko się stykające -> nie są fragmentami tej samej rysy
    t1 = (0, 0, 1280, 1280)
    a = _tile_det((1100, 100, 1280, 200), t1)
    b = _tile_det((1150, 199, 1280, 300), t1)
    assert len(merge_detections([a, b])) == 2
