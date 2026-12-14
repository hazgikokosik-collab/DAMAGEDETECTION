from __future__ import annotations

import numpy as np
import pytest

from conftest import write_img
from paintdefect.data import yolo_io
from paintdefect.data.split_by_part import assign_groups, group_images, part_id_from_name, split_dataset


def make_cvat(root, n_parts=12, shots=(3, 5)):
    """Eksport CVAT YOLO 1.1: obj_train_data/*.jpg + *.txt, obj.names."""
    (root / "obj_train_data").mkdir(parents=True)
    (root / "obj.names").write_text("wada\n")
    rng = np.random.default_rng(0)
    for p in range(n_parts):
        for s in range(int(rng.integers(*shots))):
            name = f"P{p:03d}_ujecie{s}"
            write_img(root / "obj_train_data" / f"{name}.jpg", np.zeros((16, 16, 3), np.uint8))
            if s % 2 == 0:
                (root / "obj_train_data" / f"{name}.txt").write_text("0 0.5 0.5 0.2 0.2\n")


def test_part_id_regex():
    assert part_id_from_name("P017_ujecie3.jpg", r"^(?P<part>[^_]+)_") == "P017"
    assert part_id_from_name("abc.jpg", r"^(?P<part>[^_]+)_") is None
    with pytest.raises(ValueError):
        part_id_from_name("P1_x.jpg", r"^([^_]+)_")


def test_unmatched_files_error(tmp_path):
    from pathlib import Path

    with pytest.raises(ValueError):
        group_images([Path("bezkreski.jpg")], r"^(?P<part>[^_]+)_")
    g = group_images([Path("bez.jpg")], r"^(?P<part>[^_]+)_", unmatched="own")
    assert list(g) == ["__bez"]


def test_assign_groups_ratios_and_all_splits():
    from pathlib import Path

    groups = {f"P{i}": [Path(f"P{i}_{j}.jpg") for j in range(4)] for i in range(20)}
    a = assign_groups(groups, (0.7, 0.15, 0.15), seed=1)
    counts = {s: sum(len(groups[p]) for p, ss in a.items() if ss == s) for s in ("train", "valid", "test")}
    assert set(a) == set(groups)
    assert all(counts[s] > 0 for s in counts)
    assert abs(counts["train"] - 56) <= 8
    assert assign_groups(groups, (0.7, 0.15, 0.15), seed=1) == a  # powtarzalność


def test_split_dataset_no_part_leakage(tmp_path):
    src = tmp_path / "cvat"
    make_cvat(src)
    out = tmp_path / "out"
    rep = split_dataset(src, out, seed=3)
    parts = {}
    for s in ("train", "valid", "test"):
        imgs = yolo_io.list_images(out / s / "images")
        assert imgs, f"pusty podział {s}"
        parts[s] = {p.name.split("_")[0] for p in imgs}
        for p in imgs:
            assert (out / s / "labels" / (p.stem + ".txt")).exists()
    assert not (parts["train"] & parts["valid"])
    assert not (parts["train"] & parts["test"])
    assert not (parts["valid"] & parts["test"])
    assert yolo_io.read_names(out) == ["wada"]
    assert sorted(sum(rep["czesci"].values(), [])) == sorted(set().union(*parts.values()))
    with pytest.raises(FileExistsError):
        split_dataset(src, out)
