from __future__ import annotations

import pytest
import yaml

from conftest import ROOT
from paintdefect.config import load_app_config
from paintdefect.training import combine_datasets, load_train_config, train_kwargs


def test_default_app_config_loads():
    cfg = load_app_config()
    assert cfg.camera.source == "csi"
    assert cfg.tiling.tile_size == 1280 and cfg.tiling.overlap == pytest.approx(0.2)
    assert 0 < cfg.model.conf_threshold < 0.5
    assert cfg.resolve("weights/x").is_absolute()


def test_overrides_and_validation(tmp_path):
    cfg = load_app_config(overrides={"camera.source": "video", "model.conf_threshold": 0.05})
    assert cfg.camera.source == "video" and cfg.model.conf_threshold == 0.05
    with pytest.raises(ValueError):
        load_app_config(overrides={"camera.source": "kamera"})
    with pytest.raises(ValueError):
        load_app_config(overrides={"model.conf_thresold": 0.05})  # literówka


def _ds(root, names):
    for s in ("train", "valid", "test"):
        (root / s / "images").mkdir(parents=True)
    (root / "data.yaml").write_text(f"train: train/images\nval: valid/images\ntest: test/images\nnames: {names}\n")


def test_combine_datasets(tmp_path):
    _ds(tmp_path / "a", ["wada"])
    _ds(tmp_path / "b", ["wada"])
    out = combine_datasets([tmp_path / "a", tmp_path / "b"], tmp_path / "comb.yaml")
    data = yaml.safe_load(out.read_text())
    assert data["names"] == ["wada"] and len(data["train"]) == 2 and len(data["test"]) == 2
    assert all(p.startswith(str(tmp_path)) for p in data["val"])
    _ds(tmp_path / "c", ["scratch"])
    with pytest.raises(ValueError):
        combine_datasets([tmp_path / "a", tmp_path / "c"], tmp_path / "x.yaml")


def test_train_config_and_kwargs():
    cfg = load_train_config(ROOT / "configs" / "train.yaml")
    assert cfg["model"] == "yolo11s.pt" and cfg["imgsz"] == 1280
    assert cfg["flipud"] > 0 and cfg["fliplr"] > 0 and cfg["hsv_h"] >= 0.3
    kw = train_kwargs(cfg, {"epochs": 3, "batch": None, "data": "d.yaml"})
    assert "model" not in kw and kw["epochs"] == 3 and kw["batch"] == cfg["batch"] and kw["data"] == "d.yaml"
