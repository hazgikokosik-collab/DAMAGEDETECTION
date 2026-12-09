from __future__ import annotations

import numpy as np
import pytest

from conftest import FakeBackend, write_img
from paintdefect.data import yolo_io
from paintdefect.data.yolo_io import LabelBox
from paintdefect.evaluation import evaluate, load_split
from paintdefect.inference.detector import Detector


def test_evaluate_end_to_end_with_fake_model(tmp_path):
    ds = tmp_path / "ds"
    (ds / "data.yaml").parent.mkdir(parents=True)
    (ds / "data.yaml").write_text("names: ['wada']\n")
    # obraz z wadą (jasny prostokąt), obraz bez wady
    img = np.zeros((200, 300, 3), np.uint8)
    img[50:80, 100:200] = 255
    write_img(ds / "test" / "images" / "a.png", img)
    yolo_io.write_labels(ds / "test" / "labels" / "a.txt",
                         [LabelBox.from_xyxy_norm(0, 100 / 300, 50 / 200, 200 / 300, 80 / 200)])
    write_img(ds / "test" / "images" / "b.png", np.zeros((200, 300, 3), np.uint8))
    items = load_split(ds, "test")
    assert len(items) == 2 and items[0].gt.shape == (1, 4)
    det = Detector(FakeBackend(), imgsz=1280, conf_threshold=0.5)
    for mode in ("fast", "tiled"):
        for it in items:
            it.candidates = None
        rep = evaluate(det, items, mode, thresholds=[0.1, 0.5, 0.95])
        assert rep["prog_z_configu"]["recall"] == 1.0
        assert rep["prog_z_configu"]["image_false_alarm_rate"] == 0.0
        assert rep["najwyzszy_prog_spelniajacy_cel"]["threshold"] == pytest.approx(0.5)
