from __future__ import annotations

import numpy as np
import pytest

from conftest import FakeBackend, bright_boxes, write_img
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


def _jpeg_with_orientation(img, orientation: int) -> bytes:
    """JPEG z segmentem EXIF zawierającym tylko znacznik Orientation (jak zdjęcie z telefonu)."""
    import struct

    import cv2

    jpg = cv2.imencode(".jpg", img)[1].tobytes()
    tiff = b"II*\x00" + struct.pack("<IH", 8, 1) + struct.pack("<HHII", 0x0112, 3, 1, orientation) + b"\x00" * 4
    app1 = b"Exif\x00\x00" + tiff
    return jpg[:2] + b"\xff\xe1" + struct.pack(">H", len(app1) + 2) + app1 + jpg[2:]


def test_exif_rotated_photo_gt_and_predictions_in_same_frame(tmp_path):
    """Zdjęcie z obrotem w EXIF: ramki GT (oznaczone na obrazie, jaki widać) i wykrycia muszą być w tym samym
    układzie - inaczej poprawne wykrycie liczy się jako pominięta wada + fałszywy alarm."""
    import cv2

    stored = np.zeros((400, 200, 3), np.uint8)  # zapisane piksele: 200 szer. x 400 wys.
    stored[40:80, 20:60] = 255
    p = tmp_path / "ds" / "test" / "images" / "tel.jpg"
    p.parent.mkdir(parents=True)
    (tmp_path / "ds" / "data.yaml").write_text("names: ['wada']\n")
    p.write_bytes(_jpeg_with_orientation(stored, 6))  # 6 = obróć o 90° przy wyświetlaniu
    shown = cv2.imread(str(p))
    assert shown.shape[:2] == (200, 400)  # OpenCV stosuje EXIF: tak obraz widzi oznaczający i model
    x1, y1, x2, y2, _, _ = bright_boxes(shown)[0]
    h, w = shown.shape[:2]
    yolo_io.write_labels(tmp_path / "ds" / "test" / "labels" / "tel.txt",
                         [LabelBox.from_xyxy_norm(0, x1 / w, y1 / h, x2 / w, y2 / h)])
    items = load_split(tmp_path / "ds", "test")
    rep = evaluate(Detector(FakeBackend(), imgsz=640, conf_threshold=0.5), items, "fast", thresholds=[0.5])
    assert rep["prog_z_configu"]["recall"] == 1.0
    assert rep["prog_z_configu"]["fp_boxes"] == 0
