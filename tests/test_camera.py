from __future__ import annotations

import time

import numpy as np

from conftest import write_img
from paintdefect.camera import Camera, NoneSource, VideoSource, gstreamer_csi_pipeline, make_source
from paintdefect.config import CameraConfig


def test_gstreamer_pipeline_string():
    p = gstreamer_csi_pipeline(1, 4032, 3040, 15, 2)
    assert p.startswith("nvarguscamerasrc sensor-id=1")
    assert "width=(int)4032" in p and "framerate=(fraction)15/1" in p and "flip-method=2" in p
    assert "appsink drop=true max-buffers=1" in p


def test_video_folder_source_and_latest_frame(tmp_path):
    for i in range(3):
        write_img(tmp_path / f"{i}.png", np.full((20, 30, 3), i * 50, np.uint8))
    cam = Camera(VideoSource(str(tmp_path), fps=50, loop=True), open_timeout_s=2)
    assert cam.start()
    try:
        f1, id1, _ = cam.latest()
        assert f1.shape == (20, 30, 3)
        time.sleep(0.15)
        _, id2, _ = cam.latest()
        assert id2 > id1  # wątek ciągle pobiera nowe klatki (tylko najnowsza jest trzymana)
        assert cam.status()["dostepna"]
    finally:
        cam.stop()


def test_missing_camera_gives_error_not_exception(tmp_path):
    cam = Camera(VideoSource(str(tmp_path / "nie_ma"), fps=10))
    assert cam.start() is False
    assert "nie istnieje" in cam.error and not cam.available


def test_none_source():
    cam = Camera(NoneSource())
    assert cam.start() is False and not cam.available and cam.error is None


def test_make_source_kinds(tmp_path):
    cfg = CameraConfig(source="usb")
    assert make_source(cfg).name == "usb"
    cfg.source = "video"
    cfg.video.path = "x"
    src = make_source(cfg, tmp_path)
    assert str(src.path) == str(tmp_path / "x")
    cfg.source = "none"
    assert make_source(cfg).name == "none"
