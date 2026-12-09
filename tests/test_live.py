from __future__ import annotations

import threading

import cv2
import numpy as np
import pytest

from conftest import FakeBackend
from paintdefect.config import LiveConfig
from paintdefect.inference.detector import Detector
from paintdefect.live import LivePreview


def frame(defect=True, h=3040, w=4032):
    img = np.zeros((h, w, 3), np.uint8)
    if defect:
        img[1000:1100, 1000:2000] = 255
    return img


def decode(jpeg):
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)


def test_defect_drawn_on_downscaled_stream():
    be = FakeBackend()
    pv = LivePreview(Detector(be, imgsz=640, conf_threshold=0.5), LiveConfig(stream_max_width=800))
    jpeg, st = pv.render(frame())
    assert st["stan"] == "podglad" and st["wada"] is True and st["liczba"] == 1
    assert decode(jpeg).shape[1] == 800
    assert max(be.calls[0][0][:2]) == 640  # tryb szybki: jeden przebieg na pomniejszonej klatce
    _, st2 = pv.render(frame(defect=False))
    assert st2["wada"] is False and st2["liczba"] == 0


def test_no_model_and_disabled_detection():
    jpeg, st = LivePreview(None, LiveConfig()).render(frame())
    assert st["stan"] == "brak_modelu" and decode(jpeg) is not None
    be = FakeBackend()
    _, st = LivePreview(Detector(be), LiveConfig(enabled=False)).render(frame())
    assert st["stan"] == "podglad_bez_detekcji" and not be.calls


def test_inspection_in_progress_skips_detection():
    be = FakeBackend()
    _, st = LivePreview(Detector(be), LiveConfig(), busy=lambda: True).render(frame())
    assert st["stan"] == "ocena_w_toku" and not be.calls and st["wada"] is False


def test_gpu_taken_by_other_detection_skips_frame():
    gate, entered = threading.Event(), threading.Event()

    def slow(img, imgsz):
        entered.set()
        gate.wait(5)
        return []

    det = Detector(FakeBackend(slow), imgsz=64)
    t = threading.Thread(target=det.detect, args=(np.zeros((10, 10, 3), np.uint8),))
    t.start()
    try:
        assert entered.wait(5)
        _, st = LivePreview(det, LiveConfig()).render(frame())
        assert st["stan"] == "ocena_w_toku"
    finally:
        gate.set()
        t.join(5)


def test_detector_error_does_not_stop_preview():
    def boom(img, imgsz):
        raise RuntimeError("awaria")

    jpeg, st = LivePreview(Detector(FakeBackend(boom)), LiveConfig()).render(frame())
    assert st["stan"].startswith("blad_detekcji") and "awaria" in st["stan"] and decode(jpeg) is not None


def test_fps_smoothing_with_fake_clock():
    t = iter([0.0, 0.1, 0.2, 0.25])
    pv = LivePreview(None, LiveConfig(), clock=lambda: next(t))
    fps = [pv.render(frame(defect=False, h=100, w=100))[1]["fps"] for _ in range(4)]
    assert fps[0] == 0.0 and fps[1] == pytest.approx(10.0) and fps[2] == pytest.approx(10.0)
    assert fps[3] == pytest.approx(0.8 * 10 + 0.2 * 20)
