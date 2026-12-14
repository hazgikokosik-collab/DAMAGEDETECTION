from __future__ import annotations

import cv2
import numpy as np
import pytest

from paintdefect.image_header import image_format, image_size


def encode(ext, w, h, params=()):
    img = np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(ext, img, list(params))
    assert ok
    return buf.tobytes()


@pytest.mark.parametrize("ext,fmt", [(".jpg", "jpg"), (".png", "png"), (".bmp", "bmp"), (".tif", "tif"),
                                     (".webp", "webp")])
@pytest.mark.parametrize("w,h", [(37, 23), (4032, 3040), (300, 1000)])
def test_size_from_header_matches_decoded(ext, fmt, w, h):
    data = encode(ext, w, h)
    assert image_format(data) == fmt
    assert image_size(data) == (w, h)
    dec = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    assert dec.shape[1::-1] == (w, h)


def test_progressive_and_lossless_variants():
    assert image_size(encode(".jpg", 640, 480, (cv2.IMWRITE_JPEG_PROGRESSIVE, 1))) == (640, 480)
    assert image_size(encode(".webp", 99, 51, (cv2.IMWRITE_WEBP_QUALITY, 101))) == (99, 51)  # VP8L


def test_jpeg_with_exif_segment_before_frame():
    pil = pytest.importorskip("PIL.Image")
    import io

    buf = io.BytesIO()
    ex = pil.Exif()
    ex[0x0112] = 6  # obrót 90° w EXIF - wymiary w pliku zostają (szer., wys.) jak zapisane
    pil.fromarray(np.zeros((200, 100, 3), np.uint8)).save(buf, "JPEG", exif=ex)
    assert image_size(buf.getvalue()) == (100, 200)


def test_unknown_or_broken_data():
    assert image_format(b"nie obraz") is None and image_size(b"nie obraz") is None
    assert image_size(b"") is None
    assert image_size(encode(".png", 10, 10)[:20]) is None  # ucięty nagłówek
    assert image_size(b"\xff\xd8\xff\xe0\x00") is None  # ucięty JPEG
