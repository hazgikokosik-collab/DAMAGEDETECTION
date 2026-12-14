"""Format i wymiary pliku obrazu odczytane z NAGŁÓWKA - bez dekodowania pikseli.

Służy do odrzucenia za dużego zdjęcia zaraz po wgraniu (zanim zajmie setki MB RAM i czas GPU) oraz do
nadania właściwego rozszerzenia oryginałowi zapisywanemu bajt w bajt. Czysty Python, bez Pillow.
Obsługiwane: JPEG (także progresywny), PNG, BMP, TIFF, WEBP. Wymiary są takie, jak w pliku - bez obrotu
z EXIF; do liczenia kafelków to bez znaczenia (siatka 4x3 i 3x4 ma tyle samo kafelków).
"""

from __future__ import annotations

import struct
from typing import Optional, Tuple

_MAGIC = [
    (b"\xff\xd8\xff", "jpg"), (b"\x89PNG\r\n\x1a\n", "png"), (b"BM", "bmp"),
    (b"II*\x00", "tif"), (b"MM\x00*", "tif"),
]
# znaczniki SOFn JPEG (ramka z wymiarami); C4 = DHT, C8 = JPG, CC = DAC to nie SOF
_JPEG_SOF = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}


def image_format(data: bytes) -> Optional[str]:
    """Rozszerzenie pliku obrazu rozpoznane po pierwszych bajtach; None, gdy format nieznany."""
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    for magic, ext in _MAGIC:
        if data.startswith(magic):
            return ext
    return None


def image_size(data: bytes) -> Optional[Tuple[int, int]]:
    """(szerokość, wysokość) z nagłówka albo None, gdy format nieznany lub nagłówek uszkodzony."""
    fmt = image_format(data)
    try:
        if fmt == "png":
            return _positive(struct.unpack(">II", data[16:24]))
        if fmt == "jpg":
            return _jpeg_size(data)
        if fmt == "bmp":
            w, h = struct.unpack("<ii", data[18:26])
            return _positive((w, abs(h)))  # ujemna wysokość = obraz zapisany od góry
        if fmt == "tif":
            return _tiff_size(data)
        if fmt == "webp":
            return _webp_size(data)
    except (struct.error, IndexError, ValueError):
        return None
    return None


def _positive(wh) -> Optional[Tuple[int, int]]:
    w, h = int(wh[0]), int(wh[1])
    return (w, h) if w > 0 and h > 0 else None


def _jpeg_size(d: bytes) -> Optional[Tuple[int, int]]:
    i = 2
    while i + 4 <= len(d):
        if d[i] != 0xFF:
            return None
        marker = d[i + 1]
        if marker == 0xFF:  # bajty wypełnienia
            i += 1
            continue
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:  # znaczniki bez długości
            i += 2
            continue
        seg_len = struct.unpack(">H", d[i + 2:i + 4])[0]
        if marker in _JPEG_SOF:
            h, w = struct.unpack(">HH", d[i + 5:i + 9])
            return _positive((w, h))
        if marker == 0xDA:  # początek danych obrazu bez SOF - plik uszkodzony
            return None
        i += 2 + seg_len
    return None


def _tiff_size(d: bytes) -> Optional[Tuple[int, int]]:
    end = "<" if d[:2] == b"II" else ">"
    ifd = struct.unpack(end + "I", d[4:8])[0]
    n = struct.unpack(end + "H", d[ifd:ifd + 2])[0]
    found = {}
    for k in range(n):
        e = ifd + 2 + 12 * k
        tag, typ = struct.unpack(end + "HH", d[e:e + 4])
        if tag in (256, 257):  # ImageWidth, ImageLength (SHORT albo LONG)
            fmt = end + ("H" if typ == 3 else "I")
            found[tag] = struct.unpack(fmt, d[e + 8:e + 8 + struct.calcsize(fmt)])[0]
    if 256 in found and 257 in found:
        return _positive((found[256], found[257]))
    return None


def _webp_size(d: bytes) -> Optional[Tuple[int, int]]:
    chunk = d[12:16]
    if chunk == b"VP8X":
        w = int.from_bytes(d[24:27], "little") + 1
        h = int.from_bytes(d[27:30], "little") + 1
        return _positive((w, h))
    if chunk == b"VP8L":
        b = int.from_bytes(d[21:25], "little")
        return _positive(((b & 0x3FFF) + 1, ((b >> 14) & 0x3FFF) + 1))
    if chunk == b"VP8 ":
        w, h = struct.unpack("<HH", d[26:30])
        return _positive((w & 0x3FFF, h & 0x3FFF))
    return None
