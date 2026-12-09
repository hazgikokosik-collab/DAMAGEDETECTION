"""Zapis wyników oceny (tryb "Zatrzymaj i oceń" i wgrane zdjęcia).

Dla każdej oceny zapisywane są:
    results/RRRR-MM-DD/<id>_oryginal.<ext> - oryginał w pełnej rozdzielczości: wgrany plik bajt w bajt
                                             (jego format, z EXIF), klatka z kamery jako jpg|png (config)
    results/RRRR-MM-DD/<id>_ramki.jpg      - obraz z ramkami i decyzją
    results/RRRR-MM-DD/<id>.json           - ramki, pewności, decyzja, próg, model (plik + sha256 + wersja),
                                             znacznik czasu, tryb, ID części
oraz dopisywany jest wiersz do ``results/log.csv``.
Klatki z podglądu na żywo NIE są zapisywane.
"""

from __future__ import annotations

import csv
import json
import os
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

CSV_FIELDS = [
    "id", "czas", "tryb", "zrodlo", "id_czesci", "decyzja", "liczba_wad", "maks_pewnosc", "prog",
    "model_plik", "model_sha256", "model_wersja", "szerokosc", "wysokosc", "czas_oceny_ms",
    "plik_oryginal", "plik_ramki", "plik_json", "nazwa_wgranego_pliku",
]


# sygnatury formatów obrazów -> rozszerzenie (wgrany plik zapisujemy bajt w bajt, z właściwym rozszerzeniem)
_MAGIC = [
    (b"\xff\xd8\xff", "jpg"), (b"\x89PNG\r\n\x1a\n", "png"), (b"BM", "bmp"),
    (b"II*\x00", "tif"), (b"MM\x00*", "tif"),
]


def image_file_ext(data: bytes) -> Optional[str]:
    """Rozszerzenie pliku obrazu rozpoznane po pierwszych bajtach; None, gdy format nieznany."""
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    for magic, ext in _MAGIC:
        if data.startswith(magic):
            return ext
    return None


def sanitize_part_id(part_id: str, max_len: int = 64) -> str:
    """ID części do nazw plików: tylko litery, cyfry, '-', '_' i '.'."""
    s = re.sub(r"[^0-9A-Za-z._-]+", "_", (part_id or "").strip())
    s = s.strip("._")
    return s[:max_len]


@dataclass
class InspectionRecord:
    detections: List[dict]
    threshold: float
    mode: str  # "zatrzymaj_i_ocen" | "wgrane_zdjecie"
    source: str  # "kamera" | "wgrane"
    part_id: str
    model: Dict[str, object]
    width: int
    height: int
    inference_ms: float = 0.0
    upload_name: str = ""
    timestamp: datetime = field(default_factory=datetime.now)

    @property
    def is_defect(self) -> bool:
        return len(self.detections) > 0


class ResultStore:
    def __init__(self, results_dir: Path, csv_name: str = "log.csv", jpeg_quality: int = 95,
                 original_format: str = "jpg"):
        self.root = Path(results_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.root / csv_name
        self.jpeg_quality = int(jpeg_quality)
        self.original_format = original_format.lower().lstrip(".")
        if self.original_format not in ("jpg", "png"):
            raise ValueError("original_format musi być jpg albo png")
        self._lock = threading.Lock()

    def _new_id(self, ts: datetime, part: str) -> str:
        base = ts.strftime("%Y%m%d_%H%M%S_%f")[:-3]
        return f"{base}_{part}" if part else base

    def _write_image(self, path: Path, img: np.ndarray) -> None:
        import cv2

        params = [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality] if path.suffix == ".jpg" else []
        ok, buf = cv2.imencode(path.suffix, img, params)
        if not ok:
            raise RuntimeError(f"Nie udało się zakodować {path.name}")
        self._write_bytes(path, buf.tobytes())

    def _write_bytes(self, path: Path, data: bytes) -> None:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)

    def save(self, original: np.ndarray, annotated: np.ndarray, rec: InspectionRecord,
             original_file: Optional[bytes] = None) -> dict:
        """Zapisuje pliki i wiersz CSV. Zwraca słownik JSON zapisany na dysku (z polami ścieżek).

        ``original_file``: bajty wgranego pliku - zapisywane bez zmian, jeśli format jest rozpoznany;
        inaczej (i dla klatek z kamery) oryginał jest kodowany z ``original`` w ``original_format``."""
        file_ext = image_file_ext(original_file) if original_file else None
        with self._lock:
            part = sanitize_part_id(rec.part_id)
            rid = self._new_id(rec.timestamp, part)
            day_dir = self.root / rec.timestamp.strftime("%Y-%m-%d")
            day_dir.mkdir(parents=True, exist_ok=True)
            # unikalność przy kilku ocenach w tej samej milisekundzie
            n = 1
            while (day_dir / f"{rid}.json").exists():
                n += 1
                rid = f"{self._new_id(rec.timestamp, part)}-{n}"
            p_orig = day_dir / f"{rid}_oryginal.{file_ext or self.original_format}"
            p_ann = day_dir / f"{rid}_ramki.jpg"
            p_json = day_dir / f"{rid}.json"
            if file_ext:
                self._write_bytes(p_orig, original_file)
            else:
                self._write_image(p_orig, original)
            self._write_image(p_ann, annotated)
            rel = lambda p: p.relative_to(self.root).as_posix()  # noqa: E731
            max_conf = max((float(d["conf"]) for d in rec.detections), default=0.0)
            data = {
                "id": rid,
                "czas": rec.timestamp.isoformat(timespec="milliseconds"),
                "tryb": rec.mode,
                "zrodlo": rec.source,
                "id_czesci": rec.part_id,
                "decyzja": "wada" if rec.is_defect else "brak_wady",
                "liczba_wad": len(rec.detections),
                "maks_pewnosc": round(max_conf, 4),
                "prog": rec.threshold,
                "model": rec.model,
                "obraz": {"szerokosc": rec.width, "wysokosc": rec.height},
                "czas_oceny_ms": round(rec.inference_ms, 1),
                "nazwa_wgranego_pliku": rec.upload_name,
                "wykrycia": rec.detections,
                "pliki": {"oryginal": rel(p_orig), "ramki": rel(p_ann), "json": rel(p_json)},
            }
            tmp = p_json.with_name(p_json.name + ".tmp")
            tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, p_json)
            self._append_csv(data)
            return data

    def _append_csv(self, data: dict) -> None:
        new = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
        row = {
            "id": data["id"], "czas": data["czas"], "tryb": data["tryb"], "zrodlo": data["zrodlo"],
            "id_czesci": data["id_czesci"], "decyzja": data["decyzja"], "liczba_wad": data["liczba_wad"],
            "maks_pewnosc": data["maks_pewnosc"], "prog": data["prog"],
            "model_plik": data["model"].get("plik", ""), "model_sha256": data["model"].get("sha256", ""),
            "model_wersja": data["model"].get("wersja", ""),
            "szerokosc": data["obraz"]["szerokosc"], "wysokosc": data["obraz"]["wysokosc"],
            "czas_oceny_ms": data["czas_oceny_ms"], "plik_oryginal": data["pliki"]["oryginal"],
            "plik_ramki": data["pliki"]["ramki"], "plik_json": data["pliki"]["json"],
            "nazwa_wgranego_pliku": data["nazwa_wgranego_pliku"],
        }
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)

    def recent(self, limit: int = 20) -> List[dict]:
        """Ostatnie wpisy z logu CSV (najnowsze pierwsze)."""
        if not self.csv_path.exists():
            return []
        with self._lock, open(self.csv_path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        return list(reversed(rows[-limit:]))

    def load(self, result_id: str) -> Optional[dict]:
        if not re.fullmatch(r"[0-9A-Za-z._-]+", result_id or ""):
            return None
        date_part = result_id[:8]
        try:
            day = datetime.strptime(date_part, "%Y%m%d").strftime("%Y-%m-%d")
        except ValueError:
            return None
        p = self.root / day / f"{result_id}.json"
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))
