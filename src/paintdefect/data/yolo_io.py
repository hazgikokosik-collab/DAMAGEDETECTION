"""Odczyt i zapis zbiorów w formacie YOLO (Roboflow, CVAT, Ultralytics).

Ważne: eksport YOLO z Roboflow dla tego zbioru miesza w jednym pliku ramki (5 liczb w linii) i poligony
(klasa + pary x y). Ultralytics po wykryciu choć jednego poligonu traktuje cały plik jako segmentację
i psuje zwykłe ramki - dlatego zawsze zamieniamy poligony na ramki (min/max współrzędnych).
"""

from __future__ import annotations

import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import yaml

log = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLIT_ALIASES = {"train": "train", "valid": "valid", "val": "valid", "test": "test"}
SPLITS = ("train", "valid", "test")


@dataclass
class LabelBox:
    """Ramka w formacie YOLO: klasa + środek i rozmiar znormalizowane do [0, 1]."""

    cls: int
    cx: float
    cy: float
    w: float
    h: float
    from_polygon: bool = False

    def to_line(self) -> str:
        return f"{self.cls} {self.cx:.6f} {self.cy:.6f} {self.w:.6f} {self.h:.6f}"

    def xyxy_norm(self) -> tuple:
        return (self.cx - self.w / 2, self.cy - self.h / 2, self.cx + self.w / 2, self.cy + self.h / 2)

    @classmethod
    def from_xyxy_norm(cls, c: int, x1: float, y1: float, x2: float, y2: float, from_polygon=False):
        return cls(c, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, from_polygon)


def _clip01(v: float) -> float:
    return min(1.0, max(0.0, v))


def parse_label_line(line: str) -> Optional[LabelBox]:
    """Parsuje jedną linię pliku etykiet YOLO.

    * 5 wartości  -> ``klasa cx cy w h`` (ramka),
    * >5 wartości -> ``klasa x1 y1 x2 y2 ...`` (poligon) -> ramka obejmująca poligon,
    * pusta linia / komentarz -> None,
    * błędna linia -> ValueError.
    """
    s = line.strip()
    if not s or s.startswith("#"):
        return None
    parts = s.split()
    try:
        cls = int(float(parts[0]))
        vals = [float(v) for v in parts[1:]]
    except ValueError as e:
        raise ValueError(f"Nieczytelna linia etykiety: {line!r}") from e
    if len(vals) == 4:
        cx, cy, w, h = vals
        x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        from_poly = False
    elif len(vals) >= 6 and len(vals) % 2 == 0:
        xs = vals[0::2]
        ys = vals[1::2]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        from_poly = True
    else:
        raise ValueError(f"Linia etykiety ma {len(vals)} współrzędnych (oczekiwano 4 albo parzystej liczby >=6): "
                         f"{line!r}")
    x1, y1, x2, y2 = _clip01(x1), _clip01(y1), _clip01(x2), _clip01(y2)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Ramka o zerowym rozmiarze: {line!r}")
    return LabelBox.from_xyxy_norm(cls, x1, y1, x2, y2, from_poly)


def read_labels(path: Path, strict: bool = False) -> List[LabelBox]:
    """Czyta plik etykiet. Brak pliku = brak obiektów (obraz negatywny)."""
    boxes: List[LabelBox] = []
    if not path.exists():
        return boxes
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            b = parse_label_line(line)
        except ValueError as e:
            if strict:
                raise
            log.warning("%s:%d pomijam: %s", path, i, e)
            continue
        if b is not None:
            boxes.append(b)
    return boxes


def write_labels(path: Path, boxes: List[LabelBox]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(b.to_line() for b in boxes)
    path.write_text(text + ("\n" if text else ""), encoding="utf-8")


def read_names(dataset_dir: Path) -> List[str]:
    """Nazwy klas z ``data.yaml`` (lista albo słownik) albo z ``obj.names`` (CVAT YOLO 1.1)."""
    for fname in ("data.yaml", "data.yml", "dataset.yaml"):
        p = dataset_dir / fname
        if p.exists():
            data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            names = data.get("names")
            if isinstance(names, dict):
                return [str(names[k]) for k in sorted(names, key=lambda k: int(k))]
            if isinstance(names, list):
                return [str(n) for n in names]
            raise ValueError(f"{p}: brak listy 'names'")
    p = dataset_dir / "obj.names"
    if p.exists():
        return [n.strip() for n in p.read_text(encoding="utf-8").splitlines() if n.strip()]
    raise FileNotFoundError(f"Nie znaleziono data.yaml ani obj.names w {dataset_dir}")


def label_path_for(image_path: Path) -> Path:
    """Ścieżka pliku etykiet dla obrazu: ``.../images/x.jpg`` -> ``.../labels/x.txt``;
    jeśli obraz nie leży w folderze ``images`` - plik .txt obok obrazu (CVAT YOLO 1.1)."""
    parts = list(image_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    return image_path.with_suffix(".txt")


def list_images(folder: Path, recursive: bool = False) -> List[Path]:
    if not folder.exists():
        return []
    it = folder.rglob("*") if recursive else folder.iterdir()
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def find_splits(dataset_dir: Path) -> Dict[str, Path]:
    """Znajduje foldery podziałów: ``train|valid|val|test/images``. Zwraca {train|valid|test: folder}."""
    found: Dict[str, Path] = {}
    for d in sorted(dataset_dir.iterdir()) if dataset_dir.exists() else []:
        key = SPLIT_ALIASES.get(d.name.lower())
        if key and (d / "images").is_dir():
            found[key] = d
    return found


_ROBOFLOW_RE = re.compile(r"^(?P<orig>.+?)_(?:jpe?g|png|bmp|tiff?|webp)\.rf\.[0-9a-f]+$", re.IGNORECASE)


def roboflow_original_stem(stem: str) -> str:
    """``DSC_0044_JPG.rf.ab12...`` -> ``DSC_0044``. Inne nazwy zwraca bez zmian."""
    m = _ROBOFLOW_RE.match(stem)
    return m.group("orig") if m else stem


def write_data_yaml(dataset_dir: Path, names: List[str], splits=SPLITS, extra_comment: str = "") -> Path:
    """Zapisuje data.yaml dla Ultralytics. Bez klucza ``path`` - Ultralytics bierze wtedy folder pliku."""
    lines = []
    if extra_comment:
        lines += [f"# {c}" for c in extra_comment.splitlines()]
    key_map = {"train": "train", "valid": "val", "test": "test"}
    for s in splits:
        if (dataset_dir / s / "images").is_dir():
            lines.append(f"{key_map[s]}: {s}/images")
    lines.append(f"nc: {len(names)}")
    lines.append("names: " + yaml.safe_dump(list(names), default_flow_style=True, allow_unicode=True).strip())
    p = dataset_dir / "data.yaml"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def copy_image(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
