"""Zbiór w układzie YOLO - odczyt (``YoloDataset``) i zapis (``DatasetWriter``) w jednym module.

Ukrywa wszystkie szczegóły układu folderów:

* podziały ``train|valid|val|test/images|labels`` (``val`` == ``valid``),
* eksport bez podziałów (CVAT "YOLO 1.1": ``obj_train_data/*.jpg`` + ``.txt`` obok zdjęcia, ``obj.names``),
* nazwy klas z ``data.yaml`` (lista albo słownik) albo ``obj.names``,
* poligony w etykietach -> ramki, brak pliku etykiet = negatyw,
* strażnik nadpisania folderu wynikowego i zapis ``data.yaml`` dla Ultralytics.

Wywołujący (przygotowanie Roboflow, kafelki, podział wg części, ewaluacja) widzą tylko próbki:
``Sample(split, image, boxes)``.
"""

from __future__ import annotations

import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Union

import numpy as np

from . import yolo_io
from .yolo_io import LabelBox

UNSPLIT = ""  # podział próbek ze zbioru bez folderów train/valid/test


@dataclass
class Sample:
    """Jedno zdjęcie ze zbioru: podział, ścieżka zdjęcia i ramki (YOLO, znormalizowane)."""

    split: str
    image: Path
    boxes: List[LabelBox] = field(default_factory=list)
    has_label_file: bool = True

    @property
    def name(self) -> str:
        return self.image.stem

    def pixel_boxes(self, width: int, height: int) -> np.ndarray:
        """Ramki w pikselach (N, 4): x1, y1, x2, y2 dla obrazu o podanym rozmiarze."""
        out = [(x1 * width, y1 * height, x2 * width, y2 * height)
               for x1, y1, x2, y2 in (b.xyxy_norm() for b in self.boxes)]
        return np.array(out, dtype=np.float64).reshape(-1, 4)


class YoloDataset:
    """Zbiór YOLO do odczytu. ``YoloDataset(folder)`` sprawdza, że jest co czytać."""

    def __init__(self, root: Union[str, Path]):
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Folder zbioru nie istnieje: {self.root}")
        self.names: List[str] = yolo_io.read_names(self.root)
        self._split_dirs: Dict[str, Path] = yolo_io.find_splits(self.root)

    @property
    def splits(self) -> List[str]:
        """Podziały w kolejności train, valid, test; ``[UNSPLIT]`` dla zbioru bez podziałów."""
        return list(self._split_dirs) if self._split_dirs else [UNSPLIT]

    @property
    def is_split(self) -> bool:
        return bool(self._split_dirs)

    def _images(self, split: str) -> List[Path]:
        if split == UNSPLIT and not self._split_dirs:
            return [p for p in yolo_io.list_images(self.root, recursive=True) if "__MACOSX" not in p.parts]
        key = yolo_io.SPLIT_ALIASES.get(split, split)
        if key not in self._split_dirs:
            raise FileNotFoundError(f"Brak podziału {split!r} w {self.root} (są: {self.splits})")
        return yolo_io.list_images(self._split_dirs[key] / "images")

    def samples(self, split: Optional[str] = None) -> Iterator[Sample]:
        """Próbki z jednego podziału albo (``split=None``) ze wszystkich, w stałej kolejności."""
        for s in ([split] if split is not None else self.splits):
            key = yolo_io.SPLIT_ALIASES.get(s, s)
            for img in self._images(s):
                lab = yolo_io.label_path_for(img)
                yield Sample(key, img, yolo_io.read_labels(lab), lab.exists())


class DatasetWriter:
    """Zapis zbioru YOLO. Folder musi być pusty, chyba że ``overwrite=True`` (wtedy jest czyszczony).

    Użycie::

        w = DatasetWriter(folder, overwrite)
        w.add("train", "nazwa", sciezka_albo_obraz, ramki)
        w.finish(["wada"], "komentarz")
    """

    def __init__(self, root: Union[str, Path], overwrite: bool = False, jpeg_quality: int = 95):
        self.root = Path(root)
        if self.root.exists() and any(self.root.iterdir()):
            if not overwrite:
                raise FileExistsError(f"Folder wynikowy {self.root} nie jest pusty (użyj --overwrite).")
            shutil.rmtree(self.root)
        self.jpeg_quality = int(jpeg_quality)
        self.counts: Counter = Counter()

    def add(self, split: str, name: str, image: Union[Path, np.ndarray], boxes: Sequence[LabelBox]) -> Path:
        """Dodaje zdjęcie z etykietami. ``image``: ścieżka (plik kopiowany bez zmian, z rozszerzeniem)
        albo obraz BGR (zapisywany jako JPEG). Zwraca ścieżkę zapisanego zdjęcia."""
        img_dir = self.root / split / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        if isinstance(image, np.ndarray):
            import cv2

            dst = img_dir / f"{name}.jpg"
            if not cv2.imwrite(str(dst), image, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]):
                raise RuntimeError(f"Nie udało się zapisać {dst}")
        else:
            src = Path(image)
            dst = img_dir / f"{name}{src.suffix}"
            shutil.copy2(src, dst)
        yolo_io.write_labels(self.root / split / "labels" / f"{name}.txt", list(boxes))
        self.counts[f"obrazy:{split}"] += 1
        self.counts[f"ramki:{split}"] += len(boxes)
        return dst

    def finish(self, names: Sequence[str], comment: str = "") -> Path:
        """Zapisuje ``data.yaml`` (bez klucza ``path`` - Ultralytics bierze folder pliku)."""
        self.root.mkdir(parents=True, exist_ok=True)
        return yolo_io.write_data_yaml(self.root, list(names), extra_comment=comment)
