"""Przemapowanie klas zbioru na jedną klasę ``wada`` + przygotowanie eksportu z Roboflow.

Decyzja Q13: ``scratch`` i ``runs`` -> ``wada`` (klasa 0); ramki ``dirt`` i ``water marks`` są usuwane,
ale obrazy zostają jako trudne przykłady negatywne (brud leżący na powierzchni i plamy wody NIE są wadą).

Dodatkowo (wnioski z audytu zbioru w ``pakiet_lakier_v2.zip``):
* poligony w eksporcie YOLO są zamieniane na ramki (patrz ``yolo_io.parse_label_line``),
* kopie tego samego zdjęcia (ta sama nazwa źródłowa ``DSC_xxxx`` w nazwie Roboflow i prawie identyczna treść)
  są scalane w jedno zdjęcie z sumą adnotacji,
* wszystkie zdjęcia o tej samej nazwie źródłowej trafiają do jednego podziału (brak przecieku train -> test).
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from .. import DEFECT_CLASS_NAME
from ..boxes import iou_matrix
from . import yolo_io
from .yolo_io import LabelBox

log = logging.getLogger(__name__)

DEFAULT_KEEP = ("scratch", "runs")
DEFAULT_DROP = ("dirt", "water marks")


def normalize_name(name: str) -> str:
    """``'Water Marks'``, ``'water_marks'``, ``'water-marks'`` -> ``'water_marks'``."""
    return re.sub(r"[\s_\-]+", "_", name.strip().lower())


@dataclass
class ClassMapper:
    """Mapuje nazwy klas źródłowych na klasy docelowe.

    ``keep``: nazwa źródłowa -> nazwa docelowa (porównanie bez wielkości liter, spacje == podkreślniki).
    ``drop``: nazwy, których ramki są usuwane (obraz zostaje).
    ``unknown``: co zrobić z klasą spoza obu list: ``"error"`` albo ``"drop"``.
    """

    keep: Dict[str, str] = field(default_factory=lambda: {n: DEFECT_CLASS_NAME for n in DEFAULT_KEEP})
    drop: Tuple[str, ...] = DEFAULT_DROP
    unknown: str = "error"

    def target_names(self) -> List[str]:
        out: List[str] = []
        for t in self.keep.values():
            if t not in out:
                out.append(t)
        return out

    def build_index_map(self, source_names: List[str]) -> Dict[int, Optional[int]]:
        """Indeks klasy źródłowej -> indeks docelowy albo None (usuń ramkę)."""
        keep_n = {normalize_name(k): v for k, v in self.keep.items()}
        drop_n = {normalize_name(d) for d in self.drop}
        targets = self.target_names()
        out: Dict[int, Optional[int]] = {}
        unknown = []
        for i, name in enumerate(source_names):
            n = normalize_name(name)
            if n in keep_n:
                out[i] = targets.index(keep_n[n])
            elif n in drop_n:
                out[i] = None
            else:
                unknown.append(name)
                out[i] = None
        if unknown and self.unknown == "error":
            raise ValueError(
                f"Nieznane klasy w zbiorze: {unknown}. Dodaj je do --keep albo --drop "
                f"(albo użyj --unknown drop)."
            )
        missing = [k for k in keep_n if k not in {normalize_name(n) for n in source_names}]
        if missing:
            log.warning("Klasy do zachowania nieobecne w zbiorze: %s", missing)
        return out

    def remap(self, boxes: Iterable[LabelBox], index_map: Dict[int, Optional[int]],
              stats: Optional[Counter] = None, source_names: Optional[List[str]] = None) -> List[LabelBox]:
        out = []
        for b in boxes:
            name = source_names[b.cls] if source_names and 0 <= b.cls < len(source_names) else str(b.cls)
            if b.cls not in index_map:
                if self.unknown == "error":
                    raise ValueError(f"Indeks klasy {b.cls} spoza data.yaml")
                tgt = None
            else:
                tgt = index_map[b.cls]
            if stats is not None:
                stats[f"{'zachowane' if tgt is not None else 'usuniete'}:{name}"] += 1
                if b.from_polygon:
                    stats["poligony_zamienione_na_ramki"] += 1
            if tgt is not None:
                out.append(LabelBox(tgt, b.cx, b.cy, b.w, b.h, b.from_polygon))
        return out


def parse_mapping_args(keep: Optional[List[str]], drop: Optional[List[str]], unknown: str) -> ClassMapper:
    """``--keep scratch=wada --keep runs`` (bez ``=`` -> ``wada``) i ``--drop dirt``."""
    if not keep:
        keep_map = {n: DEFECT_CLASS_NAME for n in DEFAULT_KEEP}
    else:
        keep_map = {}
        for k in keep:
            src, _, tgt = k.partition("=")
            keep_map[src.strip()] = (tgt.strip() or DEFECT_CLASS_NAME)
    drop_t = tuple(drop) if drop is not None else DEFAULT_DROP
    return ClassMapper(keep=keep_map, drop=drop_t, unknown=unknown)


# ---------------------------------------------------------------------------------------------------------
# Duplikaty i przeciek między podziałami
# ---------------------------------------------------------------------------------------------------------


def average_hash(image_path: Path, size: int = 16) -> Optional[np.ndarray]:
    """Prosty hash percepcyjny (aHash) - do wykrywania kopii tego samego zdjęcia."""
    import cv2

    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    small = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    return (small > small.mean()).reshape(-1)


def merge_boxes(groups: List[List[LabelBox]], iou_dup: float = 0.6) -> List[LabelBox]:
    """Suma adnotacji z kilku kopii zdjęcia bez podwójnych ramek (ta sama klasa i IoU >= iou_dup)."""
    out: List[LabelBox] = []
    for boxes in groups:
        for b in boxes:
            same = [o for o in out if o.cls == b.cls]
            if same:
                ious = iou_matrix([b.xyxy_norm()], [o.xyxy_norm() for o in same])[0]
                if float(ious.max()) >= iou_dup:
                    continue
            out.append(b)
    return out


@dataclass
class _Item:
    split: str
    image: Path
    boxes: List[LabelBox]
    group: str


def _assign_group_split(splits: List[str]) -> str:
    """Podział dla grupy kopii: ten, w którym jest najwięcej kopii; remis -> train (test zostaje czysty)."""
    c = Counter(splits)
    best = max(c.values())
    for s in ("train", "valid", "test"):
        if c.get(s) == best:
            return s
    return splits[0]


def prepare_dataset(
    src_dir: Path,
    out_dir: Path,
    mapper: Optional[ClassMapper] = None,
    dedupe: bool = True,
    hash_max_dist: int = 12,
    restore_aspect: Optional[float] = None,
    overwrite: bool = False,
) -> dict:
    """Przygotowuje lokalny eksport YOLO (Roboflow) do treningu jednej klasy ``wada``.

    Args:
        src_dir: folder eksportu (``data.yaml`` + ``train|valid|test/images|labels``).
        out_dir: folder wynikowy (zostanie utworzony).
        mapper: mapowanie klas (domyślnie scratch,runs -> wada; dirt, water marks usuwane).
        dedupe: scalaj kopie tego samego zdjęcia i trzymaj je w jednym podziale.
        hash_max_dist: maks. odległość Hamminga aHash (256 bitów), przy której zdjęcia o tej samej nazwie
            źródłowej uznajemy za kopie.
        restore_aspect: jeśli podane (szerokość/wysokość, np. 1.5), obrazy są przeskalowywane do tych proporcji
            - cofa rozciągnięcie "Resize 640x640 (Stretch)" z Roboflow. Etykiety YOLO są znormalizowane,
            więc nie wymagają zmiany.
    Returns:
        Raport (słownik), zapisywany też jako ``out_dir/prepare_report.json``.
    """
    import cv2

    mapper = mapper or ClassMapper()
    src_dir = Path(src_dir)
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(f"Folder wynikowy {out_dir} nie jest pusty (użyj --overwrite).")
        import shutil

        shutil.rmtree(out_dir)
    names = yolo_io.read_names(src_dir)
    index_map = mapper.build_index_map(names)
    splits = yolo_io.find_splits(src_dir)
    if not splits:
        raise FileNotFoundError(f"Brak folderów train|valid|test/images w {src_dir}")

    stats: Counter = Counter()
    items: List[_Item] = []
    for split, sdir in splits.items():
        for img in yolo_io.list_images(sdir / "images"):
            raw = yolo_io.read_labels(yolo_io.label_path_for(img))
            boxes = mapper.remap(raw, index_map, stats, names)
            items.append(_Item(split, img, boxes, yolo_io.roboflow_original_stem(img.stem)))
            stats[f"obrazy_wejscie:{split}"] += 1

    # --- duplikaty / przeciek ---
    report_groups = {"przeniesione_grupy": 0, "scalone_kopie": 0}
    final: List[_Item] = []
    if dedupe:
        by_group: Dict[str, List[_Item]] = defaultdict(list)
        for it in items:
            by_group[it.group].append(it)
        for gname, members in sorted(by_group.items()):
            target_split = _assign_group_split([m.split for m in members])
            if len({m.split for m in members}) > 1:
                report_groups["przeniesione_grupy"] += 1
            # scalanie prawie identycznych kopii
            clusters: List[Tuple[np.ndarray, List[_Item]]] = []
            for m in members:
                h = average_hash(m.image) if len(members) > 1 else None
                for ch, cl in clusters:
                    if h is not None and ch is not None and int(np.count_nonzero(ch != h)) <= hash_max_dist:
                        cl.append(m)
                        break
                else:
                    clusters.append((h, [m]))
            for _, cl in clusters:
                first = cl[0]
                if len(cl) > 1:
                    report_groups["scalone_kopie"] += len(cl) - 1
                    merged = merge_boxes([c.boxes for c in cl])
                else:
                    merged = first.boxes
                final.append(_Item(target_split, first.image, merged, gname))
    else:
        final = items

    # --- zapis ---
    for it in final:
        dst_img = out_dir / it.split / "images" / it.image.name
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        if restore_aspect:
            img = cv2.imread(str(it.image))
            if img is None:
                log.warning("Nie mogę wczytać %s - pomijam", it.image)
                continue
            h, w = img.shape[:2]
            new_w = int(round(h * restore_aspect))
            img = cv2.resize(img, (new_w, h), interpolation=cv2.INTER_CUBIC if new_w > w else cv2.INTER_AREA)
            cv2.imwrite(str(dst_img), img, [cv2.IMWRITE_JPEG_QUALITY, 97])
        else:
            yolo_io.copy_image(it.image, dst_img)
        yolo_io.write_labels(out_dir / it.split / "labels" / (it.image.stem + ".txt"), it.boxes)
        stats[f"obrazy_wyjscie:{it.split}"] += 1
        stats[f"ramki_wada:{it.split}"] += len(it.boxes)
        if not it.boxes:
            stats[f"negatywy:{it.split}"] += 1

    targets = mapper.target_names()
    yolo_io.write_data_yaml(
        out_dir,
        targets,
        extra_comment=(
            f"Przygotowane przez paintdefect z: {src_dir.name}\n"
            f"Mapowanie: {mapper.keep} ; usunięte ramki: {list(mapper.drop)}\n"
            "Źródło Roboflow Universe poli-h7nww/final-year-car-paint-defect (CC BY 4.0)"
        ),
    )
    report = {
        "zrodlo": str(src_dir),
        "klasy_zrodlowe": names,
        "klasy_docelowe": targets,
        "mapowanie": mapper.keep,
        "usuwane": list(mapper.drop),
        "restore_aspect": restore_aspect,
        "deduplikacja": dedupe,
        **report_groups,
        "statystyki": dict(sorted(stats.items())),
    }
    (out_dir / "prepare_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def download_roboflow(workspace: str, project: str, version: int, dest: Path, fmt: str = "yolov8") -> Path:
    """Pobiera wersję zbioru z Roboflow (pakiet ``roboflow``). Klucz API tylko ze zmiennej ROBOFLOW_API_KEY."""
    import os

    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        raise RuntimeError("Brak zmiennej środowiskowej ROBOFLOW_API_KEY (nie wpisuj klucza do kodu ani configów).")
    try:
        from roboflow import Roboflow
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("Zainstaluj pakiet: pip install roboflow") from e
    rf = Roboflow(api_key=key)
    ds = rf.workspace(workspace).project(project).version(int(version)).download(fmt, location=str(dest))
    return Path(getattr(ds, "location", dest))
