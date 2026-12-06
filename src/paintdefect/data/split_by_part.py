"""Podział własnych zdjęć na train/valid/test WEDŁUG CZĘŚCI (brak tej samej części w dwóch podziałach).

ID części jest wyciągane z nazwy pliku wyrażeniem regularnym z nazwaną grupą ``part``, np.
``^(?P<part>[^_]+)_`` dla nazw ``P017_ujecie3.jpg`` -> ``P017``.

Obsługiwane wejścia (eksport CVAT):
* "YOLO 1.1": ``obj_train_data/*.jpg`` + ``*.txt`` obok, nazwy klas w ``obj.names``,
* "Ultralytics YOLO Detection": ``images/...`` + ``labels/...`` + ``data.yaml``,
* dowolny folder ze zdjęciami, gdzie etykieta to ``.txt`` obok zdjęcia lub w równoległym ``labels/``.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from . import yolo_io
from .remap import ClassMapper

DEFAULT_PART_REGEX = r"^(?P<part>[^_]+)_"


def part_id_from_name(name: str, regex: str) -> Optional[str]:
    m = re.search(regex, name)
    if not m:
        return None
    try:
        return m.group("part")
    except IndexError:
        raise ValueError("Wyrażenie regularne musi mieć nazwaną grupę (?P<part>...)") from None


def group_images(images: Sequence[Path], regex: str, unmatched: str = "error") -> Dict[str, List[Path]]:
    groups: Dict[str, List[Path]] = defaultdict(list)
    bad = []
    for p in images:
        part = part_id_from_name(p.name, regex)
        if part is None:
            if unmatched == "own":
                part = f"__{p.stem}"
            else:
                bad.append(p.name)
                continue
        groups[part].append(p)
    if bad:
        raise ValueError(
            f"{len(bad)} plików nie pasuje do wzorca ID części {regex!r}, np.: {bad[:5]}. "
            "Popraw nazwy albo wzorzec (--part-regex), ewentualnie --unmatched own."
        )
    return dict(groups)


def assign_groups(groups: Dict[str, List[Path]], ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15),
                  seed: int = 0) -> Dict[str, str]:
    """Przypisuje części do podziałów tak, by liczby ZDJĘĆ były bliskie proporcjom.

    Części są tasowane (seed), potem zachłannie dokładane do podziału o największym niedoborze.
    Każdy niepusty udział dostaje co najmniej jedną część, jeśli części wystarczy.
    """
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("Proporcje podziału muszą sumować się do 1")
    names = ("train", "valid", "test")
    parts = sorted(groups)
    random.Random(seed).shuffle(parts)
    total = sum(len(v) for v in groups.values())
    counts = {s: 0 for s in names}
    out: Dict[str, str] = {}
    active = [s for s, r in zip(names, ratios) if r > 0]
    queue = list(parts)
    if len(queue) >= len(active):  # najpierw po jednej części do każdego aktywnego podziału
        for s in active:
            part = queue.pop(0)
            out[part] = s
            counts[s] += len(groups[part])
    for part in queue:
        deficit = {s: ratios[names.index(s)] * total - counts[s] for s in active}
        s = max(deficit, key=lambda k: deficit[k])
        out[part] = s
        counts[s] += len(groups[part])
    return out


def find_images_with_labels(src: Path) -> List[Path]:
    imgs = yolo_io.list_images(src, recursive=True)
    return [p for p in imgs if "__MACOSX" not in p.parts]


def split_dataset(
    src_dir: Path,
    out_dir: Path,
    part_regex: str = DEFAULT_PART_REGEX,
    ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 0,
    mapper: Optional[ClassMapper] = None,
    unmatched: str = "error",
    overwrite: bool = False,
) -> dict:
    """Dzieli zbiór wg części i zapisuje go w układzie Ultralytics. Zwraca raport (też ``split_report.json``)."""
    src_dir, out_dir = Path(src_dir), Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(f"Folder {out_dir} nie jest pusty (użyj --overwrite).")
        import shutil

        shutil.rmtree(out_dir)
    names = yolo_io.read_names(src_dir)
    mapper = mapper or ClassMapper(keep={"wada": "wada"}, drop=(), unknown="error")
    index_map = mapper.build_index_map(names)
    images = find_images_with_labels(src_dir)
    if not images:
        raise FileNotFoundError(f"Brak zdjęć w {src_dir}")
    stems = Counter(p.stem for p in images)
    dup = [s for s, n in stems.items() if n > 1]
    if dup:
        raise ValueError(f"Powtórzone nazwy plików (różne foldery): {dup[:5]} - nazwy muszą być unikalne.")
    groups = group_images(images, part_regex, unmatched)
    assignment = assign_groups(groups, ratios, seed)
    stats: Counter = Counter()
    for part, imgs in groups.items():
        split = assignment[part]
        for img in imgs:
            lab = yolo_io.label_path_for(img)
            if not lab.exists():
                stats["brak_pliku_etykiet(negatyw)"] += 1
            boxes = mapper.remap(yolo_io.read_labels(lab), index_map, stats, names)
            yolo_io.copy_image(img, out_dir / split / "images" / img.name)
            yolo_io.write_labels(out_dir / split / "labels" / (img.stem + ".txt"), boxes)
            stats[f"obrazy:{split}"] += 1
            stats[f"ramki:{split}"] += len(boxes)
    yolo_io.write_data_yaml(out_dir, mapper.target_names(),
                            extra_comment=f"Podział wg części, wzorzec: {part_regex}, seed={seed}")
    per_split: Dict[str, List[str]] = defaultdict(list)
    for part, s in sorted(assignment.items()):
        per_split[s].append(part)
    report = {
        "zrodlo": str(src_dir),
        "wzorzec_czesci": part_regex,
        "proporcje": list(ratios),
        "seed": seed,
        "czesci": {s: sorted(v) for s, v in per_split.items()},
        "statystyki": dict(sorted(stats.items())),
    }
    (out_dir / "split_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
