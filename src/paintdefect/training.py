"""Pomocnicze funkcje treningu (bez importu ultralytics - testowalne na CPU)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Union

import yaml

from .data import yolo_io

# Klucze configu treningu, które NIE są argumentami ``YOLO.train``.
NON_TRAIN_KEYS = {"model", "data", "name", "test_split"}


def load_train_config(path: Union[str, Path]) -> Dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def _split_dirs(dataset_dir: Path, key: str) -> List[str]:
    data = yaml.safe_load((dataset_dir / "data.yaml").read_text(encoding="utf-8")) or {}
    base = Path(data.get("path") or dataset_dir)
    if not base.is_absolute():
        base = (dataset_dir / base).resolve()
    val = data.get(key)
    if val is None:
        return []
    vals = val if isinstance(val, list) else [val]
    return [str((base / v).resolve()) for v in vals]


def combine_datasets(dataset_dirs: Sequence[Union[str, Path]], out_yaml: Union[str, Path]) -> Path:
    """Łączy kilka zbiorów (np. Roboflow po remapie + własne zdjęcia) w jeden ``data.yaml`` z listami ścieżek.

    Wszystkie zbiory muszą mieć te same nazwy klas. Ścieżki są bezwzględne (Ultralytics akceptuje listy).
    """
    dirs = [Path(d).resolve() for d in dataset_dirs]
    if not dirs:
        raise ValueError("Podaj co najmniej jeden zbiór")
    names = None
    train: List[str] = []
    val: List[str] = []
    test: List[str] = []
    for d in dirs:
        if not (d / "data.yaml").exists():
            raise FileNotFoundError(f"Brak {d / 'data.yaml'}")
        n = yolo_io.read_names(d)
        if names is None:
            names = n
        elif n != names:
            raise ValueError(f"Różne klasy w zbiorach: {names} vs {n} ({d})")
        train += _split_dirs(d, "train")
        val += _split_dirs(d, "val")
        test += _split_dirs(d, "test")
    if not train or not val:
        raise ValueError("Połączony zbiór musi mieć train i val")
    out = {"train": train, "val": val, "nc": len(names or []), "names": list(names or [])}
    if test:
        out["test"] = test
    out_yaml = Path(out_yaml)
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.write_text("# Wygenerowane przez scripts/train.py\n" + yaml.safe_dump(out, allow_unicode=True,
                                                                                    sort_keys=False),
                        encoding="utf-8")
    return out_yaml


def train_kwargs(cfg: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Argumenty dla ``YOLO.train``: config + nadpisania z CLI (None = bez zmian)."""
    kw = {k: v for k, v in cfg.items() if k not in NON_TRAIN_KEYS}
    kw.update({k: v for k, v in overrides.items() if v is not None})
    return kw
