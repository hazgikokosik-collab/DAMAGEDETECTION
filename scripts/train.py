"""Trening YOLO (Ultralytics) na stacji z RTX 4090.

Przykłady:
  python scripts/train.py                                   # wszystko z configs/train.yaml
  python scripts/train.py --model yolo11m.pt --name wada_yolo11m_1280
  python scripts/train.py --data datasets/roboflow_wada datasets/wlasne_tiles --name wada_rf_wlasne
  python scripts/train.py --dry-run                         # tylko pokaż parametry i połączony data.yaml

Po treningu:
  * najlepsze wagi -> weights/<name>_best.pt (+ <name>_best.json z sha256, zbiorami, parametrami),
  * walidacja Ultralytics (mAP) na podziale test, jeśli istnieje,
  * dalej: scripts/evaluate.py (recall wad, FP/obraz, przegląd progów).
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import _bootstrap  # noqa: F401
from _bootstrap import REPO_ROOT
from paintdefect.inference.detector import file_sha256
from paintdefect.training import combine_datasets, load_train_config, train_kwargs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "train.yaml")
    ap.add_argument("--model", help="np. yolo11s.pt, yolo11m.pt albo ścieżka do własnych wag")
    ap.add_argument("--data", nargs="+", help="folder(y) zbiorów z data.yaml")
    ap.add_argument("--name")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--batch", type=float, help="-1 = auto; liczba całkowita albo ułamek pamięci GPU (0.8)")
    ap.add_argument("--device")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    cfg = load_train_config(a.config)
    model = a.model or cfg.get("model", "yolo11s.pt")
    data_dirs = a.data or cfg.get("data") or []
    if isinstance(data_dirs, str):
        data_dirs = [data_dirs]
    data_dirs = [d if Path(d).is_absolute() else REPO_ROOT / d for d in data_dirs]
    name = a.name or cfg.get("name") or Path(model).stem
    batch = a.batch
    if batch is not None and float(batch).is_integer():
        batch = int(batch)
    data_yaml = combine_datasets(data_dirs, REPO_ROOT / "runs" / "data" / f"{name}.yaml")
    kw = train_kwargs(cfg, {"epochs": a.epochs, "imgsz": a.imgsz, "batch": batch, "device": a.device,
                            "workers": a.workers, "name": name, "data": str(data_yaml)})
    if not Path(kw.get("project", "runs/train")).is_absolute():
        kw["project"] = str(REPO_ROOT / kw.get("project", "runs/train"))
    print(f"Model startowy: {model}\nZbiory: {[str(d) for d in data_dirs]}\nPołączony data.yaml: {data_yaml}")
    print("Parametry treningu:", json.dumps(kw, indent=2, ensure_ascii=False))
    if a.dry_run:
        return

    import ultralytics
    from ultralytics import YOLO

    yolo = YOLO(model)
    results = yolo.train(**kw)
    save_dir = Path(getattr(results, "save_dir", None) or yolo.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    out_dir = REPO_ROOT / "weights"
    out_dir.mkdir(exist_ok=True)
    dst = out_dir / f"{name}_best.pt"
    shutil.copy2(best, dst)

    meta = {
        "nazwa": name, "model_startowy": model, "zbiory": [str(d) for d in data_dirs], "data_yaml": str(data_yaml),
        "parametry": kw, "ultralytics": ultralytics.__version__, "data_treningu": datetime.now().isoformat(),
        "przebieg": str(save_dir), "sha256": file_sha256(dst),
    }
    import yaml

    combined = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    if combined.get("test"):
        m = YOLO(str(dst)).val(data=str(data_yaml), split="test", imgsz=kw.get("imgsz", 1280),
                               device=kw.get("device"), project=str(save_dir), name="test", exist_ok=True)
        meta["test_ultralytics"] = {"mAP50": float(m.box.map50), "mAP50-95": float(m.box.map),
                                    "precision": float(m.box.mp), "recall": float(m.box.mr)}
        print(f"TEST (Ultralytics): mAP50={m.box.map50:.3f} mAP50-95={m.box.map:.3f} "
              f"P={m.box.mp:.3f} R={m.box.mr:.3f}")
    dst.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWagi: {dst}\nDalej: python scripts/evaluate.py --model {dst} --data <zbiór> --split test "
          f"--mode tiled --sweep")


if __name__ == "__main__":
    main()
