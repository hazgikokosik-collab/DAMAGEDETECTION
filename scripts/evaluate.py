"""Ewaluacja wg metryki projektu (Q24): recall wad (IoU >= 0.3), FP na obraz, recall obrazów,
fałszywe alarmy na obrazach bez wady + przegląd progów pewności.

Przykłady:
  # tryb jak "Zatrzymaj i oceń" (kafelki), przegląd progów, cel recall 95 %:
  python scripts/evaluate.py --model weights/best.pt --data datasets/roboflow_wada --split test --mode tiled --sweep
  # tryb podglądu na żywo:
  python scripts/evaluate.py --model weights/best.engine --data datasets/wlasne_split --mode fast
  # dodatkowo mAP z Ultralytics:
  python scripts/evaluate.py --model weights/best.pt --data datasets/roboflow_wada --map

Raport JSON: runs/eval/<model>_<split>_<tryb>.json. Najwyższy próg spełniający cel wpisz do configs/app.yaml
(model.conf_threshold). Przy małej liczbie wad patrz też dolną granicę Wilsona.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import _bootstrap  # noqa: F401
from _bootstrap import REPO_ROOT
from paintdefect.config import load_app_config
from paintdefect.evaluation import evaluate, load_split, per_image_report, save_report
from paintdefect.inference.detector import load_detector
from paintdefect.metrics import Metrics, default_thresholds, format_table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--data", required=True, type=Path, help="folder zbioru (data.yaml + split/images|labels)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--mode", choices=["fast", "tiled"], default="tiled")
    ap.add_argument("--app-config", type=Path, default=REPO_ROOT / "configs" / "app.yaml",
                    help="skąd wziąć imgsz, parametry kafelkowania i próg z configu")
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--device", default=None)
    ap.add_argument("--defect-classes", nargs="+", help="klasy modelu liczone jako wada (domyślnie wszystkie)")
    ap.add_argument("--iou", type=float, default=0.3, help="IoU trafienia wady")
    ap.add_argument("--target-recall", type=float, default=0.95)
    ap.add_argument("--sweep", action="store_true", help="pokaż pełną tabelę przeglądu progów")
    ap.add_argument("--conf-floor", type=float, default=0.01)
    ap.add_argument("--map", action="store_true", help="dodatkowo mAP z Ultralytics (model.val)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    overrides = {"model.path": str(a.model.resolve())}
    if a.imgsz:
        overrides["model.imgsz"] = a.imgsz
    if a.device is not None:
        overrides["model.device"] = a.device
    if a.defect_classes:
        overrides["model.defect_classes"] = a.defect_classes
    cfg = load_app_config(a.app_config, overrides)
    mc = cfg.model
    det = load_detector(cfg)
    items = load_split(a.data, a.split)
    print(f"Obrazy: {len(items)}, wady (GT): {sum(len(i.gt) for i in items)}, tryb: {a.mode}, imgsz: {mc.imgsz}")
    rep = evaluate(det, items, a.mode, default_thresholds(), a.iou, a.target_recall, a.conf_floor)
    rep["model"] = det.model_info()
    rep["zbior"] = {"folder": str(a.data), "podzial": a.split}
    rep["bledy_przy_progu_z_configu"] = per_image_report(det, items, a.mode, det.conf_threshold, a.iou)

    if a.map:
        from ultralytics import YOLO

        from paintdefect.data.yolo_io import read_names

        if sorted(map(str, det.names.values())) != sorted(read_names(a.data)):
            print(f"UWAGA: klasy modelu {list(det.names.values())} różnią się od klas zbioru {read_names(a.data)} "
                  "- mAP z Ultralytics będzie bez sensu (liczy się wtedy tylko recall wad powyżej).")

        m = YOLO(str(a.model), task="detect").val(data=str(a.data / "data.yaml"), split=a.split, imgsz=mc.imgsz,
                                                  device=mc.device, plots=False)
        rep["ultralytics"] = {"mAP50": float(m.box.map50), "mAP50-95": float(m.box.map)}
        print(f"Ultralytics: mAP50={m.box.map50:.3f}  mAP50-95={m.box.map:.3f}")

    def row(d):
        return Metrics(**d)

    if a.sweep:
        print(format_table([row(d) for d in rep["przeglad"]]))
    print("\nPróg z configu:")
    print(format_table([row(rep["prog_z_configu"])]))
    best = rep["najwyzszy_prog_spelniajacy_cel"]
    if best:
        print(f"\nNajwyższy próg z recall wad >= {a.target_recall:.0%}: {best['threshold']:.2f}")
        print(format_table([row(best)]))
    else:
        print(f"\nUWAGA: żaden próg >= {a.conf_floor} nie daje recall wad >= {a.target_recall:.0%}.")
    out = a.out or REPO_ROOT / "runs" / "eval" / f"{a.model.stem}_{a.split}_{a.mode}.json"
    save_report(rep, out)
    print(f"\nRaport: {out}")
    if rep["bledy_przy_progu_z_configu"]:
        print("Obrazy z pominiętymi wadami / fałszywymi alarmami (próg z configu):")
        print(json.dumps(rep["bledy_przy_progu_z_configu"][:20], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
