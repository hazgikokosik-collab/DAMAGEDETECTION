"""Eksport modelu .pt do silnika TensorRT FP16 - uruchamiać NA JETSONIE.

Silnik TensorRT jest związany z konkretnym urządzeniem i wersją TensorRT/JetPack - nie kopiuj go
z innego komputera. Po zmianie JetPacka zbuduj go ponownie.

Przykład:
  python3 scripts/export_tensorrt.py --model weights/wada_yolo11s_1280_best.pt --imgsz 1280 \\
      --check-images datasets/roboflow_wada/test/images
  # wynik: weights/wada_yolo11s_1280_best.engine -> wpisz ścieżkę w configs/app.yaml (model.path)
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import _bootstrap  # noqa: F401
from paintdefect.data.yolo_io import list_images
from paintdefect.inference.detector import file_sha256


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--imgsz", type=int, default=1280, help="musi być równe model.imgsz w configs/app.yaml")
    ap.add_argument("--workspace", type=float, default=4.0, help="GiB pamięci roboczej TensorRT")
    ap.add_argument("--device", default="0")
    ap.add_argument("--check-images", type=Path, help="folder zdjęć do porównania wyników .pt i .engine")
    ap.add_argument("--max-check", type=int, default=20)
    ap.add_argument("--conf", type=float, default=0.1)
    a = ap.parse_args()

    import numpy as np
    from ultralytics import YOLO

    print("Eksport do TensorRT FP16 (może potrwać 5-20 min na Jetsonie)...")
    engine = YOLO(str(a.model)).export(format="engine", half=True, imgsz=a.imgsz, device=a.device,
                                       workspace=a.workspace, simplify=True)
    engine = Path(engine)
    print(f"Silnik: {engine}")

    meta = {"zrodlo_pt": str(a.model), "zrodlo_sha256": file_sha256(a.model), "imgsz": a.imgsz, "fp16": True,
            "data": datetime.now().isoformat()}
    try:
        import tensorrt  # noqa: F401 - tylko wersja do metadanych

        meta["tensorrt"] = tensorrt.__version__
    except Exception:  # noqa: BLE001
        pass
    try:
        meta["urzadzenie"] = Path("/proc/device-tree/model").read_text().strip("\x00\n ")
    except OSError:
        pass

    m_engine = YOLO(str(engine), task="detect")
    x = np.zeros((a.imgsz, a.imgsz, 3), dtype=np.uint8)
    for _ in range(5):
        m_engine.predict(x, imgsz=a.imgsz, device=a.device, verbose=False)
    n = 30
    t = time.perf_counter()
    for _ in range(n):
        m_engine.predict(x, imgsz=a.imgsz, device=a.device, verbose=False)
    ms = (time.perf_counter() - t) / n * 1000
    meta["czas_klatki_ms"] = round(ms, 1)
    print(f"Czas jednej klatki {a.imgsz}x{a.imgsz}: {ms:.1f} ms ({1000 / ms:.1f} FPS)")

    if a.check_images:
        imgs = list_images(a.check_images)[: a.max_check]
        m_pt = YOLO(str(a.model))
        n_pt = n_en = 0
        for p in imgs:
            n_pt += len(m_pt.predict(str(p), imgsz=a.imgsz, conf=a.conf, device=a.device, verbose=False)[0].boxes)
            n_en += len(m_engine.predict(str(p), imgsz=a.imgsz, conf=a.conf, device=a.device,
                                         verbose=False)[0].boxes)
        meta["kontrola"] = {"obrazy": len(imgs), "ramki_pt": n_pt, "ramki_engine": n_en}
        print(f"Kontrola na {len(imgs)} zdjęciach (conf {a.conf}): ramek .pt = {n_pt}, .engine = {n_en}. "
              "Drobne różnice przy FP16 są normalne; duża różnica = problem z eksportem.")
    meta["sha256"] = file_sha256(engine)
    engine.with_suffix(".engine.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWpisz w configs/app.yaml:  model.path: {engine}   model.imgsz: {a.imgsz}")


if __name__ == "__main__":
    main()
