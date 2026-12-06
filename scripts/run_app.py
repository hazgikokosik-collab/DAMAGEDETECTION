"""Uruchomienie aplikacji operatora (FastAPI + uvicorn).

Przykłady:
  python3 scripts/run_app.py                                  # configs/app.yaml (Jetson, kamera CSI)
  python3 scripts/run_app.py --source video --video-path datasets/roboflow_wada/test/images \\
      --model weights/best.pt --device cpu                    # PC bez kamery
  python3 scripts/run_app.py --source none                    # tylko wgrywanie zdjęć
Potem otwórz w przeglądarce: http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import _bootstrap  # noqa: F401
from _bootstrap import REPO_ROOT
from paintdefect.config import load_app_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "app.yaml")
    ap.add_argument("--source", choices=["csi", "usb", "video", "none"])
    ap.add_argument("--video-path", help="plik wideo albo folder ze zdjęciami dla --source video")
    ap.add_argument("--usb-index", type=int)
    ap.add_argument("--model", help="nadpisuje model.path")
    ap.add_argument("--device", help="nadpisuje model.device, np. cpu albo 0")
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    ov = {}
    if a.source:
        ov["camera.source"] = a.source
    if a.video_path:
        ov["camera.video.path"] = str(Path(a.video_path).resolve())
    if a.usb_index is not None:
        ov["camera.usb.index"] = a.usb_index
    if a.model:
        ov["model.path"] = str(Path(a.model).resolve())
    if a.device:
        ov["model.device"] = int(a.device) if a.device.isdigit() else a.device
    if a.host:
        ov["server.host"] = a.host
    if a.port:
        ov["server.port"] = a.port
    cfg = load_app_config(a.config, ov)

    import uvicorn

    from paintdefect.app.server import create_app

    app = create_app(cfg)
    print(f"Aplikacja: http://{cfg.server.host}:{cfg.server.port}")
    uvicorn.run(app, host=cfg.server.host, port=cfg.server.port, log_level="info")


if __name__ == "__main__":
    main()
