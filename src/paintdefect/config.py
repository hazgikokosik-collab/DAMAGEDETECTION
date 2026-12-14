"""Konfiguracja aplikacji (``configs/app.yaml``) jako dataclassy.

Próg pewności (``model.conf_threshold``) jest STAŁY i ustawiany tylko w pliku konfiguracyjnym
(edytuje go doktorant po przeglądzie progów - ``scripts/evaluate.py --sweep``). Operator widzi go
w interfejsie tylko do odczytu.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml

from .inference.detector import TilingParams

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_APP_CONFIG = REPO_ROOT / "configs" / "app.yaml"


@dataclass
class ModelConfig:
    path: str = "weights/best.engine"
    imgsz: int = 1280
    device: Optional[Union[int, str]] = None
    half: bool = True
    conf_threshold: float = 0.10
    iou: float = 0.5
    defect_classes: Optional[List[str]] = None
    version: str = ""


@dataclass
class LiveConfig:
    enabled: bool = True
    target_fps: float = 10.0
    jpeg_quality: int = 75
    stream_max_width: int = 1280


@dataclass
class CsiConfig:
    sensor_id: int = 0
    width: int = 4032
    height: int = 3040
    fps: int = 15
    flip_method: int = 0


@dataclass
class UsbConfig:
    index: int = 0
    width: int = 0
    height: int = 0
    fps: int = 0


@dataclass
class VideoConfig:
    path: str = "samples"
    fps: float = 10.0
    loop: bool = True


@dataclass
class CameraConfig:
    source: str = "csi"  # csi | usb | video | none
    csi: CsiConfig = field(default_factory=CsiConfig)
    usb: UsbConfig = field(default_factory=UsbConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    open_timeout_s: float = 5.0


@dataclass
class StorageConfig:
    results_dir: str = "results"
    csv_name: str = "log.csv"
    jpeg_quality: int = 95
    original_format: str = "jpg"  # jpg | png


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    require_part_id: bool = True
    max_upload_mb: int = 60


@dataclass
class AppConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    tiling: TilingParams = field(default_factory=TilingParams)
    live: LiveConfig = field(default_factory=LiveConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    base_dir: str = "."  # względem tego folderu rozwiązywane są ścieżki względne

    def resolve(self, p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else (Path(self.base_dir) / path)


def _build(cls, data: Optional[Dict[str, Any]]):
    """Rekurencyjnie tworzy dataclassę z dict; nieznane klucze -> błąd (literówki w configu)."""
    data = data or {}
    if not isinstance(data, dict):
        raise ValueError(f"Sekcja {cls.__name__} musi być słownikiem, jest: {data!r}")
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(fields)
    if unknown:
        raise ValueError(f"Nieznane klucze w sekcji {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    for name, f in fields.items():
        if name not in data:
            continue
        val = data[name]
        default = f.default_factory() if f.default_factory is not dataclasses.MISSING else None  # type: ignore
        if dataclasses.is_dataclass(default):
            kwargs[name] = _build(type(default), val)
        else:
            kwargs[name] = val
    return cls(**kwargs)


def load_app_config(path: Optional[Union[str, Path]] = None, overrides: Optional[Dict[str, Any]] = None) -> AppConfig:
    """Wczytuje config YAML. ``overrides`` w postaci {"camera.source": "video", ...}."""
    p = Path(path) if path else DEFAULT_APP_CONFIG
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    for key, val in (overrides or {}).items():
        cur = data
        parts = key.split(".")
        for k in parts[:-1]:
            cur = cur.setdefault(k, {})
        cur[parts[-1]] = val
    data.setdefault("base_dir", str(p.resolve().parent.parent if p.parent.name == "configs" else p.resolve().parent))
    cfg = _build(AppConfig, data)
    if cfg.camera.source not in ("csi", "usb", "video", "none"):
        raise ValueError(f"camera.source musi być csi|usb|video|none, jest: {cfg.camera.source}")
    if not 0.0 < float(cfg.model.conf_threshold) < 1.0:
        raise ValueError("model.conf_threshold musi być w (0, 1)")
    return cfg
