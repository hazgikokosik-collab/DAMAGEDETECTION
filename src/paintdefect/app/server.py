"""Aplikacja webowa operatora stanowiska (FastAPI + uvicorn, czysty HTML/CSS/JS bez budowania).

Działa na Jetsonie, obsługiwana z monitora podłączonego do Jetsona (przeglądarka -> http://127.0.0.1:8000).

Funkcje:
* podgląd na żywo (MJPEG) z ramkami i wskaźnikiem "wada / brak wady" (krok klatki: ``paintdefect.live``;
  klatki NIE są zapisywane),
* pole ID części i przycisk "Zatrzymaj i oceń" (sama Ocena: ``paintdefect.inspection``; tu tylko adapter HTTP),
* wgrywanie zdjęcia (ta sama ścieżka co "Zatrzymaj i oceń"),
* panel wyniku i lista ostatnich ocen.

Dostęp do GPU jest serializowany w ``Detector``: pętla podglądu nie czeka na GPU, tylko pomija
klatkę, gdy trwa ocena.

UWAGA: ten moduł celowo NIE używa ``from __future__ import annotations`` - FastAPI odczytuje adnotacje
argumentów endpointów (UploadFile, Form) w czasie działania. Adnotacje są zgodne z Pythonem 3.8 (typing).
"""

import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np

from .. import __version__
from ..camera import Camera, make_source
from ..config import AppConfig
from ..image_header import image_size
from ..inference.detector import Detector, load_detector
from ..inspection import InspectionUnavailable, Inspector, InvalidInspection
from ..live import LivePreview, idle_status
from ..storage import ResultStore

log = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"
BOUNDARY = "klatka"


class AppState:
    def __init__(self, cfg: AppConfig, inspector: Inspector, camera: Camera):
        self.cfg = cfg
        self.inspector = inspector
        self.detector = inspector.detector
        self.detector_error = inspector.detector_error
        self.camera = camera
        self.stop = threading.Event()
        self.jpeg_cond = threading.Condition()
        self.latest_jpeg: Optional[bytes] = None
        self.jpeg_id = 0
        self.preview = LivePreview(self.detector, cfg.live, busy=lambda: inspector.busy)
        self.live = idle_status("start")
        self.thread: Optional[threading.Thread] = None

    # ----------------------------------------------------------------------------- pętla podglądu
    def start_live(self) -> None:
        if not self.camera.available:
            self.live = idle_status("brak_kamery")
            return
        self.thread = threading.Thread(target=self._live_loop, name="live-preview", daemon=True)
        self.thread.start()

    def _live_loop(self) -> None:
        """Cienka pętla wątku: klatka z kamery -> ``LivePreview.render`` -> publikacja."""
        period = 1.0 / max(0.1, float(self.cfg.live.target_fps))
        last_id = -1
        while not self.stop.is_set():
            t0 = time.monotonic()
            frame, fid, _ = self.camera.wait_new(last_id, timeout=0.5)
            if frame is None or fid == last_id:
                if self.camera.error:
                    self.live = idle_status("blad_kamery")
                continue
            last_id = fid
            jpeg, self.live = self.preview.render(frame)
            with self.jpeg_cond:
                self.latest_jpeg = jpeg
                self.jpeg_id += 1
                self.jpeg_cond.notify_all()
            rest = period - (time.monotonic() - t0)
            if rest > 0:
                self.stop.wait(rest)

    def mjpeg_frames(self, max_frames: Optional[int] = None):
        sent = 0
        last = -1
        while not self.stop.is_set():
            with self.jpeg_cond:
                if self.jpeg_id == last:
                    self.jpeg_cond.wait(timeout=1.0)
                if self.jpeg_id == last or self.latest_jpeg is None:
                    continue
                jpeg, last = self.latest_jpeg, self.jpeg_id
            yield (f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n").encode()
            yield jpeg + b"\r\n"
            sent += 1
            if max_frames and sent >= max_frames:
                return

    def status(self) -> dict:
        cam = self.camera.status()
        upload_only = not (self.camera.available and cam["dostepna"])
        if self.camera.source.name == "none":
            msg = "Tryb tylko wgrywania zdjęć (kamera wyłączona w konfiguracji)."
        elif upload_only:
            msg = f"Kamera niedostępna - tryb tylko wgrywania zdjęć. {cam.get('blad') or ''}".strip()
        else:
            msg = ""
        if self.detector is None:
            msg = (msg + " " if msg else "") + f"UWAGA: model nie jest załadowany ({self.detector_error})."
        return {
            "wersja_aplikacji": __version__,
            "kamera": cam,
            "tylko_wgrywanie": upload_only,
            "komunikat": msg,
            "model": self.detector.model_info() if self.detector else None,
            "blad_modelu": self.detector_error,
            "prog": self.detector.conf_threshold if self.detector else self.cfg.model.conf_threshold,
            "tryb_oceny": {
                "kafelek": self.cfg.tiling.tile_size,
                "zakladka": self.cfg.tiling.overlap,
                "przejscie_calego_obrazu": self.cfg.tiling.full_pass,
            },
            "wymagane_id_czesci": self.cfg.server.require_part_id,
            "podglad": self.live,
            "ocena_w_toku": self.inspector.busy,
        }

    def shutdown(self) -> None:
        self.stop.set()
        with self.jpeg_cond:
            self.jpeg_cond.notify_all()
        if self.thread is not None:
            self.thread.join(timeout=3.0)
        self.camera.stop()


def _with_urls(d: dict) -> dict:
    out = dict(d)
    files = d.get("pliki") or {
        "oryginal": d.get("plik_oryginal", ""), "ramki": d.get("plik_ramki", ""), "json": d.get("plik_json", "")
    }
    out["url"] = {k: f"/wyniki/{v}" for k, v in files.items() if v}
    return out


def create_app(cfg: AppConfig, detector: Optional[Detector] = None, camera: Optional[Camera] = None,
               store: Optional[ResultStore] = None, load_model: bool = True):
    """Tworzy aplikację FastAPI. W testach można podać atrapę detektora / kamery."""
    import cv2
    from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
    from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
    from fastapi.staticfiles import StaticFiles

    detector_error: Optional[str] = None
    if detector is None and load_model:
        try:
            detector = load_detector(cfg, warmup=True)
        except Exception as e:  # noqa: BLE001 - aplikacja startuje także bez modelu (podgląd, komunikat)
            log.error("Nie udało się załadować modelu: %s", e)
            detector, detector_error = None, str(e)
    elif detector is None:
        detector_error = "model wyłączony"
    if camera is None:
        camera = Camera(make_source(cfg.camera, Path(cfg.base_dir)), cfg.camera.open_timeout_s)
    if store is None:
        sc = cfg.storage
        store = ResultStore(cfg.resolve(sc.results_dir), sc.csv_name, sc.jpeg_quality, sc.original_format)
    inspector = Inspector(detector, store, cfg.server.require_part_id, detector_error)
    state = AppState(cfg, inspector, camera)

    @asynccontextmanager
    async def lifespan(app):
        from starlette.concurrency import run_in_threadpool

        await run_in_threadpool(camera.start)
        state.start_live()
        log.info("Aplikacja gotowa: kamera=%s, model=%s", camera.status(), detector_error or "OK")
        yield
        await run_in_threadpool(state.shutdown)

    app = FastAPI(title="Kontrola lakieru", version=__version__, lifespan=lifespan)
    app.state.app_state = state
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    app.mount("/wyniki", StaticFiles(directory=str(store.root)), name="wyniki")

    def _inspect(load_image, part_id: Optional[str], source: str, upload_name: str = "") -> dict:
        """Adapter: błędy Oceny -> kody HTTP. ``load_image() -> (obraz, bajty_pliku|None)`` jest wołane
        dopiero po sprawdzeniu ID części."""
        try:
            pid = inspector.check_part_id(part_id)
            image, original_file = load_image()
            return _with_urls(inspector.inspect(image, pid, source, upload_name, original_file))
        except InvalidInspection as e:
            raise HTTPException(400, str(e)) from e
        except InspectionUnavailable as e:
            raise HTTPException(503, str(e)) from e

    @app.get("/")
    def index():
        return FileResponse(str(STATIC_DIR / "index.html"))

    @app.get("/api/status")
    def api_status():
        return state.status()

    @app.get("/api/live")
    def api_live():
        return state.live

    @app.get("/stream.mjpg")
    def stream(max_frames: Optional[int] = Query(None, ge=1)):
        if not camera.available:
            raise HTTPException(503, "Kamera niedostępna - tryb tylko wgrywania zdjęć.")
        return StreamingResponse(state.mjpeg_frames(max_frames),
                                 media_type=f"multipart/x-mixed-replace; boundary={BOUNDARY}",
                                 headers={"Cache-Control": "no-store"})

    @app.post("/api/freeze")
    def api_freeze(part_id: Optional[str] = Form(None)):
        def frozen_frame():
            if not camera.available:
                raise HTTPException(409, "Kamera niedostępna - użyj wgrywania zdjęcia.")
            frame, _, _ = camera.latest()
            if frame is None:
                raise HTTPException(409, "Brak klatki z kamery.")
            return frame.copy(), None

        return _inspect(frozen_frame, part_id, "kamera")

    @app.post("/api/upload")
    def api_upload(file: UploadFile = File(...), part_id: Optional[str] = Form(None)):
        def decoded_upload():
            limit = cfg.server.max_upload_mb * 1024 * 1024
            raw = file.file.read(limit + 1)
            if len(raw) > limit:
                raise HTTPException(413, f"Plik większy niż {cfg.server.max_upload_mb} MB.")
            size = image_size(raw)  # z nagłówka: za duże zdjęcie odrzucone BEZ dekodowania (RAM, czas)
            if size is None:
                raise HTTPException(400, "Nie udało się odczytać obrazu (obsługiwane: JPG, PNG, BMP, TIFF, WEBP).")
            inspector.check_image_size(*size)
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise HTTPException(400, "Nie udało się odczytać obrazu (obsługiwane: JPG, PNG, BMP, TIFF, WEBP).")
            return img, raw

        return _inspect(decoded_upload, part_id, "wgrane", file.filename or "")

    @app.get("/api/results")
    def api_results(limit: int = Query(20, ge=1, le=500)):
        return [_with_urls(r) for r in store.recent(limit)]

    @app.get("/api/results/{result_id}")
    def api_result(result_id: str):
        d = store.load(result_id)
        if d is None:
            return JSONResponse({"detail": "Nie znaleziono wyniku."}, status_code=404)
        return _with_urls(d)

    return app
