"""Aplikacja webowa operatora stanowiska (FastAPI + uvicorn, czysty HTML/CSS/JS bez budowania).

Działa na Jetsonie, obsługiwana z monitora podłączonego do Jetsona (przeglądarka -> http://127.0.0.1:8000).

Funkcje:
* podgląd na żywo (MJPEG) z ramkami i wskaźnikiem "wada / brak wady" (klatki NIE są zapisywane),
* pole ID części, przycisk "Zatrzymaj i oceń" (pełna rozdzielczość, kafelki - wynik wiążący i zapisany),
* wgrywanie zdjęcia (ta sama ścieżka co "Zatrzymaj i oceń"),
* panel wyniku i lista ostatnich ocen.

Dostęp do GPU jest serializowany (``Detector.gpu_lock``): pętla podglądu nie czeka na GPU, tylko pomija
klatkę, gdy trwa ocena.

UWAGA: ten moduł celowo NIE używa ``from __future__ import annotations`` - FastAPI odczytuje adnotacje
argumentów endpointów (UploadFile, Form) w czasie działania. Adnotacje są zgodne z Pythonem 3.8 (typing).
"""

import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

import numpy as np

from .. import __version__
from ..camera import Camera, make_source
from ..config import AppConfig
from ..drawing import draw_detections, encode_jpeg
from ..inference.detector import Detection, Detector, resize_long_side
from ..storage import InspectionRecord, ResultStore

log = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"
BOUNDARY = "klatka"


class AppState:
    def __init__(self, cfg: AppConfig, detector: Optional[Detector], detector_error: Optional[str],
                 camera: Camera, store: ResultStore):
        self.cfg = cfg
        self.detector = detector
        self.detector_error = detector_error
        self.camera = camera
        self.store = store
        self.eval_lock = threading.Lock()
        self.evaluating = threading.Event()
        self.stop = threading.Event()
        self.jpeg_cond = threading.Condition()
        self.latest_jpeg: Optional[bytes] = None
        self.jpeg_id = 0
        self.live = {"stan": "start", "wada": False, "liczba": 0, "fps": 0.0, "czas": 0.0}
        self.thread: Optional[threading.Thread] = None

    # ----------------------------------------------------------------------------- pętla podglądu
    def start_live(self) -> None:
        if not self.camera.available:
            self.live["stan"] = "brak_kamery"
            return
        self.thread = threading.Thread(target=self._live_loop, name="live-preview", daemon=True)
        self.thread.start()

    def _live_loop(self) -> None:
        lc = self.cfg.live
        period = 1.0 / max(0.1, float(lc.target_fps))
        last_id = -1
        fps = 0.0
        last_t = time.monotonic()
        while not self.stop.is_set():
            t0 = time.monotonic()
            frame, fid, _ = self.camera.wait_new(last_id, timeout=0.5)
            if frame is None or fid == last_id:
                if self.camera.error:
                    self.live["stan"] = "blad_kamery"
                continue
            last_id = fid
            dets: Optional[List[Detection]] = None
            stan = "podglad"
            if self.detector is None:
                stan = "brak_modelu"
            elif not lc.enabled:
                stan = "podglad_bez_detekcji"
            elif self.evaluating.is_set():
                stan = "ocena_w_toku"
            else:
                try:
                    dets = self.detector.detect(frame, mode="fast", blocking=False)
                except Exception as e:  # noqa: BLE001 - podgląd nie może zatrzymać aplikacji
                    log.exception("Błąd detekcji w podglądzie")
                    stan = f"blad_detekcji: {e}"
                if dets is None and stan == "podglad":
                    stan = "ocena_w_toku"
            small, scale = resize_long_side(frame, int(lc.stream_max_width))
            if dets is not None:
                scaled = [Detection(d.x1 / scale, d.y1 / scale, d.x2 / scale, d.y2 / scale, d.conf) for d in dets]
                img = draw_detections(small, scaled, copy=small is frame)
            else:
                banner = {"ocena_w_toku": "OCENA W TOKU...", "brak_modelu": "BRAK MODELU - tylko podglad"}.get(stan)
                img = draw_detections(small, [], banner=banner, copy=small is frame) if banner else small
            jpeg = encode_jpeg(img, lc.jpeg_quality)
            now = time.monotonic()
            dt = now - last_t
            last_t = now
            if dt > 0:
                fps = 0.8 * fps + 0.2 * (1.0 / dt) if fps else 1.0 / dt
            self.live = {
                "stan": stan,
                "wada": bool(dets),
                "liczba": len(dets) if dets is not None else 0,
                "fps": round(fps, 1),
                "czas": time.time(),
            }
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

    # ----------------------------------------------------------------------------- ocena (wiążąca)
    def evaluate(self, img: np.ndarray, mode: str, source: str, part_id: str, upload_name: str = "") -> dict:
        if self.detector is None:
            raise RuntimeError(f"Model nie jest załadowany: {self.detector_error}")
        with self.eval_lock:
            self.evaluating.set()
            try:
                t0 = time.perf_counter()
                dets = self.detector.detect(img, mode="tiled", blocking=True) or []
                ms = (time.perf_counter() - t0) * 1000.0
            finally:
                self.evaluating.clear()
            annotated = draw_detections(img, dets, decision=bool(dets))
            h, w = img.shape[:2]
            rec = InspectionRecord(
                detections=[d.to_dict() for d in dets],
                threshold=self.detector.conf_threshold,
                mode=mode,
                source=source,
                part_id=part_id,
                model=self.detector.model_info(),
                width=w,
                height=h,
                inference_ms=ms,
                upload_name=upload_name,
            )
            return self.store.save(img, annotated, rec)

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
            "ocena_w_toku": self.evaluating.is_set(),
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
    pliki = d.get("pliki") or {
        "oryginal": d.get("plik_oryginal", ""), "ramki": d.get("plik_ramki", ""), "json": d.get("plik_json", "")
    }
    out["url"] = {k: f"/wyniki/{v}" for k, v in pliki.items() if v}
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
        model_path = cfg.resolve(cfg.model.path)
        try:
            if not model_path.exists():
                raise FileNotFoundError(f"brak pliku {model_path}")
            cfg.model.path = str(model_path)
            detector = Detector.from_config(cfg.model, cfg.tiling)
            detector.backend.warmup(cfg.model.imgsz)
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
    state = AppState(cfg, detector, detector_error, camera, store)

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

    def _part_id(part_id: Optional[str]) -> str:
        pid = (part_id or "").strip()
        if cfg.server.require_part_id and not pid:
            raise HTTPException(400, "Wpisz ID części przed oceną.")
        if len(pid) > 100:
            raise HTTPException(400, "ID części jest za długie (maks. 100 znaków).")
        return pid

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
        pid = _part_id(part_id)
        if not camera.available:
            raise HTTPException(409, "Kamera niedostępna - użyj wgrywania zdjęcia.")
        frame, fid, _ = camera.latest()
        if frame is None:
            raise HTTPException(409, "Brak klatki z kamery.")
        try:
            data = state.evaluate(frame.copy(), "zatrzymaj_i_ocen", "kamera", pid)
        except RuntimeError as e:
            raise HTTPException(503, str(e)) from e
        return _with_urls(data)

    @app.post("/api/upload")
    def api_upload(file: UploadFile = File(...), part_id: Optional[str] = Form(None)):
        pid = _part_id(part_id)
        raw = file.file.read(cfg.server.max_upload_mb * 1024 * 1024 + 1)
        if len(raw) > cfg.server.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"Plik większy niż {cfg.server.max_upload_mb} MB.")
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(400, "Nie udało się odczytać obrazu (obsługiwane: JPG, PNG, BMP, TIFF).")
        try:
            data = state.evaluate(img, "wgrane_zdjecie", "wgrane", pid, upload_name=file.filename or "")
        except RuntimeError as e:
            raise HTTPException(503, str(e)) from e
        return _with_urls(data)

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
