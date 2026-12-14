from __future__ import annotations

import time

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from conftest import FakeBackend, write_img  # noqa: E402
from paintdefect.app.server import create_app  # noqa: E402
from paintdefect.camera import Camera, VideoSource  # noqa: E402
from paintdefect.config import load_app_config  # noqa: E402
from paintdefect.inference.detector import Detector  # noqa: E402


def frames_dir(tmp_path):
    d = tmp_path / "frames"
    for i in range(3):
        img = np.zeros((1500, 2000, 3), np.uint8)
        if i != 1:
            img[600:640, 300:1700] = 255  # rysa
        write_img(d / f"f{i}.png", img)
    return d


def make_cfg(tmp_path, source="video", video_path=None, require_part_id=True):
    return load_app_config(overrides={
        "camera.source": source,
        "camera.video.path": str(video_path or tmp_path / "brak"),
        "camera.video.fps": 30,
        "camera.open_timeout_s": 2,
        "storage.results_dir": str(tmp_path / "results"),
        "live.target_fps": 30,
        "server.require_part_id": require_part_id,
    })


def make_detector(cfg):
    return Detector(FakeBackend(), imgsz=1280, conf_threshold=cfg.model.conf_threshold,
                    tiling_params=cfg.tiling, model_path=None, model_version="test")


def wait_for(fn, timeout=5.0):
    t = time.time()
    while time.time() - t < timeout:
        v = fn()
        if v:
            return v
        time.sleep(0.05)
    raise AssertionError("timeout")


def test_app_with_video_source_and_fake_model(tmp_path):
    cfg = make_cfg(tmp_path, video_path=frames_dir(tmp_path))
    app = create_app(cfg, detector=make_detector(cfg))
    with TestClient(app) as c:
        r = c.get("/")
        assert r.status_code == 200 and "Zatrzymaj i oceń" in r.text
        assert c.get("/static/app.js").status_code == 200
        st = c.get("/api/status").json()
        assert st["tylko_wgrywanie"] is False and st["kamera"]["zrodlo"] == "video"
        assert st["prog"] == cfg.model.conf_threshold and st["model"]["wersja"] == "test"
        live = wait_for(lambda: (lambda j: j if j["stan"] == "podglad" else None)(c.get("/api/live").json()))
        assert "wada" in live and live["fps"] >= 0

        with c.stream("GET", "/stream.mjpg?max_frames=2") as r:
            assert r.status_code == 200
            assert r.headers["content-type"].startswith("multipart/x-mixed-replace")
            body = b"".join(r.iter_bytes())
        assert body.count(b"--klatka") == 2 and b"\xff\xd8" in body

        # Zatrzymaj i oceń - wymaga ID części
        assert c.post("/api/freeze", data={"part_id": ""}).status_code == 400
        r = c.post("/api/freeze", data={"part_id": "P001"})
        assert r.status_code == 200, r.text
        res = r.json()
        assert res["tryb"] == "zatrzymaj_i_ocen" and res["id_czesci"] == "P001"
        assert res["obraz"]["szerokosc"] == 2000 and res["decyzja"] in ("wada", "brak_wady")
        assert c.get(res["url"]["ramki"]).status_code == 200
        assert c.get(res["url"]["oryginal"]).status_code == 200

        # wgrane zdjęcie z wadą -> ta sama ścieżka (kafelki) i jedna scalona ramka rysy
        img = np.zeros((1500, 2000, 3), np.uint8)
        img[600:640, 300:1700] = 255
        import cv2

        ok, buf = cv2.imencode(".png", img)
        r = c.post("/api/upload", data={"part_id": "P002"}, files={"file": ("x.png", buf.tobytes(), "image/png")})
        assert r.status_code == 200, r.text
        up = r.json()
        assert up["decyzja"] == "wada" and up["liczba_wad"] == 1 and up["tryb"] == "wgrane_zdjecie"
        w = up["wykrycia"][0]
        assert (w["x1"], w["y1"], w["x2"], w["y2"]) == pytest.approx((300, 600, 1700, 640), abs=1)
        assert up["nazwa_wgranego_pliku"] == "x.png"
        assert (tmp_path / "results" / up["pliki"]["oryginal"]).read_bytes() == buf.tobytes()  # bajt w bajt

        r = c.post("/api/upload", data={"part_id": "P003"}, files={"file": ("x.txt", b"nie obraz", "text/plain")})
        assert r.status_code == 400

        hist = c.get("/api/results?limit=5").json()
        assert [h["id_czesci"] for h in hist] == ["P002", "P001"]
        one = c.get(f"/api/results/{up['id']}").json()
        assert one["id"] == up["id"]
        assert c.get("/api/results/20990101_000000_000").status_code == 404

    log = (tmp_path / "results" / "log.csv").read_text(encoding="utf-8").splitlines()
    assert len(log) == 3  # nagłówek + 2 oceny (klatki podglądu nie są zapisywane)


def test_app_starts_in_upload_only_mode_when_camera_fails(tmp_path):
    cfg = make_cfg(tmp_path, video_path=tmp_path / "nie_istnieje", require_part_id=False)
    app = create_app(cfg, detector=make_detector(cfg))
    with TestClient(app) as c:
        st = c.get("/api/status").json()
        assert st["tylko_wgrywanie"] is True
        assert "tylko wgrywania" in st["komunikat"] and st["kamera"]["blad"]
        assert c.get("/stream.mjpg").status_code == 503
        assert c.post("/api/freeze", data={}).status_code == 409
        import cv2

        ok, buf = cv2.imencode(".jpg", np.zeros((100, 100, 3), np.uint8))
        r = c.post("/api/upload", files={"file": ("a.jpg", buf.tobytes(), "image/jpeg")})
        assert r.status_code == 200 and r.json()["decyzja"] == "brak_wady"


def test_app_without_model_still_starts(tmp_path):
    cfg = make_cfg(tmp_path, source="none")
    cfg.model.path = str(tmp_path / "brak_modelu.engine")
    app = create_app(cfg)  # model nie istnieje -> brak detektora, ale aplikacja działa
    with TestClient(app) as c:
        st = c.get("/api/status").json()
        assert st["model"] is None and "model nie jest załadowany" in st["komunikat"]
        import cv2

        ok, buf = cv2.imencode(".jpg", np.zeros((10, 10, 3), np.uint8))
        r = c.post("/api/upload", data={"part_id": "X"}, files={"file": ("a.jpg", buf.tobytes(), "image/jpeg")})
        assert r.status_code == 503


def test_live_loop_yields_during_inspection(tmp_path):
    """Podgląd pomija detekcję, gdy trwa Ocena (blokujemy model tylko dla wątku Oceny)."""
    import threading

    gate = threading.Event()

    def fn(img, imgsz):
        from conftest import bright_boxes

        if threading.current_thread().name != "live-preview":
            gate.wait(5)
        return bright_boxes(img)

    cfg = make_cfg(tmp_path, video_path=frames_dir(tmp_path))
    det = Detector(FakeBackend(fn), imgsz=1280, conf_threshold=cfg.model.conf_threshold, tiling_params=cfg.tiling)
    cam = Camera(VideoSource(cfg.camera.video.path, fps=30), 2)
    app = create_app(cfg, detector=det, camera=cam)
    with TestClient(app) as c:
        wait_for(lambda: c.get("/api/live").json()["stan"] == "podglad")
        t = threading.Thread(target=lambda: c.post("/api/freeze", data={"part_id": "P9"}))
        t.start()
        try:
            wait_for(lambda: c.get("/api/live").json()["stan"] == "ocena_w_toku")
            assert c.get("/api/status").json()["ocena_w_toku"] is True
        finally:
            gate.set()
            t.join(10)
        wait_for(lambda: c.get("/api/live").json()["stan"] == "podglad")
        assert c.get("/api/results").json()[0]["id_czesci"] == "P9"


def test_too_large_upload_rejected_from_header_without_decoding(tmp_path, monkeypatch):
    import cv2

    cfg = make_cfg(tmp_path, source="none")
    cfg.tiling.max_tiles = 2
    be = FakeBackend()
    det = Detector(be, imgsz=1280, conf_threshold=cfg.model.conf_threshold, tiling_params=cfg.tiling)
    big = cv2.imencode(".png", np.zeros((3000, 3000, 3), np.uint8))[1].tobytes()  # 3 x 3 = 9 kafelków > 2
    small = cv2.imencode(".png", np.zeros((1000, 1000, 3), np.uint8))[1].tobytes()
    decoded = []
    real_imdecode = cv2.imdecode
    monkeypatch.setattr(cv2, "imdecode", lambda *a: decoded.append(1) or real_imdecode(*a))
    with TestClient(create_app(cfg, detector=det)) as c:
        r = c.post("/api/upload", data={"part_id": "P1"}, files={"file": ("duze.png", big, "image/png")})
        assert r.status_code == 400 and "za duże" in r.json()["detail"] and "3000x3000" in r.json()["detail"]
        assert decoded == [] and be.calls == []  # bez dekodowania i bez modelu
        assert c.get("/api/results").json() == []
        r = c.post("/api/upload", data={"part_id": "P2"}, files={"file": ("ok.png", small, "image/png")})
        assert r.status_code == 200 and decoded == [1]


def test_folder_test_endpoints_do_not_save(tmp_path):
    import cv2

    cfg = make_cfg(tmp_path, source="none")
    cfg.tiling.max_tiles = 2
    app = create_app(cfg, detector=make_detector(cfg))
    img = np.zeros((300, 400, 3), np.uint8)
    img[50:80, 100:200] = 255
    png = cv2.imencode(".png", img)[1].tobytes()
    with TestClient(app) as c:
        r = c.post("/api/test/image", files={"file": ("a.png", png, "image/png")})  # bez ID części
        assert r.status_code == 200
        d = r.json()
        assert d["decyzja"] == "wada" and d["liczba_wad"] == 1 and d["obraz"] == {"szerokosc": 400, "wysokosc": 300}
        big = cv2.imencode(".png", np.zeros((3000, 3000, 3), np.uint8))[1].tobytes()
        r = c.post("/api/test/image", files={"file": ("duze.png", big, "image/png")})
        assert r.status_code == 400 and "za duże" in r.json()["detail"]
        assert c.post("/api/test/image", files={"file": ("x.txt", b"nie", "text/plain")}).status_code == 400
        assert c.get("/api/results").json() == []  # test nie trafia do historii ocen
        body = {
            "names_file": "data.yaml", "names_text": "names: ['dirt', 'runs', 'scratch', 'water marks']\n",
            "entries": [
                {"name": "test/images/a.png", "result": d, "czas_s": 0.2,
                 "labels": "2 0.375 0.216667 0.25 0.1\n"},  # scratch dokładnie tam, gdzie wykrycie
                {"name": "test/images/b.png", "result": dict(d, decyzja="brak_wady", liczba_wad=0, wykrycia=[]),
                 "czas_s": 0.3, "labels": "1 0.5 0.5 0.2 0.2\n"},  # runs pominięty
                {"name": "test/images/c.png", "result": d, "czas_s": 0.25, "labels": "0 0.3 0.2 0.25 0.1\n"},
            ],
        }
        r = c.post("/api/test/score", json=body)
        assert r.status_code == 200, r.text
        s = r.json()
    assert [w["blad"] for w in s["wyniki"]] == ["", "pominieta_wada", "falszywy_alarm"]  # dirt = nie wada
    assert s["metryki"]["recall"] == 0.5 and s["metryki"]["fp_boxes"] == 1
    assert "1 z 2" in s["podsumowanie"]
    assert not (tmp_path / "results" / "log.csv").exists()
