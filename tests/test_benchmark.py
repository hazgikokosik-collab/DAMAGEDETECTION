from __future__ import annotations

import time

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from conftest import FakeBackend, write_img  # noqa: E402
from paintdefect.app.server import create_app  # noqa: E402
from paintdefect.benchmark import load_items, run, save_csv, summary  # noqa: E402
from paintdefect.config import load_app_config  # noqa: E402
from paintdefect.data import yolo_io  # noqa: E402
from paintdefect.data.yolo_io import LabelBox  # noqa: E402
from paintdefect.inference.detector import Detector  # noqa: E402


def roboflow_like(tmp_path):
    """Zbiór jak eksport Roboflow (4 klasy). FakeBackend wykrywa jasne prostokąty."""
    ds = tmp_path / "rf"
    (ds).mkdir()
    (ds / "data.yaml").write_text("names: ['dirt', 'runs', 'scratch', 'water marks']\n")

    def add(name, bright, labels):
        img = np.zeros((300, 400, 3), np.uint8)
        if bright:
            y1, x1, y2, x2 = bright
            img[y1:y2, x1:x2] = 255
        write_img(ds / "test" / "images" / f"{name}.png", img)
        yolo_io.write_labels(ds / "test" / "labels" / f"{name}.txt", labels)

    box = LabelBox.from_xyxy_norm
    add("a_wada_znaleziona", (50, 100, 80, 200), [box(2, 100 / 400, 50 / 300, 200 / 400, 80 / 300)])  # scratch
    add("b_wada_pominieta", None, [box(1, 0.1, 0.1, 0.3, 0.3)])  # runs, model nic nie widzi
    add("c_brud_alarm", (10, 10, 40, 40), [box(0, 10 / 400, 10 / 300, 40 / 400, 40 / 300)])  # dirt = nie wada
    add("d_czyste", None, [])
    return ds


def test_folder_benchmark_against_running_app(tmp_path):
    cfg = load_app_config(overrides={"camera.source": "none", "storage.results_dir": str(tmp_path / "res")})
    det = Detector(FakeBackend(), imgsz=640, conf_threshold=0.5, tiling_params=cfg.tiling)
    items = load_items(roboflow_like(tmp_path), "test")
    assert [len(i.labels) for i in items] == [1, 1, 0, 0]  # dirt usunięty jak w prepare_roboflow
    with TestClient(create_app(cfg, detector=det)) as c:
        def send(path):
            t0 = time.perf_counter()
            r = c.post("/api/upload", data={"part_id": f"TEST-{path.stem}"},
                       files={"file": (path.name, path.read_bytes(), "image/png")})
            assert r.status_code == 200, r.text
            return r.json(), time.perf_counter() - t0

        results, m = run(items, send)
        saved = c.get("/api/results?limit=10").json()
    assert [r.blad for r in results] == ["", "pominieta_wada", "falszywy_alarm", ""]
    assert m.n_gt == 2 and m.gt_hit == 1 and m.recall == 0.5
    assert m.defect_images == 2 and m.clean_images == 2 and m.image_false_alarm_rate == 0.5
    assert len(saved) == 4 and saved[0]["id_czesci"].startswith("TEST-")
    text = summary(results, m)
    assert "1 z 2" in text and "b_wada_pominieta" in text and "c_brud_alarm" in text
    # dane do podglądu: która wada z etykiety trafiona, które wykrycie fałszywe
    assert [g["trafiona"] for g in results[0].etykiety] == [True] and results[0].wykrycia_trafne == [True]
    assert [g["trafiona"] for g in results[1].etykiety] == [False]
    assert results[2].etykiety == [] and results[2].wykrycia_trafne == [False]
    save_csv(results, tmp_path / "wynik.csv")
    lines = (tmp_path / "wynik.csv").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5 and "etykiety" not in lines[0] and "wykrycia_trafne" not in lines[0]


def test_plain_folder_gives_time_only(tmp_path):
    for i in range(3):
        write_img(tmp_path / "zdj" / f"{i}.png", np.zeros((50, 60, 3), np.uint8))
    items = load_items(tmp_path / "zdj")
    assert len(items) == 3 and all(i.labels is None for i in items)
    resp = {"wykrycia": [], "decyzja": "brak_wady", "czas_oceny_ms": 5.0, "obraz": {"szerokosc": 60, "wysokosc": 50}}
    results, m = run(items, lambda p: (resp, 0.1))
    assert m is None and "tylko czas" in summary(results, m)
