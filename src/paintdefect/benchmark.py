"""Test całego folderu zdjęć na DZIAŁAJĄCEJ aplikacji: czas reakcji i trafność (jak często się myli).

Każde zdjęcie jest wysyłane tak, jak wgrywa je operator (``/api/upload``), więc mierzony czas obejmuje
wszystko: przesłanie, sprawdzenie, Ocenę kafelkową z Progiem z configu, Decyzję i zapis wyniku.
Jeśli zdjęcia mają etykiety YOLO, wynik jest porównywany z prawdą według zasad projektu (Q24):
wada z etykiety jest trafiona, gdy jakaś ramka aplikacji ma z nią IoU >= 0.3.

Wysyłanie jest wstrzykiwane (``send``) - w testach zastępuje je klient testowy FastAPI. Panel „Test folderu”
w aplikacji webowej wysyła zdjęcia sam (przeglądarka), a trafność liczy ``score`` - tą samą funkcją ``run``.
"""

from __future__ import annotations

import csv
import statistics
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import yaml

from . import DEFECT_CLASS_NAME
from .data.dataset import YoloDataset
from .data.remap import ClassMapper, normalize_name
from .data.yolo_io import LabelBox, list_images, parse_label_line
from .metrics import Metrics, compute_metrics, match_masks

# send(ścieżka zdjęcia) -> (odpowiedź aplikacji jako słownik, czas w sekundach)
Sender = Callable[[Path], Tuple[dict, float]]


@dataclass
class Item:
    image: Path
    labels: Optional[List[LabelBox]] = None  # None = zdjęcie bez etykiet (tylko pomiar czasu)


@dataclass
class ImageResult:
    obraz: str
    czas_s: float  # całe żądanie widziane przez klienta (przesłanie + Ocena + zapis)
    czas_oceny_ms: float  # sama detekcja po stronie aplikacji
    decyzja: str
    wykrycia: int
    wady_w_etykiecie: Optional[int] = None
    trafione: Optional[int] = None
    falszywe_ramki: Optional[int] = None
    blad: str = ""  # "pominieta_wada" | "falszywy_alarm" | "niepelne_trafienie" | ""
    # do podglądu (nie do CSV): wady z etykiety w pikselach + czy trafione; czy każde wykrycie trafia wadę
    etykiety: Optional[List[dict]] = field(default=None, metadata={"csv": False})
    wykrycia_trafne: Optional[List[bool]] = field(default=None, metadata={"csv": False})


CSV_FIELDS = [f.name for f in fields(ImageResult) if f.metadata.get("csv", True)]


def mapper_for(names: Sequence[str]) -> ClassMapper:
    """Zbiór po remapie (jedna klasa ``wada``) albo oryginalny Roboflow (scratch/runs = wada)."""
    if [normalize_name(n) for n in names] == [normalize_name(DEFECT_CLASS_NAME)]:
        return ClassMapper(keep={DEFECT_CLASS_NAME: DEFECT_CLASS_NAME}, drop=())
    return ClassMapper()


def load_items(folder: Path, split: Optional[str] = None, limit: Optional[int] = None) -> List[Item]:
    """Zbiór YOLO (z ``data.yaml``) -> zdjęcia z etykietami; zwykły folder zdjęć -> bez etykiet."""
    folder = Path(folder)
    if any((folder / f).exists() for f in ("data.yaml", "data.yml", "obj.names")):
        ds = YoloDataset(folder)
        mapper = mapper_for(ds.names)
        index_map = mapper.build_index_map(ds.names)
        items = [Item(s.image, mapper.remap(s.boxes, index_map, None, ds.names))
                 for s in ds.samples(split if ds.is_split else None)]
    else:
        items = [Item(p) for p in list_images(folder, recursive=True)]
    if not items:
        raise FileNotFoundError(f"Brak zdjęć w {folder}" + (f" (podział {split})" if split else ""))
    return items[:limit] if limit else items


def parse_names(filename: str, text: str) -> List[str]:
    """Nazwy klas z ``data.yaml`` (lista albo słownik) albo z ``obj.names`` (CVAT, jedna nazwa w linii)."""
    if filename.lower().endswith(".names"):
        return [n.strip() for n in text.splitlines() if n.strip()]
    names = (yaml.safe_load(text) or {}).get("names")
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names, key=lambda k: int(k))]
    if isinstance(names, list):
        return [str(n) for n in names]
    raise ValueError(f"{filename}: brak listy 'names'")


def labels_from_text(text: str, names: Optional[List[str]]) -> List[LabelBox]:
    """Etykiety YOLO z tekstu pliku .txt, przemapowane na Wadę jak w ``load_items`` (bez nazw klas: każda
    ramka to Wada)."""
    boxes = [b for b in (parse_label_line(line) for line in text.splitlines()) if b is not None]
    if names is None:
        return [LabelBox(0, b.cx, b.cy, b.w, b.h) for b in boxes]
    mapper = mapper_for(names)
    return mapper.remap(boxes, mapper.build_index_map(names), None, names)


@dataclass
class Entry:
    """Zdjęcie ocenione przez przeglądarkę (panel Test folderu)."""

    name: str
    result: dict  # odpowiedź /api/test/image
    czas_s: float
    labels: Optional[str] = None  # treść pliku .txt; None = bez etykiet, "" = zdjęcie bez wad


def score(entries: Sequence[Entry], names_file: str = "", names_text: str = "", iou_thr: float = 0.3
          ) -> Tuple[List[ImageResult], Optional[Metrics]]:
    """Trafność i czas dla wyników zebranych w przeglądarce - ta sama ``run`` co w skrypcie."""
    names = parse_names(names_file, names_text) if names_text else None
    items = [Item(Path(e.name), None if e.labels is None else labels_from_text(e.labels, names)) for e in entries]
    if any(i.labels is None for i in items) and any(i.labels is not None for i in items):
        items = [Item(i.image, i.labels if i.labels is not None else []) for i in items]  # brak .txt = negatyw
    by_name = {e.name: e for e in entries}
    return run(items, lambda p: (by_name[str(p)].result, by_name[str(p)].czas_s), iou_thr)


def _pixels(labels: List[LabelBox], w: int, h: int) -> np.ndarray:
    return np.array([(x1 * w, y1 * h, x2 * w, y2 * h) for x1, y1, x2, y2 in (b.xyxy_norm() for b in labels)],
                    dtype=np.float64).reshape(-1, 4)


def run(items: Sequence[Item], send: Sender, iou_thr: float = 0.3,
        progress: Optional[Callable[[int, int, ImageResult], None]] = None) -> Tuple[List[ImageResult],
                                                                                    Optional[Metrics]]:
    results: List[ImageResult] = []
    gts, preds = [], []
    for i, it in enumerate(items, 1):
        res, secs = send(it.image)
        boxes = np.array([[d["x1"], d["y1"], d["x2"], d["y2"]] for d in res["wykrycia"]],
                         dtype=np.float64).reshape(-1, 4)
        r = ImageResult(it.image.name, secs, float(res.get("czas_oceny_ms", 0.0)), res["decyzja"], len(boxes))
        if it.labels is not None:
            # wymiary z odpowiedzi = obraz dokładnie taki, jaki oceniła aplikacja (z obrotem EXIF)
            gt = _pixels(it.labels, res["obraz"]["szerokosc"], res["obraz"]["wysokosc"])
            hit, ok = match_masks(gt, boxes, iou_thr)
            r.wady_w_etykiecie, r.trafione, r.falszywe_ramki = len(hit), int(hit.sum()), int((~ok).sum())
            r.etykiety = [{"x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3], "trafiona": bool(h)}
                          for b, h in zip(gt.tolist(), hit)]
            r.wykrycia_trafne = [bool(v) for v in ok]
            if len(hit) and res["decyzja"] != "wada":
                r.blad = "pominieta_wada"
            elif not len(hit) and res["decyzja"] == "wada":
                r.blad = "falszywy_alarm"
            elif hit.sum() < len(hit):
                r.blad = "niepelne_trafienie"
            gts.append(gt)
            preds.append(boxes)
        results.append(r)
        if progress:
            progress(i, len(items), r)
    metrics = compute_metrics(gts, preds, iou_thr=iou_thr) if gts else None
    return results, metrics


def _pct(v: float) -> str:
    return "-" if v != v else f"{100 * v:.1f} %"  # NaN -> "-"


def summary(results: Sequence[ImageResult], metrics: Optional[Metrics]) -> str:
    lines = [f"Zdjęć: {len(results)}"]
    # pierwsze żądanie zawiera rozgrzewkę (inicjalizacja GPU/silnika) - podane osobno
    timed = results[1:] if len(results) > 1 else results
    t = sorted(r.czas_s for r in timed)
    srv = [r.czas_oceny_ms for r in timed]
    p95 = t[min(len(t) - 1, int(round(0.95 * (len(t) - 1))))]
    lines += [
        "",
        "CZAS REAKCJI (od wysłania zdjęcia do wyniku; bez pierwszego - rozgrzewka "
        f"{results[0].czas_s:.2f} s):",
        f"  średnio {statistics.mean(t):.2f} s | mediana {statistics.median(t):.2f} s | "
        f"95 % zdjęć <= {p95:.2f} s | najdłużej {t[-1]:.2f} s",
        f"  w tym sama detekcja: średnio {statistics.mean(srv) / 1000:.2f} s",
    ]
    if metrics is None:
        lines += ["", "Brak etykiet - trafności nie da się policzyć (tylko czas)."]
        return "\n".join(lines)
    missed = [r.obraz for r in results if r.blad == "pominieta_wada"]
    alarms = [r.obraz for r in results if r.blad == "falszywy_alarm"]
    partial = [r.obraz for r in results if r.blad == "niepelne_trafienie"]
    lines += [
        "",
        "JAK CZĘSTO SIĘ MYLI (Decyzja na zdjęciu):",
        f"  zdjęcia z wadą uznane za BRAK WADY (najgorszy błąd): {len(missed)} z {metrics.defect_images}"
        f"  ({_pct(1 - metrics.image_recall)})",
        f"  zdjęcia bez wady uznane za WADĘ (fałszywy alarm):   {len(alarms)} z {metrics.clean_images}"
        f"  ({_pct(metrics.image_false_alarm_rate)})",
        "",
        "RAMKI (IoU >= 0.3, jak w ewaluacji projektu):",
        f"  znalezione wady: {metrics.gt_hit} z {metrics.n_gt}  (recall wad {_pct(metrics.recall)}, cel >= 95 %)",
        f"  ramki bez wady (fałszywe): {metrics.fp_boxes}, średnio {metrics.fp_per_image:.2f} na zdjęcie",
        f"  zdjęcia z wadą, na których części wad nie zaznaczono: {len(partial)}",
    ]
    for title, names in (("Pominięte wady", missed), ("Fałszywe alarmy", alarms), ("Niepełne trafienia", partial)):
        if names:
            lines.append(f"  {title}: " + ", ".join(names[:10]) + (" ..." if len(names) > 10 else ""))
    return "\n".join(lines)


def save_csv(results: Sequence[ImageResult], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in results:
            w.writerow(asdict(r))
