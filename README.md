# DAMAGEDETECTION - wykrywanie wad lakieru

Wewnętrzne narzędzie dla stanowiska kontroli jakości w lakierni: wykrywa wady powłoki lakierniczej na
zdjęciach i zaznacza każdą ramką. Jedna klasa: **`wada`** (rysy, zacieki, wgniecenia i inne wady powłoki;
woda, kurz leżący na powierzchni, odciski palców, smugi i odbicia **nie** są wadą).

* trening: Ultralytics YOLO (domyślnie `yolo11s`, imgsz 1280) na stacji z RTX 4090,
* działanie: NVIDIA Jetson (TensorRT FP16) z kamerą Arducam B0249 (IMX477, 12,3 Mpx, CSI),
* aplikacja operatora: lokalna strona WWW (FastAPI) - podgląd na żywo, „Zatrzymaj i oceń”, wgrywanie zdjęć,
  zapis wyników.

Słownik domeny: [`CONTEXT.md`](CONTEXT.md) · decyzje projektowe: [`docs/decyzje.md`](docs/decyzje.md) · zasady oznaczania w CVAT:
[`docs/zasady-oznaczania.md`](docs/zasady-oznaczania.md) · plan etapów: [`docs/plan-etapow.md`](docs/plan-etapow.md) ·
instalacja na Jetsonie: [`docs/jetson.md`](docs/jetson.md).

## Jak to działa

| Tryb | Kiedy | Co robi |
|---|---|---|
| **Podgląd na żywo** | ciągle, ~10 FPS | klatka pomniejszona do 1280 px, jedno przejście modelu, ramki + wskaźnik „wada / brak wady”. Orientacyjny, **nie jest zapisywany**. |
| **Zatrzymaj i oceń** | przycisk / wgrane zdjęcie | klatka w pełnej rozdzielczości (4032×3040) cięta na kafelki 1280 px z 20 % zakładki + przejście całego obrazu; wykrycia scalane (NMS + łączenie fragmentów długiej rysy na szwach kafelków). **Wynik wiążący**, zapisywany: oryginał, obraz z ramkami, JSON, wiersz w `results/log.csv`. |

Próg pewności jest **niski i stały** (`configs/app.yaml` → `model.conf_threshold`), ustala go doktorant
przeglądem progów (`scripts/evaluate.py --sweep`: najwyższy próg z recall wad ≥ 95 %). Operator widzi go
tylko do odczytu.

## Struktura repozytorium

```
configs/app.yaml            konfiguracja aplikacji (model, próg, kafelki, kamera, zapis)
configs/train.yaml          konfiguracja treningu (model, imgsz, augmentacje)
src/paintdefect/
  config.py                 wczytywanie configs/app.yaml
  boxes.py                  IoU, NMS, operacje na ramkach
  data/dataset.py           Zbiór YOLO: odczyt (YoloDataset) i zapis (DatasetWriter) - układ folderów w jednym miejscu
  data/yolo_io.py           format linii etykiet YOLO, poligony -> ramki, data.yaml
  data/remap.py             remap klas na 'wada', scalanie kopii, przygotowanie zbioru Roboflow
  data/tiles.py             kafelkowany zbiór treningowy
  data/augment.py           "przemalowanie" zdjęć na inny kolor lakieru
  data/split_by_part.py     podział własnych zdjęć wg ID części
  inference/detector.py     detektor YOLO (tryby fast / tiled)
  inference/tiling.py       siatka kafelków, scalanie wykryć
  camera.py                 źródła obrazu csi / usb / video / none + wątek kamery
  inspection.py             Ocena: reguły ID części, detekcja kafelkowa, decyzja, zapis
  storage.py                zapis wyników (obrazy, JSON, CSV)
  metrics.py, evaluation.py metryki Q24 i przegląd progów
  training.py               łączenie zbiorów, parametry treningu
  app/server.py, app/static aplikacja operatora (FastAPI + HTML/CSS/JS) - adapter HTTP
scripts/
  prepare_roboflow.py       eksport Roboflow -> zbiór 'wada'
  make_tiles.py             zbiór z kafelków
  split_by_part.py          podział zdjęć z CVAT wg części
  train.py                  trening (RTX 4090)
  export_tensorrt.py        eksport do TensorRT FP16 (na Jetsonie)
  evaluate.py               recall wad, FP/obraz, przegląd progów, mAP
  run_app.py                uruchomienie aplikacji
  check_jetson.sh           diagnostyka Jetsona i kamery
  benchmark_app.py          test folderu zdjęć na działającej aplikacji: czas reakcji i błędy
  start_app.sh, stop_app.sh uruchomienie / zatrzymanie aplikacji (używane przez skrót na pulpicie)
  install_desktop.sh        skróty „Kontrola lakieru” na pulpicie i w menu
tests/                      testy pytest (bez GPU, kamery, sieci i wag)
docs/                       dokumentacja
pakiet_lakier_v2.zip        wcześniejszy pakiet (audyt zbioru, oczyszczone dane, model próbny 4-klasowy)
```

## Szybki start - stacja treningowa (RTX 4090)

Python 3.10-3.12, sterownik NVIDIA.

```bash
git clone https://github.com/hazgikokosik-collab/DAMAGEDETECTION.git
cd DAMAGEDETECTION
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # wg pytorch.org
pip install -r requirements-train.txt
pip install -e .
python -c "import torch; print(torch.cuda.is_available())"   # True
```

1. **Dane** - eksport YOLO z Roboflow (fork bez resize, format „YOLOv8”) rozpakowany np. do `datasets/raw/rf`:

   ```bash
   python scripts/prepare_roboflow.py --src datasets/raw/rf --out datasets/roboflow_wada
   ```

   albo pobranie przez API (klucz tylko w zmiennej środowiskowej, nigdy w kodzie):

   ```bash
   export ROBOFLOW_API_KEY=...
   python scripts/prepare_roboflow.py --download --workspace <workspace> --project final-year-car-paint-defect --version <nr> --src datasets/raw/rf --out datasets/roboflow_wada
   ```

   Gdy jest tylko wersja rozciągnięta 640×640: dodaj `--restore-aspect 1.5` (proporcje oryginałów 3:2 - sprawdź).
   Można też od razu użyć oczyszczonego zbioru z paczki: rozpakuj `pakiet_lakier_v2.zip` i podaj
   `--src <rozpakowane>/dane_oczyszczone`.

2. **Kafelki** (gdy zdjęcia są większe niż 1280 px - fork bez resize, własne zdjęcia 12 Mpx):

   ```bash
   python scripts/make_tiles.py --src datasets/roboflow_wada --out datasets/roboflow_wada_tiles
   ```

3. **Trening** (parametry w `configs/train.yaml`, nadpisania z CLI):

   ```bash
   python scripts/train.py --data datasets/roboflow_wada --name wada_yolo11s_1280
   python scripts/train.py --data datasets/roboflow_wada --model yolo11m.pt --name wada_yolo11m_1280
   ```

   Wagi trafiają do `weights/<nazwa>_best.pt` (+ `.json` z sha256 i parametrami).

4. **Ewaluacja i wybór progu**:

   ```bash
   python scripts/evaluate.py --model weights/wada_yolo11s_1280_best.pt --data datasets/roboflow_wada --split test --mode tiled --sweep --map
   ```

   Najwyższy próg z recall wad ≥ 95 % → `configs/app.yaml` (`model.conf_threshold`).

5. **Własne zdjęcia z CVAT** (nazwy `<IDczęści>_<nr>.jpg`):

   ```bash
   python scripts/split_by_part.py --src datasets/raw/cvat --out datasets/wlasne_split --part-regex "^(?P<part>[^_]+)_"
   python scripts/make_tiles.py --src datasets/wlasne_split --out datasets/wlasne_tiles
   python scripts/train.py --data datasets/roboflow_wada datasets/wlasne_tiles --name wada_rf_wlasne
   ```

## Szybki start - Jetson

Szczegóły i rozwiązywanie problemów: [`docs/jetson.md`](docs/jetson.md).

```bash
bash scripts/check_jetson.sh                       # model płytki, JetPack, CUDA/TensorRT, test kamery CSI
python3 -m venv --system-site-packages ~/venv-lakier && source ~/venv-lakier/bin/activate
# PyTorch + torchvision: koła NVIDIA dla Twojego JetPacka (NIE z PyPI) - docs/jetson.md
pip install -r requirements-jetson.txt
pip uninstall -y opencv-python opencv-python-headless   # używamy OpenCV z JetPacka (GStreamer)
python3 scripts/export_tensorrt.py --model weights/wada_yolo11s_1280_best.pt --imgsz 1280
# configs/app.yaml: model.path = weights/wada_yolo11s_1280_best.engine
python3 scripts/run_app.py
```

Przeglądarka na monitorze Jetsona: <http://127.0.0.1:8000>. Skrót na pulpicie (start + zatrzymanie):
`bash scripts/install_desktop.sh` - szczegóły w `docs/jetson.md` (7b). Gdy kamera nie działa, aplikacja i tak
startuje - w trybie „tylko wgrywanie zdjęć” z komunikatem.

Test całego folderu na działającej aplikacji (czas reakcji, pominięte wady, fałszywe alarmy):
`python3 scripts/benchmark_app.py --data <zbiór lub folder zdjęć>` - szczegóły w `docs/jetson.md` (7a).

## Praca na PC bez kamery i bez Jetsona

Źródło `video` czyta plik wideo albo folder ze zdjęciami:

```bash
python scripts/run_app.py --source video --video-path datasets/roboflow_wada/test/images --model weights/wada_yolo11s_1280_best.pt --device cpu
```

Model 4-klasowy z `pakiet_lakier_v2.zip` też działa - w `configs/app.yaml` ustaw `model.imgsz: 640` oraz
`model.defect_classes: [scratch, runs]`.

## Testy i lint

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

Testy nie potrzebują GPU, kamery, sieci ani wag (model jest zastępowany atrapą). CI (GitHub Actions)
uruchamia lint i testy na Pythonie 3.8 i 3.11.

## Licencja danych

Zbiór „Final Year Car Paint Defect” (Roboflow Universe, `poli-h7nww`) - licencja CC BY 4.0, wymaga
podania źródła w publikacjach/sprawozdaniach.
