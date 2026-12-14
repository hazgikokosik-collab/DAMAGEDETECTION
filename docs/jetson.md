# Instalacja i uruchomienie na Jetsonie

> Nic z tego nie zostało sprawdzone na prawdziwym Jetsonie - kod był testowany na PC (CPU, Python 3.8 i 3.13).
> Wyniki pierwszego uruchomienia zapisz w `docs/plan-etapow.md`.

## 0. Diagnostyka

```bash
bash scripts/check_jetson.sh
```

Skrypt pokazuje model płytki, wersję L4T/JetPack, Pythona, CUDA/TensorRT, OpenCV (czy ma GStreamer),
urządzenia `/dev/video*` i próbuje zrobić jedną klatkę z kamery CSI do `/tmp/test_kamery_csi.jpg`.
Wypisuje też tryby (rozdzielczość, FPS), które zgłasza sterownik kamery. Przy błędzie podpowiada, co zrobić
(sterownik IMX477, `nvargus-daemon`, plan B - kamera USB). Test domyślnie używa trybu 4032×3040 @ 15 FPS
(jak `camera.csi` w `configs/app.yaml`); inny tryb:

```bash
CSI_WIDTH=1920 CSI_HEIGHT=1080 CSI_FPS=30 bash scripts/check_jetson.sh
```

| L4T | JetPack | Python | Uwagi |
|---|---|---|---|
| R32.x | 4.x | 3.6 | za stary dla tego projektu (Nano / Xavier NX bez aktualizacji) |
| R35.x | 5.x | 3.8 | Xavier / Orin |
| R36.x | 6.x | 3.10 | Orin |

## 1. Pakiety systemowe

```bash
sudo apt update
sudo apt install -y python3-pip python3-venv python3-opencv gstreamer1.0-tools v4l-utils
```

`python3-opencv` z JetPacka ma obsługę GStreamera (potrzebna dla `nvarguscamerasrc`).

## 2. Środowisko Pythona

Środowisko wirtualne **z dostępem do pakietów systemowych** (OpenCV i TensorRT z JetPacka):

```bash
python3 -m venv --system-site-packages ~/venv-lakier
source ~/venv-lakier/bin/activate
pip install -U pip
```

## 3. PyTorch od NVIDIA

Nie instaluj `torch` z PyPI - nie ma CUDA dla Jetsona. Użyj koła NVIDIA dla swojej wersji JetPacka:
<https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html>
(oraz pasujący `torchvision` - przewodnik Ultralytics: <https://docs.ultralytics.com/guides/nvidia-jetson/>).
Najprostsza alternatywa: gotowy obraz Docker Ultralytics dla danej wersji JetPacka (opisany w tym samym
przewodniku).

Sprawdzenie: `python3 -c "import torch; print(torch.cuda.is_available())"` → `True`.

## 4. Pakiety projektu

```bash
cd ~/DAMAGEDETECTION
pip install -r requirements-jetson.txt
# ultralytics ciągnie pip-owy opencv-python BEZ GStreamera, który przesłania systemowy - usuń go:
pip uninstall -y opencv-python opencv-python-headless
python3 -c "import cv2; print(cv2.__file__)"   # powinno wskazywać /usr/lib/python3/dist-packages/...
bash scripts/check_jetson.sh                    # sekcja Python: OpenCV z GStreamer YES
```

Na JetPacku 5 (Python 3.8) pip sam wybierze ostatnie wersje FastAPI/numpy wspierające 3.8.

## 5. Tryb maksymalnej wydajności

```bash
sudo nvpmodel -q          # bieżący tryb
sudo nvpmodel -m 0        # MAXN (numer trybu zależy od modułu - sprawdź nvpmodel -q --verbose)
sudo jetson_clocks
```

## 6. Model: eksport do TensorRT (na tym Jetsonie)

Skopiuj `weights/<nazwa>_best.pt` ze stacji treningowej, potem:

```bash
python3 scripts/export_tensorrt.py --model weights/wada_yolo11s_1280_best.pt --imgsz 1280 \
    --check-images datasets/roboflow_wada/test/images
```

* Eksport potrzebuje pakietów `onnx`/`onnxslim` - Ultralytics instaluje je sam przy pierwszym eksporcie
  (wymaga internetu).
* Silnik działa tylko na tym urządzeniu i tej wersji TensorRT. Po aktualizacji JetPacka - eksport od nowa.
* `imgsz` silnika jest stały - musi być równy `model.imgsz` w `configs/app.yaml`.

W `configs/app.yaml` ustaw `model.path` na plik `.engine` i `model.version`.

## 7. Uruchomienie aplikacji

```bash
source ~/venv-lakier/bin/activate
python3 scripts/run_app.py
```

Na monitorze Jetsona otwórz przeglądarkę: `http://127.0.0.1:8000`.

Bez kamery (np. przy problemach ze sterownikiem): `python3 scripts/run_app.py --source none` (tylko
wgrywanie zdjęć) albo `--source usb --usb-index 0`.

## 7a. Test całego folderu: czas reakcji i jak często się myli

**W aplikacji webowej:** panel „Test folderu” na dole strony. Wybierz folder (np. wypakowany
`datasets/dane_v1_bez_scalania` - zbiór z podziałami: wybierz `test`), kliknij „Start testu”. Na żywo widać czas
i Decyzję dla każdego zdjęcia, na końcu podsumowanie (czas reakcji, pominięte wady, fałszywe alarmy, recall wad)
i przycisk „Pobierz CSV”. Kliknięcie wiersza otwiera **podgląd zdjęcia z ramkami**: ramki modelu (czerwone =
trafiają wadę, fioletowe = fałszywe) i wady z etykiety (zielone = znalezione, żółte = POMINIĘTE); strzałki ←/→
przechodzą między zdjęciami, „Zapisz obraz” pobiera zdjęcie z ramkami. Zdjęcia testowe NIE są zapisywane
w historii ocen - podgląd działa do odświeżenia strony. Etykiety (`labels/*.txt` +
`data.yaml` albo `obj.names`) są opcjonalne - bez nich test mierzy tylko czas.

**Z terminala** (to samo, ale każde zdjęcie zapisywane jak zwykła Ocena z ID `TEST-...`):

Przy działającej aplikacji (w drugim terminalu) `scripts/benchmark_app.py` wgrywa po kolei wszystkie zdjęcia
z folderu (tak jak operator) i podsumowuje czas odpowiedzi oraz - gdy są etykiety - błędy Decyzji
(pominięte wady, fałszywe alarmy) i recall wad (IoU >= 0,3).

```bash
unzip -q -o pakiet_lakier_v2.zip 'dane_v1_bez_scalania/*' -d datasets/
python3 scripts/benchmark_app.py --data datasets/dane_v1_bez_scalania --split test
```

* `dane_v1_bez_scalania/test` (32 zdjęcia) to zbiór, którego model próbny NIE widział przy treningu.
* Zdjęcia Roboflow mają 640×640 - to mierzy szybkość modelu, ale nie czas Oceny pełnej klatki z kamery
  (12 Mpx = 12 kafelków + przejście całości). Czas dla prawdziwych zdjęć: folder zdjęć z kamery, np.
  `python3 scripts/benchmark_app.py --data ~/zdjecia_testowe` (bez etykiet = tylko czas).
* Każde zdjęcie jest zapisywane jak zwykła Ocena (ID części `TEST-...`). Wynik dla każdego zdjęcia:
  `runs/benchmark/<data>.csv`.

## 7b. Skrót na pulpicie

Raz, w terminalu (z opcjami, z jakimi ma startować aplikacja):

```bash
bash scripts/install_desktop.sh --config configs/app_probny.yaml --source none
```

Na pulpicie (i w menu aplikacji) pojawią się dwie ikony:

* **Kontrola lakieru** - uruchamia aplikację, jeśli jeszcze nie działa (powiadomienie „Uruchamiam aplikację…”,
  pierwszy start do minuty), i otwiera ją w osobnym oknie przeglądarki. Ponowne kliknięcie tylko otwiera okno.
* **Kontrola lakieru - zatrzymaj** - zatrzymuje aplikację.

Gdy po kliknięciu nic się nie dzieje albo ikona ma krzyżyk: prawy przycisk na ikonie → „Zezwól na
uruchamianie”. Błąd startu pokazuje okienko z komunikatem; log: `logs/app.log`. Inne opcje (np. kamera zamiast
`--source none`) - uruchom `install_desktop.sh` ponownie z nowymi opcjami. Skrypty działają też z terminala:
`bash scripts/start_app.sh ...`, `bash scripts/stop_app.sh`.

## 8. Autostart (przykład)

`/etc/systemd/system/lakier.service`:

```ini
[Unit]
Description=Kontrola lakieru - aplikacja operatora
After=network.target nvargus-daemon.service

[Service]
User=<użytkownik>
WorkingDirectory=/home/<użytkownik>/DAMAGEDETECTION
ExecStart=/home/<użytkownik>/venv-lakier/bin/python3 scripts/run_app.py
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload && sudo systemctl enable --now lakier
journalctl -u lakier -f
```

Przeglądarka w trybie kiosk po zalogowaniu (autostart środowiska graficznego):
`chromium-browser --kiosk http://127.0.0.1:8000` (na JetPacku 6 Chromium bywa dostępny tylko jako snap).

## Wydajność - czego się spodziewać i co regulować

Nie mierzone. Klatka 12 Mpx z kamery jest konwertowana do BGR na CPU (`videoconvert`), co może ograniczać
podgląd. Regulacja w `configs/app.yaml`:

* `camera.csi.fps` - ile klatek na sekundę pobiera wątek kamery (mniej = mniej pracy CPU),
* `live.target_fps` - jak często podgląd uruchamia model,
* `live.stream_max_width` - rozdzielczość podglądu MJPEG,
* mniejszy model (`yolo11s` zamiast `m`).

Jeśli pełna rozdzielczość jest za wolna dla podglądu, możliwa zmiana na przyszłość: podgląd z trybu
1920×1080 i przełączanie na 4032×3040 tylko na czas „Zatrzymaj i oceń” (wymaga restartu potoku GStreamer).
