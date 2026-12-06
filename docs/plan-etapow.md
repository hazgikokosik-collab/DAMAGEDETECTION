# Plan etapów

Każdy etap kończy się konkretnym wynikiem do zapisania w tabeli na końcu dokumentu.

## Etap 1 - model bazowy na zbiorze Roboflow + test kamery

**Stacja RTX 4090**
1. Fork `poli-h7nww/final-year-car-paint-defect` do własnego workspace na Roboflow; wygenerować wersję
   **bez „Resize 640×640 (Stretch)”** i bez augmentacji, eksport „YOLOv8”.
   Zanotować rozdzielczość i proporcje oryginałów.
2. `python scripts/prepare_roboflow.py --src <eksport> --out datasets/roboflow_wada`
   (albo `--download --workspace ... --version ...` z `ROBOFLOW_API_KEY`). Przejrzeć `prepare_report.json`.
   Jeśli fork bez resize się nie uda: wersja 640×640 z `--restore-aspect <szer/wys oryginałów>`.
   Alternatywnie można użyć `dane_oczyszczone/` z `pakiet_lakier_v2.zip` (już po scaleniu kopii).
3. Jeśli oryginały są większe niż 1280 px: `scripts/make_tiles.py` i trening na `datasets/roboflow_wada_tiles`.
4. `python scripts/train.py` (yolo11s, 1280), potem `yolo11m` dla porównania.
5. `python scripts/evaluate.py --model weights/<...>_best.pt --data datasets/roboflow_wada --split test
   --mode tiled --sweep` oraz `--mode fast`. Zapisać recall wad, FP/obraz, próg dla recall ≥ 95 %.
   Uwaga: zbiór testowy z Roboflow jest mały (kilkadziesiąt wad) - patrz dolna granica Wilsona.

**Jetson**
6. `bash scripts/check_jetson.sh` - zapisać model płytki, L4T/JetPack, czy działa kamera CSI.
7. Jeśli kamera CSI nie działa: sterownik IMX477 dla tej wersji JetPacka (instrukcje w wyjściu skryptu);
   jeśli nie da się w rozsądnym czasie - kamera UVC (np. Arducam B0280) i `camera.source: usb`.
8. Ostrość i odległość: obiektyw 6 mm, min. 0,2 m, FOV 65° → przy 0,3 m pole widzenia ok. 38 cm szerokości,
   czyli ok. 0,1 mm/px przy 4032 px. Zrobić zdjęcie testowe z linijką.

## Etap 2 - aplikacja na Jetsonie z modelem z etapu 1

1. Instalacja wg `docs/jetson.md`, eksport `scripts/export_tensorrt.py` na Jetsonie.
2. `python3 scripts/run_app.py` → przeglądarka na monitorze Jetsona `http://127.0.0.1:8000`.
3. Zmierzyć: FPS podglądu (cel ~10), czas „Zatrzymaj i oceń” dla klatki 12 Mpx, zużycie pamięci (`jtop`).
   Jeśli podgląd jest za wolny: mniejsze `camera.csi.fps`, `live.target_fps`, ewentualnie mniejszy model.
4. Sprawdzić zapis wyników (`results/`), log CSV, tryb tylko-wgrywanie (odłączona kamera).
5. Autostart (systemd + przeglądarka w trybie kiosk) - przykład w `docs/jetson.md`.

## Etap 3 - eksperyment z oświetleniem, sesja zdjęciowa, oznaczanie w CVAT

1. **Oświetlenie** (decyzja Q16 jeszcze otwarta) - porównać na kilku częściach z znanymi wadami
   (rysa, zaciek, wgniecenie, + woda i kurz jako negatywy):
   * rozproszone (softbox / namiot świetlny) - równomierne, ale słabo widać wgniecenia,
   * pod kątem / światło smugowe (low-angle) - uwypukla rysy i wgniecenia, ale odblaski,
   * odbicie wzoru pasów (deflektometria uproszczona: ekran/listwa LED z pasami odbita w lakierze) -
     wgniecenia widoczne jako zniekształcenie pasów; zbiór z Roboflow ma podobne pasy odbić.
   Kryterium: czy oznaczający widzi wady na zdjęciu bez patrzenia na część. Wybrać 1 ustawienie i go
   nie zmieniać (zdjęcia treningowe i produkcyjne w tych samych warunkach). Zapisać ustawienie (zdjęcie
   stanowiska, odległości, ekspozycja) w tym pliku.
2. **Sesja**: dziesiątki części, różne kolory lakieru, z wadami i bez; kilka ujęć na część (różne fragmenty
   powierzchni). Zdjęcia z aplikacji („Zatrzymaj i oceń” zapisuje oryginał w pełnej rozdzielczości)
   albo `nvgstcapture`. Nazwy `<IDczęści>_<nr>.jpg`.
3. **CVAT**: zasady w `docs/zasady-oznaczania.md`, eksport YOLO.
4. `python scripts/split_by_part.py --src <eksport_cvat> --out datasets/wlasne_split` (podział wg części).

## Etap 4 - trening na Roboflow + własnych danych, wybór progu

1. `python scripts/make_tiles.py --src datasets/wlasne_split --out datasets/wlasne_tiles`
   (opcjonalnie `--recolor-copies 2` dla zbioru Roboflow, jeśli własnych kolorów jest mało).
2. `python scripts/train.py --data datasets/roboflow_wada datasets/wlasne_tiles --name wada_rf_wlasne`
   (yolo11s i yolo11m; ewentualnie nowsza wersja YOLO).
3. Ewaluacja **na teście z własnych zdjęć** (to jest docelowa miara), tryb `tiled`, `--sweep`.
4. Doktorant wpisuje do `configs/app.yaml` `model.conf_threshold` = najwyższy próg z recall wad ≥ 95 %
   (z zapasem - przy małym teście raczej trochę niżej) i `model.version`.
5. Eksport na Jetsonie, test na stanowisku na częściach spoza zbioru, zapis wyników do sprawozdania.

## Tabela wyników (uzupełniać)

| Data | Etap | Model | Dane treningowe | Test | Tryb | Recall wad | (Wilson↓) | FP/obraz | Recall obrazów | Fałsz. alarm obrazów | Próg | mAP50 | Uwagi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| | 1 | yolo11s 1280 | roboflow_wada | roboflow test | tiled | | | | | | | | |
| | 1 | yolo11m 1280 | roboflow_wada | roboflow test | tiled | | | | | | | | |
| | 4 | | roboflow + własne | własne test | tiled | | | | | | | | |

| Jetson | JetPack / L4T | Kamera działa? | FPS podglądu | Czas oceny 12 Mpx | Uwagi |
|---|---|---|---|---|---|
| | | | | | |
