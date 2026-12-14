# Słownik domeny

Pojęcia używane w kodzie, dokumentacji i rozmowach o architekturze. Nazwy modułów idą za tymi pojęciami.

| Pojęcie | Znaczenie | W kodzie |
|---|---|---|
| **Wada** | Jedyna klasa modelu: wada powłoki lakierniczej (rysa, zaciek, wgniecenie, ...). Woda, kurz leżący na powierzchni, odciski palców, smugi i odbicia NIE są wadą. | `DEFECT_CLASS_NAME = "wada"` |
| **Część** | Fizyczny element oceniany na stanowisku, identyfikowany przez **ID części** wpisane przez operatora. Na zbiorach własnych: jednostka podziału train/valid/test. | `part_id`, `split_by_part` |
| **Ocena** | Wiążące sprawdzenie jednego zdjęcia części: detekcja w trybie kafelkowym z **Progiem** z konfiguracji, decyzja wada/brak wady, zapis (oryginał, obraz z ramkami, JSON, wiersz CSV). Powstaje z „Zatrzymaj i oceń” (źródło `kamera`) albo z wgranego zdjęcia (źródło `wgrane`). Jedna naraz. | `inspection.Inspector.inspect` |
| **Podgląd** | Orientacyjna detekcja na żywo (~10 FPS) na pomniejszonej klatce. Nie jest zapisywany i nie jest wiążący; ustępuje GPU, gdy trwa Ocena. | `live.LivePreview.render` (pętla wątku: `app/server.py`) |
| **Decyzja** | `wada`, gdy Ocena ma ≥ 1 wykrycie powyżej Progu, inaczej `brak_wady`. Podejmowana raz, w Ocenie zaraz po detekcji; obraz z ramkami, JSON i CSV tylko ją przenoszą. Podgląd pokazuje ją orientacyjnie tą samą regułą. | `inspection.decide` → `InspectionRecord.is_defect` |
| **Próg** | Stały, niski próg pewności z `configs/app.yaml`, ustalany przeglądem progów (recall wad ≥ 95 %). Operator go nie zmienia. | `model.conf_threshold` |
| **Kafelek** | Fragment obrazu w pełnej rozdzielczości (domyślnie 1280 px, 20 % zakładki) - ta sama siatka przy Ocenie i w kafelkowanym zbiorze treningowym. | `inference/tiling.py`, `data/tiles.py` |
| **Szew** | Wewnętrzna krawędź Kafelka. Ramki ucięte na szwie są łączone, żeby jedna długa rysa dała jedną ramkę. | `cut_sides`, `merge_detections` |
| **Test folderu** | Ocena testowa wielu zdjęć z wybranego folderu: ta sama detekcja, Próg i Decyzja co Ocena, ale bez ID części i bez zapisu. Mierzy czas reakcji i - gdy są etykiety - jak często model się myli. | `Inspector.trial_inspect`, `benchmark.score`, panel w UI |
| **Trafienie** | Wada z GT jest trafiona, gdy jakaś przewidziana ramka ma z nią IoU ≥ 0,3. Podstawa **recall wad**. | `metrics.match_image` |
| **Zbiór** | Dane w układzie YOLO (`train|valid|test/images|labels` + `data.yaml`) po przemapowaniu na klasę Wada. | `data/dataset.py` (`YoloDataset`, `DatasetWriter`) |
