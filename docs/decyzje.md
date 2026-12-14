# Decyzje projektowe

Podsumowanie decyzji z wywiadu projektowego (numeracja pytań Q jak w wywiadzie) oraz decyzji podjętych
samodzielnie podczas implementacji. Decyzje z wywiadu są **ostateczne**. Pytania z wywiadu, których
tu nie ma, nie wpływały na kod (ich treść nie trafiła do podsumowania przekazanego do implementacji).

## Decyzje z wywiadu

| # | Temat | Decyzja |
|---|---|---|
| Q1 | Kontekst | Stanowisko kontroli jakości (QC) w lakierni. Wewnętrzne narzędzie, projekt studencki (4 studentów + 2 doktorantów). |
| Q2 | Co jest wadą | **Jedna klasa `wada`** obejmująca wszystkie rodzaje wad lakieru, **także wgniecenia**. NIE są wadą: woda, kurz/brud leżący na powierzchni, odciski palców, smugi, odbicia światła. |
| Q3 | Rodzaj zadania | Detekcja obiektów - każda wada zaznaczona ramką. |
| Q10 | Priorytet błędów | Przeoczona wada jest dużo gorsza niż fałszywy alarm → optymalizujemy **recall**, niski próg pewności. |
| Q11 / Q20 | Aplikacja | Działa lokalnie na Jetsonie, obsługiwana z monitora podłączonego do Jetsona: **interfejs webowy serwowany lokalnie** (FastAPI + uvicorn, czysty HTML/CSS/JS, bez budowania). Podgląd MJPEG z ramkami i wskaźnikiem „wada / brak wady”, pole ID części, przycisk „Zatrzymaj i oceń”, wgrywanie zdjęć, panel wyniku, lista ostatnich ocen. Dostęp do GPU serializowany blokadą (podgląd ustępuje, gdy trwa ocena). |
| Q13 | Zbiór startowy i remap | Roboflow Universe `poli-h7nww/final-year-car-paint-defect` (CC BY 4.0, 344 zdjęcia, v1: 240/70/34, rozciągnięte do 640×640). Klasy `scratch`, `runs` → `wada` (klasa 0); ramki `dirt`, `water marks` usuwane, ale **zdjęcia zostają** jako trudne negatywy. Poligony w eksporcie → ramki. |
| Q16 | Oświetlenie | Jeszcze nie ustalone - poza zakresem kodu (opis eksperymentu w `plan-etapow.md`). |
| Q17 | Zasady oznaczania | Każda widoczna wada ma ramkę; jedna długa ciągła rysa = **jedna** długa ramka. Szczegóły: `zasady-oznaczania.md`. |
| Q18 | Model | Ultralytics YOLO, domyślnie `yolo11s.pt` (konfigurowalny; alternatywy: `yolo11m.pt` i nowsze wersje YOLO z Ultralytics), **imgsz 1280**, trening na RTX 4090, eksport do **TensorRT FP16 na samym Jetsonie** (silnik jest związany z urządzeniem). Augmentacje: odbicia góra-dół i lewo-prawo, małe obroty, skala, mozaika, mocne hsv (odcień/nasycenie/jasność) - symulacja innych kolorów lakieru. |
| Q21 | Niepewność sprzętu | Nie wiadomo na pewno, jaki to Jetson (prawdopodobnie Orin NX) ani jaki JetPack; obsługa Arducam B0249 (IMX477) na Orin niepotwierdzona. Dlatego: abstrakcja kamery `csi` / `usb` / `video` / `none`, wątek trzymający tylko najnowszą klatkę, start w trybie „tylko wgrywanie zdjęć”, gdy kamera nie działa, oraz `scripts/check_jetson.sh`. |
| Q22 | Tryby inferencji | **Podgląd na żywo** (~10 FPS, konfigurowalne; klatka pomniejszona do imgsz) oraz **„Zatrzymaj i oceń”**: klatka w pełnej rozdzielczości cięta na zachodzące kafelki (1280 px, 20 % zakładki) + jedno przejście całego pomniejszonego obrazu; wykrycia przeliczone do całego obrazu, NMS niezależne od klasy i łączenie fragmentów tej samej rysy na szwach kafelków. Wgrane zdjęcia idą tą samą ścieżką. Wynik „Zatrzymaj i oceń” jest wiążący i zapisywany. Do spójności skali - generator kafelkowanego zbioru treningowego (mieszanka pełnych obrazów i kafelków). |
| Q23 | Pozyskanie danych | Zespół zrobi fork zbioru na Roboflow i wygeneruje wersję **bez resize**. Skrypt przygotowania działa na lokalnym eksporcie YOLO (`train|valid|test/images|labels` + `data.yaml`), opcjonalnie pobiera przez pakiet `roboflow` z kluczem w zmiennej `ROBOFLOW_API_KEY`. Klucz nigdy w kodzie. Później własne zdjęcia (dziesiątki części, różne kolory, z wgnieceniami) z ArduCam na stałym stanowisku, oznaczane w **CVAT** (eksport YOLO). |
| Q24 | Miara sukcesu | Wada (GT) jest **trafiona**, gdy jakaś przewidziana ramka ma z nią IoU ≥ 0,3. Główna miara: **recall wad** (cel ≥ 95 %); dodatkowo fałszywe ramki na obraz, recall obrazów z wadą (≥ 1 wykrycie), odsetek fałszywych alarmów na obrazach bez wady, mAP z Ultralytics. Ewaluacja w obu trybach (szybki / kafelkowy) + przegląd progów → najwyższy próg spełniający cel recall. Własne dane dzielone **wg części** (żadna część w dwóch podziałach). |
| Q25 | Zapis wyników | Dla każdej oceny („Zatrzymaj i oceń” / wgrane zdjęcie): oryginał, obraz z ramkami, JSON (ramki, pewności, decyzja, próg, plik modelu + sha256 + wersja, czas, tryb, ID części) i wiersz w logu CSV. Klatki podglądu NIE są zapisywane. Próg pewności niski i stały w pliku konfiguracyjnym (edytuje doktorant), w UI tylko do odczytu - **operator nie ma suwaka**. |
| – | Wymagania ogólne (bez numeru pytania) | Kod, komentarze, dokumentacja i UI po polsku (identyfikatory po angielsku). Python ≥ 3.8 (JetPack 5 ma 3.8, JetPack 6 ma 3.10). |

## Decyzje podjęte podczas implementacji

1. **Wnioski z wcześniejszego audytu zbioru** (`pakiet_lakier_v2.zip` w repozytorium) są wbudowane w
   `scripts/prepare_roboflow.py`:
   * eksport YOLO z Roboflow miesza w jednym pliku ramki i poligony - Ultralytics wtedy psuje zwykłe ramki,
     więc poligony **zawsze** zamieniamy na ramki;
   * w zbiorze są kopie tych samych zdjęć (ta sama nazwa źródłowa `DSC_xxxx` w nazwie Roboflow), część
     w różnych podziałach (przeciek) i z różnymi adnotacjami → kopie prawie identyczne (aHash) są scalane
     w jedno zdjęcie z sumą adnotacji, a wszystkie zdjęcia o tej samej nazwie źródłowej trafiają do jednego
     podziału (większość; remis → train). Wyłączenie: `--no-dedupe`.
   * Sprawdzone na `dane_v1_bez_scalania` z paczki: 344 → 284 zdjęcia (202/60/22), 60 scalonych kopii,
     363 ramki `wada`, 61 negatywów.
2. **Rozciągnięcie 640×640**: v1 z Roboflow jest rozciągnięte bez zachowania proporcji, a aplikacja
   przetwarza klatki z zachowaniem proporcji (letterbox). Docelowo rozwiązuje to fork bez resize (Q23).
   Do tego czasu `--restore-aspect 1.5` (dla zdjęć 3:2) przywraca proporcje - etykiety YOLO są
   znormalizowane, więc nie wymagają zmian. Proporcje oryginałów trzeba sprawdzić w forku.
3. **Augmentacja kolorów**: augmentacja HSV w Ultralytics mnoży nasycenie, więc **z szarego panelu nie
   zrobi kolorowego lakieru** (zmiana odcienia przy nasyceniu ≈ 0 nic nie daje). Zostawiamy mocne `hsv_*`
   (zgodnie z Q18 - zadziała na kolorowych zdjęciach własnych), a dodatkowo `make_tiles.py --recolor-copies N`
   dodaje offline „przemalowane” kopie (losowy odcień i nasycenie, odbicia zostają białawe).
   `erasing: 0` - wymazywanie fragmentów mogłoby usuwać całe drobne wady.
4. **Łączenie fragmentów na szwach** (tryb kafelkowy), w kolejności:
   1. NMS niezależne od klasy (IoU ≥ `nms_iou`, domyślnie 0,5) - duplikaty z zakładek;
   2. powtarzane do stabilizacji: (a) suma ramek, gdy przecięcie / pole mniejszej ≥ `fuse_ios` (0,6) -
      np. fragment wewnątrz ramki z przejścia całego obrazu; (b) suma ramek „szwowych”: ramka ucięta np.
      prawą wewnętrzną krawędzią kafelka i ramka ucięta lewą krawędzią sąsiedniego kafelka, które się
      przecinają w strefie zakładki. Sam warunek IoS nie wystarcza: dwa fragmenty jednej rysy po obu stronach
      szwu mają zwykle IoS ≈ 0,05-0,2 (wspólna jest tylko strefa zakładki).
   Ramka jest „ucięta”, gdy jej bok leży ≤ `edge_margin` (8 px) od wewnętrznej krawędzi kafelka.
5. **Kafelkowany zbiór**: ramka przycięta do kafelka zostaje, gdy zachowała ≥ 40 % pola **albo** jej widoczna
   część jest długa (≥ 96 px) i wzdłuż uciętej osi widać ≥ min(48 px, ½ wymiaru) - fragment długiej rysy
   zostaje, wąski skrawek plamy przy krawędzi nie. Pustych kafelków zostaje 30 %. Valid/test nie są
   kafelkowane - ewaluacja odbywa się na pełnych obrazach tym samym trybem co w aplikacji.
6. **Ewaluacja progów bez ponownego uruchamiania modelu**: model działa raz z progiem 0,01, a filtr progu
   i scalanie są wykonywane dla każdego progu osobno - wynik dla danego progu jest identyczny z tym, co
   zwróci aplikacja. Raport zawiera też dolną granicę 95 % przedziału Wilsona dla recall (przy kilkudziesięciu
   wadach w teście recall 95 % jest bardzo niepewny).
7. **Trafienie nie jest 1:1**: jedna długa ramka może trafić kilka wad GT (np. rysa oznaczona w dwóch
   częściach) - zgodnie z definicją Q24 („jakaś ramka z IoU ≥ 0,3”).
8. **Filtr klas modelu** (`model.defect_classes`): pozwala użyć w aplikacji starego modelu 4-klasowego
   (`model_probny_yolov8n_cpu.pt` z paczki) - liczone są tylko `scratch` i `runs`.
9. **Aplikacja startuje zawsze**: brak kamery → tryb „tylko wgrywanie zdjęć”; brak pliku modelu → podgląd
   bez detekcji i czytelny komunikat (ocena zwraca błąd 503).
10. **ID części wymagane** przed oceną (`server.require_part_id: true`), bo wyniki muszą dać się przypisać
    do części. Znaki spoza `[0-9A-Za-z._-]` są zamieniane w nazwach plików (w JSON/CSV zostaje oryginał).
11. **Zapis**: `results/RRRR-MM-DD/<id>_oryginal.<ext>`, `<id>_ramki.jpg`, `<id>.json`, `results/log.csv`.
    Oryginał wgranego zdjęcia to plik **bajt w bajt** (jego format, z EXIF; rozpoznawany po sygnaturze
    JPG/PNG/BMP/TIFF/WEBP). Klatka z kamery nie ma pliku źródłowego - zapisywana jako JPEG q=95 (opcja PNG).
    Pliki zapisywane atomowo (plik tymczasowy + rename).
12. **Serwer tylko na 127.0.0.1** - aplikacja jest obsługiwana z monitora Jetsona. Dostęp z sieci zakładu
    wymagałby uwierzytelniania (poza zakresem).
13. **Kamera CSI**: domyślnie 4032×3040 przy 15 FPS (tryb pełnej rozdzielczości sterownika IMX477 na
    Jetsonie; pełne 4056×3040 sensora nie jest wystawiane przez sterownik). Klatka zawsze w pełnej
    rozdzielczości (potrzebna do oceny), podgląd ją pomniejsza.
14. **Układ repozytorium** jak w propozycji; dodatkowo `src/paintdefect/evaluation.py` i `training.py`
    (logika testowalna bez GPU), `drawing.py` oraz `docs/jetson.md` (instalacja na Jetsonie).
15. **Lint**: ruff, długość linii 120 (polskie komentarze i komunikaty są dłuższe).
16. **Ocena jako osobny moduł** (`src/paintdefect/inspection.py`, przegląd architektury): reguły ID części,
    serializacja (jedna Ocena naraz + flaga `busy` dla Podglądu), detekcja kafelkowa, decyzja i zapis są
    w `Inspector.inspect`. Aplikacja webowa jest tylko adapterem (błędy → kody HTTP). Dzięki temu Ocenę
    można testować i wywoływać (np. przyszły skrypt oceny folderu zdjęć) bez FastAPI i kamery.
    Pojęcia domeny: `CONTEXT.md`.
17. **Zbiór YOLO jako jeden moduł** (`src/paintdefect/data/dataset.py`, przegląd architektury - kandydat B):
    `YoloDataset(folder).samples(podzial)` i `DatasetWriter(folder, overwrite).add(...)/.finish(...)` ukrywają
    układ folderów (podziały i alias `val`, eksport CVAT bez podziałów, `obj.names`, poligony, brak etykiet =
    negatyw, strażnik `--overwrite`, `data.yaml`). Przygotowanie Roboflow, kafelki, podział wg części
    i ewaluacja korzystają tylko z tych dwóch wejść. Wyniki skryptów na danych z paczki są bajt w bajt
    identyczne jak przed zmianą.
18. **Kandydaci detekcji** (`inference/detector.py`, przegląd architektury - kandydat C): `Detector.candidates(obraz,
    tryb, floor)` uruchamia model raz z niskim progiem, a `.at(prog)` filtruje i scala kafelki dla dowolnego
    progu ≥ floor. `detect()` to `candidates(...).at(conf_threshold)`, więc aplikacja i ewaluacja (przegląd
    progów) idą tą samą ścieżką. Surowe wykrycia, ramki ucięte na Szwach i blokada GPU są prywatne; nieznany
    tryb i próg poniżej floor dają `ValueError`. Wyniki ewaluacji na danych z paczki identyczne jak przed zmianą.
19. **Podgląd jako krok bez wątku** (`src/paintdefect/live.py`, przegląd architektury - kandydat D):
    `LivePreview.render(klatka) -> (jpeg, stan)` zawiera detekcję szybką bez czekania na GPU, banery,
    pomniejszenie, JPEG i licznik FPS (zegar wstrzykiwany). Wątek w `app/server.py` tylko pobiera klatki
    i publikuje wynik. Stany Podglądu (brak modelu, wyłączona detekcja, Ocena w toku, błąd detektora)
    są testowane bez serwera i bez wątków.
20. **Budowanie detektora z konfiguracji w jednym miejscu** (`inference.detector.load_detector`, przegląd
    architektury - kandydat E): ścieżka modelu względem `base_dir`, sprawdzenie istnienia pliku, backend
    Ultralytics, kafelkowanie i opcjonalny warmup. Używają go aplikacja i `scripts/evaluate.py` (ta podaje
    swoje opcje jako nadpisania configu). Zmiana zachowania: `evaluate.py` z nieistniejącym `--model` kończy
    się `FileNotFoundError` zamiast próby pobrania wag przez Ultralytics.
21. **Poprawki po code review** (komentarz w PR):
    * zdjęcie dające więcej kafelków niż `tiling.max_tiles` jest odrzucane z komunikatem (HTTP 400), wcześniej
      kończyło się błędem 500 (`TooManyTiles` -> `InvalidInspection`);
    * oryginał wgranego zdjęcia zapisywany bajt w bajt (pkt 11; decyzja zespołu do Q25);
    * `check_jetson.sh`: tryb testu kamery ustawiany zmiennymi `CSI_WIDTH/CSI_HEIGHT/CSI_FPS`, wypisuje tryby
      sterownika;
    * `from __future__ import annotations` we wszystkich plikach Pythona poza `app/server.py`, identyfikatory
      po angielsku;
    * usunięty nieużywany kod (`boxes`: ios_matrix, clip_boxes, union_box, yolo_to_xyxy, xyxy_to_yolo;
      `metrics`: threshold_sweep, filter_by_conf, metrics_dict_list; nieczytane pola). Przegląd progów liczy
      jedna ścieżka: `evaluation.evaluate` (`Candidates.at` + `compute_metrics` + `best_threshold`).
    * Zostają świadomie (decyzja zespołu): ID części obowiązkowe (pkt 10) i domyślne scalanie kopii zdjęć
      w zbiorze Roboflow (pkt 1).
22. **Za duże zdjęcie odrzucane z nagłówka, jedna reguła Decyzji** (druga recenzja kodu):
    * wymiary wgranego pliku są czytane z nagłówka (`image_header.py`, czysty Python: JPEG, PNG, BMP, TIFF,
      WEBP) i sprawdzane (`Inspector.check_image_size` -> `Detector.check_size`) **przed dekodowaniem** - zdjęcie
      12000×12000 nie zajmuje już ~430 MB RAM ani czasu GPU, a Podgląd nie jest wstrzymywany. Ten sam limit
      `Detector` sprawdza przed pierwszym przebiegiem modelu (klatka z kamery, ewaluacja);
    * Decyzja (wada / brak wady) jest podejmowana w jednym miejscu - `inspection.decide`, w Ocenie zaraz po
      detekcji z Progiem, bo dopiero wtedy wynik jest wiążący. Obraz z ramkami, JSON i CSV dostają gotową wartość
      (`InspectionRecord.is_defect` jest polem, nie przeliczeniem). Podgląd używa tej samej funkcji.
23. **Orientacja z EXIF w ewaluacji**: rozmiar do przeliczenia ramek GT był czytany bez obrotu z EXIF
    (`IMREAD_UNCHANGED`), a obraz dla modelu z obrotem - dla zdjęć z telefonu (znacznik Orientation) GT i wykrycia
    były w różnych układach (poprawne wykrycie = pominięta wada + fałszywy alarm). Teraz jeden odczyt
    `evaluation.read_image` z orientacją z EXIF - tak jak widać zdjęcie w CVAT, przy treningu Ultralytics
    i przy wgrywaniu w aplikacji. Pozostałe odczyty (kafelki, remap, aplikacja) już stosowały EXIF.
24. **Test folderu w aplikacji webowej** (prośba zespołu): panel „Test folderu” - przeglądarka wybiera folder
    (`webkitdirectory`), wysyła zdjęcia po kolei do `/api/test/image` i mierzy czas każdego żądania;
    `/api/test/score` porównuje wyniki z etykietami YOLO tym samym kodem co `scripts/benchmark_app.py`
    (`benchmark.run`). Ocena testowa (`Inspector.trial_inspect`) to ta sama ścieżka co Ocena (limit rozmiaru
    z nagłówka, detekcja kafelkowa, Próg, `decide`), ale bez ID części i **bez zapisu** - decyzja zespołu,
    żeby testy nie mieszały się z ocenami operatora. Wynik do pobrania jako CSV.
    Podgląd zdjęć z testu: rysowany w przeglądarce z wybranego pliku i odpowiedzi aplikacji (nic nie jest
    zapisywane na Jetsonie); `metrics.match_masks` mówi, która wada z etykiety jest trafiona i które wykrycie
    jest fałszywe - ta sama reguła IoU >= 0,3 co w metrykach.
