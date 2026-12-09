"""paintdefect - wykrywanie wad lakieru (jedna klasa: ``wada``) na stanowisku kontroli jakości.

Moduły:
    config      - wczytywanie konfiguracji aplikacji (configs/app.yaml)
    boxes       - operacje na ramkach (IoU, NMS)
    data        - Zbiór YOLO (odczyt/zapis) i jego przygotowanie: remap klas, kafelkowanie, podział wg części
    inference   - detektor (Ultralytics YOLO / TensorRT) i scalanie wyników z kafelków
    camera      - źródła obrazu (CSI, USB, plik/folder, brak) + wątek pobierający klatki
    inspection  - Ocena: jedno wiążące sprawdzenie zdjęcia części (detekcja, decyzja, zapis)
    live        - Podgląd na żywo: krok jednej klatki (JPEG z ramkami + stan wskaźnika)
    storage     - zapis wyników oceny (obrazy, JSON, log CSV)
    metrics     - metryki: recall wad, FP na obraz, przegląd progów
    evaluation  - ewaluacja detektora na zbiorze (tryb fast / tiled)
    app         - aplikacja webowa (FastAPI) dla operatora
"""

from __future__ import annotations

__version__ = "0.1.0"

DEFECT_CLASS_NAME = "wada"
