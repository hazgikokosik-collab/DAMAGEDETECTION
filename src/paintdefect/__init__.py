"""paintdefect - wykrywanie wad lakieru (jedna klasa: ``wada``) na stanowisku kontroli jakości.

Moduły:
    config      - wczytywanie konfiguracji aplikacji (configs/app.yaml)
    boxes       - operacje na ramkach (IoU, NMS, przycinanie)
    data        - przygotowanie zbiorów: remap klas, kafelkowanie, podział wg części
    inference   - detektor (Ultralytics YOLO / TensorRT) i scalanie wyników z kafelków
    camera      - źródła obrazu (CSI, USB, plik/folder, brak) + wątek pobierający klatki
    storage     - zapis wyników oceny (obrazy, JSON, log CSV)
    metrics     - metryki: recall wad, FP na obraz, przegląd progów
    app         - aplikacja webowa (FastAPI) dla operatora
"""

__version__ = "0.1.0"

DEFECT_CLASS_NAME = "wada"
