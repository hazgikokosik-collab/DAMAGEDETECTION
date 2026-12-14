#!/usr/bin/env bash
# Diagnostyka Jetsona i kamery Arducam B0249 (IMX477) przed uruchomieniem aplikacji.
# Użycie:  bash scripts/check_jetson.sh [sensor-id] [plik_wyjściowy.jpg]
# Tryb testu kamery (domyślnie jak camera.csi w configs/app.yaml) można zmienić zmiennymi, np.:
#          CSI_WIDTH=1920 CSI_HEIGHT=1080 CSI_FPS=30 bash scripts/check_jetson.sh
# Skrypt niczego nie instaluje i nie zmienia - tylko sprawdza i podpowiada.

SENSOR_ID="${1:-0}"
OUT_JPG="${2:-/tmp/test_kamery_csi.jpg}"
CSI_WIDTH="${CSI_WIDTH:-4032}"
CSI_HEIGHT="${CSI_HEIGHT:-3040}"
CSI_FPS="${CSI_FPS:-15}"
OK="[ OK ]"; WARN="[UWAGA]"; ERR="[BŁĄD]"

sekcja() { echo; echo "=== $1 ==="; }

sekcja "Płytka"
if [ -r /proc/device-tree/model ]; then
  MODEL=$(tr -d '\0' < /proc/device-tree/model)
  echo "$OK Model: $MODEL"
else
  MODEL=""
  echo "$WARN Brak /proc/device-tree/model - to chyba nie jest Jetson."
fi

sekcja "L4T / JetPack"
if [ -r /etc/nv_tegra_release ]; then
  head -n1 /etc/nv_tegra_release
  L4T=$(sed -n 's/^# R\([0-9]*\) (release), REVISION: \([0-9.]*\).*/\1.\2/p' /etc/nv_tegra_release)
  echo "$OK L4T: ${L4T:-nieznana}"
  case "$L4T" in
    32.*) echo "     -> JetPack 4.x (Nano / Xavier NX). Python 3.6 - ZA STARY dla tego projektu (wymaga >=3.8).";;
    35.*) echo "     -> JetPack 5.x (Xavier / Orin). Python 3.8.";;
    36.*) echo "     -> JetPack 6.x (Orin). Python 3.10.";;
    *)    echo "     -> nieznana wersja - sprawdź tabelę L4T -> JetPack na developer.nvidia.com/embedded/jetpack-archive";;
  esac
else
  echo "$WARN Brak /etc/nv_tegra_release."
fi
dpkg-query -W -f='${Package} ${Version}\n' nvidia-jetpack 2>/dev/null | sed "s/^/$OK /" || true

sekcja "Python"
python3 --version
python3 - <<'PY'
import importlib
for mod in ("numpy", "cv2", "torch", "torchvision", "ultralytics", "tensorrt", "fastapi", "uvicorn"):
    try:
        m = importlib.import_module(mod)
        print(f"[ OK ] {mod} {getattr(m, '__version__', '')}")
    except Exception as e:
        print(f"[BŁĄD] {mod}: {e}")
try:
    import torch
    print("[INFO] torch.cuda.is_available() =", torch.cuda.is_available())
    if not torch.cuda.is_available():
        print("[UWAGA] torch bez CUDA - zainstaluj koło PyTorch od NVIDIA dla Twojego JetPacka (docs/jetson.md)")
except Exception:
    pass
try:
    import cv2
    info = cv2.getBuildInformation()
    gst = [l for l in info.splitlines() if "GStreamer" in l]
    print("[INFO] OpenCV:", gst[0].strip() if gst else "brak informacji o GStreamer")
    if not gst or "NO" in gst[0]:
        print("[BŁĄD] OpenCV BEZ GStreamera - kamera CSI nie zadziała przez cv2. "
              "Odinstaluj pip-owy opencv-python (pip uninstall opencv-python opencv-python-headless) "
              "i użyj systemowego python3-opencv z JetPacka.")
    print("       cv2 z:", cv2.__file__)
except Exception:
    pass
PY

sekcja "CUDA / TensorRT"
if [ -x /usr/local/cuda/bin/nvcc ]; then /usr/local/cuda/bin/nvcc --version | tail -n1 | sed "s/^/$OK nvcc: /"; else echo "$WARN Brak /usr/local/cuda/bin/nvcc"; fi
ls /usr/lib/aarch64-linux-gnu/libnvinfer.so* 2>/dev/null | head -n1 | sed "s/^/$OK TensorRT: /" || true
[ -e /usr/src/tensorrt/bin/trtexec ] && echo "$OK trtexec: /usr/src/tensorrt/bin/trtexec"

sekcja "Urządzenia wideo"
if ls /dev/video* >/dev/null 2>&1; then
  ls -l /dev/video*
  command -v v4l2-ctl >/dev/null && v4l2-ctl --list-devices 2>/dev/null
else
  echo "$ERR Brak /dev/video* - system nie widzi żadnej kamery (ani CSI, ani USB)."
fi
dmesg 2>/dev/null | grep -i -E "imx477|imx219|arducam" | tail -n 5

sekcja "Test kamery CSI (nvarguscamerasrc, sensor-id=$SENSOR_ID, ${CSI_WIDTH}x${CSI_HEIGHT} @ ${CSI_FPS} fps)"
if ! command -v gst-launch-1.0 >/dev/null; then
  echo "$ERR Brak gst-launch-1.0 (pakiet gstreamer1.0-tools)."
else
  rm -f "$OUT_JPG"
  timeout 20 gst-launch-1.0 -e nvarguscamerasrc sensor-id="$SENSOR_ID" num-buffers=30 ! \
    "video/x-raw(memory:NVMM),width=${CSI_WIDTH},height=${CSI_HEIGHT},framerate=${CSI_FPS}/1" ! \
    nvvidconv ! 'video/x-raw,format=I420' ! jpegenc ! multifilesink location="$OUT_JPG" max-files=1 \
    > /tmp/test_kamery_gst.log 2>&1
  MODES=$(grep -E "GST_ARGUS: [0-9]+ x [0-9]+" /tmp/test_kamery_gst.log | sed -e 's/^ *GST_ARGUS: */     /' -e 's/ Duration.*//')
  if [ -n "$MODES" ]; then
    echo "Tryby zgłoszone przez sterownik (szerokość x wysokość, FR = fps) - wpisz pasujący w camera.csi:"
    echo "$MODES"
  fi
  if [ -s "$OUT_JPG" ]; then
    echo "$OK Zapisano klatkę: $OUT_JPG ($(du -h "$OUT_JPG" | cut -f1)). Obejrzyj ją (ostrość, ekspozycja)."
  else
    echo "$ERR Nie udało się pobrać klatki z kamery CSI. Log: /tmp/test_kamery_gst.log"
    tail -n 8 /tmp/test_kamery_gst.log
    cat <<'TXT'

Co sprawdzić:
  1. Taśma CSI: dobrze wpięta (styki we właściwą stronę), Jetson wyłączony przy podłączaniu.
  2. Sterownik IMX477: Arducam B0249 wymaga sterownika dla DOKŁADNIE Twojej wersji L4T/JetPack.
     - Jetson Nano / Xavier NX: pakiet Arducam (github.com/ArduCAM/MIPI_Camera, katalog Jetson/IMX477),
       instalacja: install_full.sh -m imx477, potem restart.
     - Orin (Nano/NX): na nowszych JetPackach IMX477 bywa obsługiwany przez jetson-io
       (sudo /opt/nvidia/jetson-io/jetson-io.py -> Configure CSI Connector -> Camera IMX477),
       inaczej sterownik Arducam dla tej wersji L4T. Obsługa B0249 na Orin NIE jest potwierdzona.
  3. Usługa Argus: sudo systemctl restart nvargus-daemon  i spróbuj ponownie.
  4. Inny sensor-id: bash scripts/check_jetson.sh 1
     Inny tryb (jeśli sterownik nie ma testowanego trybu - patrz lista trybów wyżej):
       CSI_WIDTH=1920 CSI_HEIGHT=1080 CSI_FPS=30 bash scripts/check_jetson.sh
  5. Plan B: kamera USB/UVC (np. Arducam B0280 lub inna UVC 12 Mpx) -> w configs/app.yaml
     camera.source: usb (działa bez specjalnych sterowników).
  Aplikacja i tak wystartuje - w trybie "tylko wgrywanie zdjęć".
TXT
  fi
fi

sekcja "Podsumowanie"
echo "Model płytki: ${MODEL:-?}; wpisz go razem z wersją L4T do docs/plan-etapow.md (etap 1)."
