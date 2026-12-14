#!/usr/bin/env bash
# Uruchamia aplikację „Kontrola lakieru” (jeśli jeszcze nie działa) i otwiera ją w oknie przeglądarki.
# Tego skryptu używa skrót na pulpicie (scripts/install_desktop.sh).
#
# Użycie:  bash scripts/start_app.sh [opcje run_app.py, np. --config configs/app_probny.yaml --source none]
# Zmienne: LAKIER_VENV    środowisko Pythona (domyślnie ~/venv-lakier; brak = systemowy python3)
#          LAKIER_BROWSER polecenie przeglądarki (domyślnie Chromium w trybie okna aplikacji)
# Log aplikacji: logs/app.log (poprzedni: logs/app.log.1).

set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${LAKIER_VENV:-$HOME/venv-lakier}"
ICON="$REPO/src/paintdefect/app/static/icon.svg"
LOG_DIR="$REPO/logs"
LOG="$LOG_DIR/app.log"
PID_FILE="$LOG_DIR/app.pid"

# port z opcji --port (jak w run_app.py), inaczej domyślny z configu
PORT=8000
prev=""
for a in "$@"; do
  [ "$prev" = "--port" ] && PORT="$a"
  case "$a" in --port=*) PORT="${a#--port=}";; esac
  prev="$a"
done
URL="http://127.0.0.1:$PORT"

if [ -x "$VENV/bin/python3" ]; then PY="$VENV/bin/python3"; else PY="python3"; fi

msg() {
  echo "$1"
  command -v notify-send >/dev/null 2>&1 && notify-send -i "$ICON" "Kontrola lakieru" "$1" 2>/dev/null
  return 0
}

err() {
  echo "BŁĄD: $1" >&2
  if command -v zenity >/dev/null 2>&1; then
    zenity --error --title="Kontrola lakieru" --width=420 --text="$1" 2>/dev/null
  elif command -v notify-send >/dev/null 2>&1; then
    notify-send -u critical -i "$ICON" "Kontrola lakieru" "$1" 2>/dev/null
  fi
  return 0
}

running() {  # czy aplikacja odpowiada (bez serwera proxy - to adres lokalny)
  "$PY" - "$URL" >/dev/null 2>&1 <<'PY'
import sys, urllib.request
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
opener.open(sys.argv[1] + "/api/status", timeout=2)
PY
}

open_browser() {
  if [ -n "${LAKIER_BROWSER:-}" ]; then
    $LAKIER_BROWSER "$URL" >/dev/null 2>&1 &
    return 0
  fi
  for b in chromium-browser chromium google-chrome; do
    if command -v "$b" >/dev/null 2>&1; then
      "$b" --app="$URL" --new-window >/dev/null 2>&1 &
      return 0
    fi
  done
  xdg-open "$URL" >/dev/null 2>&1 &
}

if running; then
  open_browser
  exit 0
fi

mkdir -p "$LOG_DIR"
[ -f "$LOG" ] && mv -f "$LOG" "$LOG.1"
cd "$REPO" || exit 1
msg "Uruchamiam aplikację… Pierwszy start może potrwać do minuty."
nohup "$PY" scripts/run_app.py "$@" >"$LOG" 2>&1 &
APP_PID=$!
echo "$APP_PID" >"$PID_FILE"

for _ in $(seq 1 180); do
  if running; then
    open_browser
    exit 0
  fi
  if ! kill -0 "$APP_PID" 2>/dev/null; then
    tail -n 15 "$LOG" >&2
    err "Aplikacja nie wystartowała. Szczegóły w pliku: $LOG"
    exit 1
  fi
  sleep 1
done
err "Aplikacja nie odpowiada po 3 minutach. Szczegóły w pliku: $LOG"
exit 1
