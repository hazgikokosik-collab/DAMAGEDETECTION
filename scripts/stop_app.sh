#!/usr/bin/env bash
# Zatrzymuje aplikację „Kontrola lakieru” uruchomioną skrótem z pulpitu (scripts/start_app.sh).
# Użycie:  bash scripts/stop_app.sh

set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ICON="$REPO/src/paintdefect/app/static/icon.svg"
PID_FILE="$REPO/logs/app.pid"

msg() {
  echo "$1"
  command -v notify-send >/dev/null 2>&1 && notify-send -i "$ICON" "Kontrola lakieru" "$1" 2>/dev/null
  return 0
}

PID=""
[ -f "$PID_FILE" ] && PID="$(cat "$PID_FILE")"
# tylko proces run_app.py tego użytkownika (PID z pliku mógł zostać użyty przez inny program)
if [ -z "$PID" ] || ! ps -o args= -p "$PID" 2>/dev/null | grep -q "run_app.py"; then
  PID="$(pgrep -u "$(id -u)" -f "scripts/run_app.py" | head -n 1)"
fi
if [ -z "$PID" ]; then
  msg "Aplikacja nie jest uruchomiona."
  exit 0
fi

kill "$PID" 2>/dev/null
for _ in $(seq 1 10); do
  kill -0 "$PID" 2>/dev/null || break
  sleep 1
done
kill -0 "$PID" 2>/dev/null && kill -9 "$PID" 2>/dev/null
rm -f "$PID_FILE"
msg "Aplikacja zatrzymana."
