#!/usr/bin/env bash
# Tworzy skróty na pulpicie i w menu aplikacji:
#   „Kontrola lakieru”              - uruchamia aplikację i otwiera ją w oknie przeglądarki,
#   „Kontrola lakieru - zatrzymaj”  - zatrzymuje aplikację.
#
# Użycie:  bash scripts/install_desktop.sh [opcje run_app.py dla skrótu]
#   np.    bash scripts/install_desktop.sh --config configs/app_probny.yaml --source none
# Ponowne uruchomienie nadpisuje skróty (np. żeby zmienić opcje).

set -eu
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ICON="$REPO/src/paintdefect/app/static/icon.svg"
APPS="${XDG_DATA_HOME:-$HOME/.local/share}/applications"

for a in "$@"; do
  case "$a" in
    *[[:space:]\"\'\\\$\`]*) echo "BŁĄD: opcja '$a' zawiera spację lub znak specjalny - skrót tego nie obsłuży." >&2; exit 1;;
  esac
done
ARGS="$*"

# folder pulpitu w języku systemu (w polskim Ubuntu: ~/Pulpit)
DESKTOP_DIR="$(xdg-user-dir DESKTOP 2>/dev/null || true)"
if [ -z "$DESKTOP_DIR" ] || [ "$DESKTOP_DIR" = "$HOME" ]; then
  if [ -d "$HOME/Pulpit" ]; then DESKTOP_DIR="$HOME/Pulpit"; else DESKTOP_DIR="$HOME/Desktop"; fi
fi
mkdir -p "$APPS" "$DESKTOP_DIR"

write_entry() {  # plik nazwa opis skrypt [opcje]
  cat >"$1" <<EOF
[Desktop Entry]
Type=Application
Version=1.0
Name=$2
Comment=$3
Exec=/bin/bash "$REPO/scripts/$4"${5:+ $5}
Path=$REPO
Icon=$ICON
Terminal=false
Categories=Utility;
StartupNotify=false
EOF
  chmod +x "$1"
}

write_entry "$APPS/kontrola-lakieru.desktop" "Kontrola lakieru" \
  "Wykrywanie wad lakieru - aplikacja stanowiska kontroli" start_app.sh "$ARGS"
write_entry "$APPS/kontrola-lakieru-stop.desktop" "Kontrola lakieru - zatrzymaj" \
  "Zatrzymuje aplikację Kontrola lakieru" stop_app.sh

for f in kontrola-lakieru.desktop kontrola-lakieru-stop.desktop; do
  cp -f "$APPS/$f" "$DESKTOP_DIR/$f"
  chmod +x "$DESKTOP_DIR/$f"
  # GNOME uruchamia skrót z pulpitu dopiero, gdy jest oznaczony jako zaufany
  command -v gio >/dev/null 2>&1 && gio set "$DESKTOP_DIR/$f" metadata::trusted true 2>/dev/null || true
done
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$APPS" 2>/dev/null || true

echo "Utworzono skróty:"
echo "  pulpit: $DESKTOP_DIR/kontrola-lakieru.desktop (i ...-stop.desktop)"
echo "  menu aplikacji: $APPS/kontrola-lakieru.desktop"
echo "Opcje aplikacji w skrócie: ${ARGS:-(domyślne - configs/app.yaml)}"
echo
echo "Jeśli ikona na pulpicie ma czerwony krzyżyk albo nic się nie dzieje po kliknięciu:"
echo "  prawy przycisk myszy na ikonie -> „Zezwól na uruchamianie” (Allow Launching)."
