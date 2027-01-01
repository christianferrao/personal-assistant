#!/usr/bin/env bash
# Install the Broco Voice desktop launcher for the current user.
# Usage: scripts/install-desktop-launcher.sh [--desktop]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
APP_DIR="$DATA_HOME/applications"
ICON_DIR="$DATA_HOME/icons/hicolor/scalable/apps"
DESKTOP_ENTRY="$APP_DIR/broco-voice.desktop"

mkdir -p "$APP_DIR" "$ICON_DIR"
cp "$ROOT_DIR/broco/static/broco.svg" "$ICON_DIR/broco.svg"
chmod +x "$ROOT_DIR/scripts/broco-voice"

cat >"$DESKTOP_ENTRY" <<EOF
[Desktop Entry]
Type=Application
Name=Broco Voice
Comment=Push-to-talk voice assistant
Exec="$ROOT_DIR/scripts/broco-voice"
Icon=$ICON_DIR/broco.svg
Terminal=false
Categories=Utility;AudioVideo;
StartupNotify=true
EOF
chmod +x "$DESKTOP_ENTRY"

if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$APP_DIR" >/dev/null 2>&1 || true
fi

if [ "${1:-}" = "--desktop" ]; then
  DESKTOP_DIR="$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")"
  mkdir -p "$DESKTOP_DIR"
  cp "$DESKTOP_ENTRY" "$DESKTOP_DIR/broco-voice.desktop"
  chmod +x "$DESKTOP_DIR/broco-voice.desktop"
  if command -v gio >/dev/null 2>&1; then
    gio set "$DESKTOP_DIR/broco-voice.desktop" metadata::trusted true >/dev/null 2>&1 || true
  fi
  echo "Copied launcher to $DESKTOP_DIR. On GNOME, right-click it and choose 'Allow Launching' if prompted."
fi

echo "Installed $DESKTOP_ENTRY"
