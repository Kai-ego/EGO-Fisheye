#!/bin/bash
# EGO Fisheye - macOS installer. Double-click to run.
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
BUNDLE="EgoFX.Fisheye.ofx.bundle"
DEST="/Library/OFX/Plugins"

echo "=== EGO Fisheye installer ==="
if pgrep -x "DaVinci Resolve" >/dev/null 2>&1; then
  echo "DaVinci Resolve is running. Quit it completely, then run this again."
  exit 1
fi

if [ ! -d "$DIR/$BUNDLE" ]; then
  echo "ERROR: $BUNDLE not found next to this script."
  exit 1
fi

# Remove Gatekeeper quarantine so the ad-hoc-signed bundle loads.
xattr -dr com.apple.quarantine "$DIR/$BUNDLE" 2>/dev/null || true

echo "Installing to $DEST (administrator password required)..."
sudo mkdir -p "$DEST"
# Clean any prior versions / old names.
sudo rm -rf "$DEST/$BUNDLE" "$DEST/DomeLens.ofx.bundle" "$DEST/Fisheye.egotv.ofx.bundle"
sudo cp -R "$DIR/$BUNDLE" "$DEST/"

if [ -f "$DEST/$BUNDLE/Contents/MacOS/EgoFX.Fisheye.ofx" ]; then
  echo "Installed. Launch DaVinci Resolve -> Effects -> EgoFX > EGO Fisheye > Fisheye."
else
  echo "Install FAILED (bundle not found at destination)."
  exit 1
fi
