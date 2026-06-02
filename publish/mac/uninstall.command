#!/bin/bash
# EGO Fisheye - macOS uninstaller. Double-click to run.
set -e
DEST="/Library/OFX/Plugins/EgoFX.Fisheye.ofx.bundle"

echo "=== EGO Fisheye uninstaller ==="
if pgrep -x "DaVinci Resolve" >/dev/null 2>&1; then
  echo "Quit DaVinci Resolve first, then run again."
  exit 1
fi
sudo rm -rf "$DEST"
if [ -d "$DEST" ]; then echo "Uninstall FAILED."; exit 1; fi
echo "Uninstalled."
