#!/bin/sh
# Poster/poster.html -> Poster/Aldaraghmeh_MS3Glacier_portrait.pdf (A0 + 3 mm bleed, fonts embedded) and a preview PNG.
set -e
cd "$(dirname "$0")"
CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
"$CHROME" --headless=new --disable-gpu --no-pdf-header-footer --print-to-pdf="$PWD/Aldaraghmeh_MS3Glacier_portrait.pdf" "file://$PWD/poster.html" 2>/dev/null
# 847 x 1195 mm at 96 px/in = 3202 x 4517 px; preview at half scale
"$CHROME" --headless=new --disable-gpu --hide-scrollbars --window-size=3202,4517 --force-device-scale-factor=0.5 \
  --screenshot="$PWD/preview.png" "file://$PWD/poster.html" 2>/dev/null
ls -la Aldaraghmeh_MS3Glacier_portrait.pdf preview.png
