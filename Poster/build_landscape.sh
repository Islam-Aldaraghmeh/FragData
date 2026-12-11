#!/bin/sh
# Poster/poster_landscape.html -> Poster/Aldaraghmeh_MS3Glacier.pdf (A0 landscape + 3 mm bleed) and a preview PNG.
set -e
cd "$(dirname "$0")"
CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
"$CHROME" --headless=new --disable-gpu --no-pdf-header-footer --print-to-pdf="$PWD/Aldaraghmeh_MS3Glacier.pdf" "file://$PWD/poster_landscape.html" 2>/dev/null
# 1195 x 847 mm at 96 px/in = 4517 x 3202 px; preview at half scale
"$CHROME" --headless=new --disable-gpu --hide-scrollbars --window-size=4517,3202 --force-device-scale-factor=0.5 \
  --screenshot="$PWD/preview_landscape.png" "file://$PWD/poster_landscape.html" 2>/dev/null
ls -la Aldaraghmeh_MS3Glacier.pdf preview_landscape.png
