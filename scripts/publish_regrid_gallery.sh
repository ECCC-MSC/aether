#!/usr/bin/env bash
# Publish out/regrid_gallery to ~/public_html for Apache (web.science).
#
# Same pattern as boreal-io gallery publish scripts:
#   1. optional local render (resume-safe; set RENDER=1)
#   2. wipe public_html/aether-regrid-gallery
#   3. rsync/cp the gallery there (world-readable)
#
# Usage::
#
#   bash scripts/publish_regrid_gallery.sh
#   pixi run -e dev publish-regrid-gallery
#   RENDER=1 pixi run -e dev publish-regrid-gallery   # regenerate then publish
#
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-$ROOT/out/regrid_gallery}"
if [[ -n "${PUBLIC_HTML_OVERRIDE:-}" ]]; then
  PUBLIC_HTML="$PUBLIC_HTML_OVERRIDE"
elif [[ -d "$HOME/public_html" ]]; then
  PUBLIC_HTML="$(readlink -f "$HOME/public_html" 2>/dev/null || echo "$HOME/public_html")"
else
  PUBLIC_HTML="$HOME/public_html"
fi
DEST="${DEST:-$PUBLIC_HTML/aether-regrid-gallery}"
RENDER="${RENDER:-0}"

cd "$ROOT"

if [[ "$RENDER" == "1" ]]; then
  echo "==> render gallery -> $OUT_DIR"
  aether-gallery --out-dir "$OUT_DIR"
fi

if [[ ! -f "$OUT_DIR/index.html" ]]; then
  echo "error: missing $OUT_DIR/index.html (run: pixi run -e dev gallery)" >&2
  exit 1
fi

echo "==> wipe published gallery: $DEST"
rm -rf "$DEST"
mkdir -p "$DEST"

echo "==> publish $OUT_DIR -> $DEST"
if command -v rsync >/dev/null 2>&1; then
  rsync -a "$OUT_DIR"/ "$DEST"/
else
  cp -a "$OUT_DIR"/. "$DEST"/
fi
chmod -R a+rX "$DEST"

n_panels="$(find "$DEST/panels" -type f -name '*.png' 2>/dev/null | wc -l | tr -d ' ')"
echo "==> done: $n_panels panels"
echo "    local:  $OUT_DIR/index.html"
echo "    public: $DEST/index.html"
echo "    url:    the project documentation site
