#!/usr/bin/env bash
# Copy GESPS wind interp fixtures for aether↔d.cstintrp parity.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${AETHER_GESPS_WIND_DIR:-$ROOT/tests/data/gesps_wind_interp}"
mkdir -p "$DEST"

WORK="${GESPS_INTERP_WORK:-"${CMC_OPS_SUITES_ROOT:-}/gesps_20260317/forecast/work/20260812000000/main/surge_prog/loop_ensemble/loop_hours/forcings/interp_forcings+0+48+wind/work"}"
GRID="${GESPS_GRID_FST:-""}"

SRC_MASKED="$WORK/2026081200_wind_0_masked"
GOLD="$WORK/2026081200_wind_eorca12_interpolated"

for f in "$SRC_MASKED" "$GOLD" "$GRID"; do
  if [[ ! -r "$f" ]]; then
    echo "ERROR: missing readable source: $f" >&2
    exit 1
  fi
done

echo "Copying fixtures → $DEST"
cp -a "$SRC_MASKED" "$DEST/src_wind_0_masked"
cp -a "$GRID" "$DEST/grid_eorca12.fst"
cp -a "$GOLD" "$DEST/gold_interpolated"

ls -lh "$DEST/src_wind_0_masked" "$DEST/grid_eorca12.fst" "$DEST/gold_interpolated"
echo "Done."
