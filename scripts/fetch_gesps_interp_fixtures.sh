#!/usr/bin/env bash
# Copy GESPS interp_forcings fixtures (pressure, ice, current, i_vel, w_temp, salinity).
# Wind stays on scripts/fetch_gesps_wind_interp_fixtures.sh.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
KIND="${1:-}"
if [[ -z "$KIND" ]]; then
  echo "Usage: $0 {pressure|ice|current|i_vel|w_temp|salinity}" >&2
  exit 2
fi

DEST="${AETHER_GESPS_INTERP_DIR:-$ROOT/tests/data/gesps_${KIND}_interp}"
mkdir -p "$DEST"

DATE="${GESPS_DATE:-20260812000000}"
DATE_SHORT="${GESPS_DATE_SHORT:-2026081200}"
ENS="${GESPS_ENS:-0}"
HOUR="${GESPS_HOUR:-48}"
BASE="${GESPS_INTERP_BASE:-"${CMC_OPS_SUITES_ROOT:-}/gesps_20260317/forecast/work/${DATE"}/main/surge_prog/loop_ensemble/loop_hours/forcings}"
if [[ -n "${GESPS_INTERP_WORK:-}" ]]; then
  WORK="$GESPS_INTERP_WORK"
else
  WORK=""
  for d in "$BASE/interp_forcings+${ENS}+${HOUR}+${KIND}" \
           "$BASE/interp_forcings+${ENS}+${HOUR}+${KIND}^last"; do
    if [[ -d "$d/work" ]]; then
      WORK="$d/work"
      break
    fi
  done
  WORK="${WORK:-$BASE/interp_forcings+${ENS}+${HOUR}+${KIND}/work}"
fi
GRID="${GESPS_GRID_FST:-""}"
TMASK="${GESPS_TMASK_FST:-""}"

pick_first() {
  local f
  for f in "$@"; do
    if [[ -n "$f" && -r "$f" ]]; then
      echo "$f"
      return 0
    fi
  done
  return 1
}

SRC=""
for cand in \
  "$WORK/${DATE_SHORT}_${KIND}_${ENS}_masked" \
  "$WORK"/${DATE_SHORT}_${KIND}_*_masked
do
  [[ -r "$cand" ]] || continue
  [[ "$cand" == *iau* ]] && continue
  SRC="$cand"
  break
done
GOLD="$(pick_first \
  "$WORK/${DATE_SHORT}_${KIND}_eorca12_interpolated_pre_trsh" \
  "$WORK/${DATE_SHORT}_${KIND}_eorca12_interpolated" \
  || true)"
GOLD_BV="$(pick_first \
  "$WORK/${DATE_SHORT}_${KIND}_eorca12_interpolated.before_vert_interp" \
  || true)"
GOLD_AV="$(pick_first \
  "$WORK/${DATE_SHORT}_${KIND}_eorca12_interpolated.after_vert_interp" \
  || true)"

if [[ -z "${SRC:-}" || ! -r "$GRID" ]]; then
  echo "ERROR: missing source or dest grid" >&2
  echo "  WORK=$WORK" >&2
  echo "  SRC=${SRC:-missing}" >&2
  echo "  GRID=$GRID" >&2
  if [[ -d "$WORK" ]]; then
    echo "  work dir listing:" >&2
    ls -lh "$WORK" >&2 || true
  fi
  exit 1
fi

echo "Copying $KIND fixtures → $DEST"
cp -a "$SRC" "$DEST/src_masked"
cp -a "$GRID" "$DEST/grid_eorca12.fst"
if [[ -n "${GOLD:-}" ]]; then
  cp -a "$GOLD" "$DEST/gold_interpolated"
fi
if [[ -n "${GOLD_BV:-}" ]]; then
  cp -a "$GOLD_BV" "$DEST/gold_before_vert"
fi
if [[ -n "${GOLD_AV:-}" ]]; then
  cp -a "$GOLD_AV" "$DEST/gold_after_vert"
fi
if [[ "$KIND" == "w_temp" || "$KIND" == "salinity" ]]; then
  if [[ -r "$TMASK" ]]; then
    cp -a "$TMASK" "$DEST/tmask_eORCA12.fst"
  fi
fi

ls -lh "$DEST"
echo "Done."
