#!/usr/bin/env bash
# Full H0–H3 + V0–V3 parity on a **compute node** (not the landing node).
#
# Reloads SSM between phases so horizontal georef and vertical Interp1D/vgrid
# stacks are never mixed in one process tree.
#
# Usage:
#   bash scripts/run_parity_compute.sh
#   bash scripts/run_parity_compute.sh --site7
#   pixi run test-parity
#   pixi run test-parity-site7
#
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SITE7=0
for arg in "$@"; do
  case "$arg" in
    --site7) SITE7=1 ;;
    -h|--help)
      sed -n '2,14p' "$0"
      exit 0
      ;;
    *)
      echo "unknown arg: $arg (try --site7)" >&2
      exit 2
      ;;
  esac
done

# shellcheck source=site_env.sh
source "${ROOT}/scripts/site_env.sh"
PIXI_SSM="${PIXI_SSM:?set PIXI_SSM or pixi_ssm in site.local.yaml}"
RPN_LIBS="${CMC_RPN_LIBS:?set CMC_RPN_LIBS (rpn libs parent directory)}"

_pick_georef_arch() {
  # Prefer graniterapids (oracle default); fall back to amd64.
  local base="$RPN_LIBS/20260316-beta"
  if [[ -d "$base/georef_1.6.0-inteloneapi-2025.1.0_rhel-9-graniterapids-64" ]]; then
    echo graniterapids
  else
    echo amd64
  fi
}

GEOREF_ARCH="$(_pick_georef_arch)"

_banner() {
  echo
  echo "================================================================"
  echo " $1"
  echo "================================================================"
}

# Run a phase in a subshell with a clean LD_LIBRARY_PATH, then only the
# requested SSM packages (+ pixi). Prevents stack mixing across phases.
_run_pixi() {
  local title="$1"
  shift
  local -a loads=()
  local -a cmd=()
  # Args: [ssm packages...] -- pixi-run-args...
  while [[ $# -gt 0 ]]; do
    if [[ "$1" == "--" ]]; then
      shift
      cmd=("$@")
      break
    fi
    loads+=("$1")
    shift
  done
  _banner "$title"
  (
    set -eo pipefail
    # r.load.dot reads optional vars (e.g. USE_RECURSIVE_SHORTCUTS); nounset
    # must stay off while sourcing SSM.
    set +u
    cd "$ROOT"
    unset LD_LIBRARY_PATH || true
    unset DYLD_LIBRARY_PATH || true
    local pkg
    for pkg in "${loads[@]+"${loads[@]}"}"; do
      # shellcheck disable=SC1091
      . r.load.dot "$pkg"
    done
    # shellcheck disable=SC1091
    . r.load.dot "$PIXI_SSM"
    set -u
    if ! command -v pixi >/dev/null 2>&1; then
      echo "pixi not on PATH after loading $PIXI_SSM" >&2
      exit 1
    fi
    if ((${#loads[@]})); then
      echo "SSM loads: ${loads[*]}"
    else
      echo "SSM loads: (pixi only)"
    fi
    echo "+ pixi run -e dev ${cmd[*]}"
    pixi run -e dev "${cmd[@]}"
  )
}

echo "aether compute-node parity suite"
echo "ROOT=$ROOT"
echo "georef arch=$GEOREF_ARCH"
echo "site7=$SITE7"

# Avoid ~/.local site-packages shadowing the pixi env (e.g. broken zarr/yaml).
export PYTHONNOUSERSITE=1

# --- H0: property / synthetic (includes V0 always-on; no oracle SSM) ---
_run_pixi "Phase H0 — h0+v0 (pixi only)" -- test

# --- H1–H3: horizontal georef + rmn + ezscint ---
_run_pixi "Phase H1–H3 — test-horizontal (georef $GEOREF_ARCH)" \
  "rpn/libs/20260316-beta/vgrid_6.9.11.1-inteloneapi-2025.1.0_rhel-9-${GEOREF_ARCH}-64" \
  "rpn/libs/20260316-beta/rmn_20.1.0-b6-inteloneapi-2025.1.0_rhel-9-${GEOREF_ARCH}-64" \
  "rpn/libs/20260316-beta/georef_1.6.0-inteloneapi-2025.1.0_rhel-9-${GEOREF_ARCH}-64" \
  -- test-horizontal

# --- V1: Interp1D / Extrap1D (nvhpc rmn; not the horizontal stack) ---
_run_pixi "Phase V1 — Interp1D/Extrap1D (nvhpc rmn)" \
  "rpn/libs/20260224/rmn_20.0.16-nvhpc-25.9.0_rhel-9-amd64-64" \
  -- pytest -q tests/vertical/test_vertical_parity.py tests/vertical/test_vertical_v1_visint.py -m vertical

# --- V2: vgrid cubes (intel + rmn + vgrid) ---
_run_pixi "Phase V2 — vgrid cubes (inteloneapi)" \
  "main/opt/intelcomp/master/inteloneapi-compiler_2025.3.1_amd64-64" \
  "rpn/libs/20250306/rmn_20.0.8-inteloneapi-2025.0.4_rhel-9-amd64-64" \
  "rpn/libs/20250306/vgrid_6.9.6.1-inteloneapi-2025.0.4_rhel-9-amd64-64" \
  -- pytest -q tests/vertical/test_vertical_v2_cubes.py -m vertical

# --- V3: ZRefInterp (same family as horizontal georef) ---
_run_pixi "Phase V3 — test-georef-vertical (ZRef)" \
  "rpn/libs/20260316-beta/vgrid_6.9.11.1-inteloneapi-2025.1.0_rhel-9-${GEOREF_ARCH}-64" \
  "rpn/libs/20260316-beta/rmn_20.1.0-b6-inteloneapi-2025.1.0_rhel-9-${GEOREF_ARCH}-64" \
  "rpn/libs/20260316-beta/georef_1.6.0-inteloneapi-2025.1.0_rhel-9-${GEOREF_ARCH}-64" \
  -- test-georef-vertical

if [[ "$SITE7" -eq 1 ]]; then
  _run_pixi "Phase site7 — live ops FSTs (CIOPS O, GDPS, gallery)" \
    -- pytest -q tests/horizontal -m site7
fi

_banner "Parity suite complete"
echo "All phases passed."
