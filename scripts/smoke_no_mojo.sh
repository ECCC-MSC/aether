#!/usr/bin/env bash
# Smoke: prebuilt aether_kernels.so loads without mojo on PATH.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PATH_CLEAN=""
IFS=':' read -r -a _parts <<< "${PATH}"
for p in "${_parts[@]}"; do
  case "${p}" in
    *mojo*|*modular*|/max/*|*/max) continue ;;
  esac
  if [[ -n "${PATH_CLEAN}" ]]; then
    PATH_CLEAN="${PATH_CLEAN}:${p}"
  else
    PATH_CLEAN="${p}"
  fi
done
export PATH="${PATH_CLEAN}"
hash -r 2>/dev/null || true

if command -v mojo >/dev/null 2>&1; then
  echo "smoke_no_mojo: mojo still on PATH ($(command -v mojo)); refuse" >&2
  exit 1
fi

# shellcheck source=site_env.sh
source "${ROOT}/scripts/site_env.sh" 2>/dev/null || true
# Prefer AETHER_SMOKE_PYTHON, else CMC_SSM_PYTHON/bin/python, else pixi/local python.
PYTHON_BIN="${AETHER_SMOKE_PYTHON:-}"
overlay="${AETHER_SMOKE_PREFIX:-}"

if [[ -n "${overlay}" && -d "${overlay}/lib/python" ]]; then
  export PYTHONPATH="${overlay}/lib/python${PYTHONPATH:+:${PYTHONPATH}}"
  if [[ -z "${PYTHON_BIN}" ]]; then
    if [[ -n "${CMC_SSM_PYTHON:-}" && -x "${CMC_SSM_PYTHON}/bin/python" ]]; then
      PYTHON_BIN="${CMC_SSM_PYTHON}/bin/python"
    elif [[ -n "${CMC_SSM_PYTHON:-}" && -x "${CMC_SSM_PYTHON}" ]]; then
      PYTHON_BIN="${CMC_SSM_PYTHON}"
    fi
  fi
elif [[ -z "${PYTHON_BIN}" ]]; then
  if [[ -x "${ROOT}/.pixi/envs/dev/bin/python" ]]; then
    PYTHON_BIN="${ROOT}/.pixi/envs/dev/bin/python"
  elif [[ -x "${ROOT}/.pixi/envs/default/bin/python" ]]; then
    PYTHON_BIN="${ROOT}/.pixi/envs/default/bin/python"
  else
    PYTHON_BIN="$(command -v python3 || true)"
  fi
fi
if [[ -z "${PYTHON_BIN}" || ! -x "${PYTHON_BIN}" ]]; then
  echo "smoke_no_mojo: python not found (set AETHER_SMOKE_PYTHON or CMC_SSM_PYTHON)" >&2
  exit 1
fi

export PYTHONNOUSERSITE=1
"${PYTHON_BIN}" - <<PY
import aether
import aether._mojo as m
print("aether", aether.__version__, aether.__file__)
assert m.available(), "aether_kernels failed to load"
print("OK no-mojo smoke python=", r"""${PYTHON_BIN}""")
PY
