#!/usr/bin/env bash
# Shared paths and environment for aether conda packaging scripts.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# shellcheck source=../site_env.sh
source "${ROOT}/scripts/site_env.sh"

# Canonical: CMC_PUBLISH_DIR (site.local / env). Alias: AETHER_PUBLISH_DIR.
if [[ -z "${AETHER_PUBLISH_DIR:-}" && -n "${CMC_PUBLISH_DIR:-}" ]]; then
  export AETHER_PUBLISH_DIR="${CMC_PUBLISH_DIR}"
fi
if [[ -z "${CMC_PUBLISH_DIR:-}" && -n "${AETHER_PUBLISH_DIR:-}" ]]; then
  export CMC_PUBLISH_DIR="${AETHER_PUBLISH_DIR}"
fi
# No absolute default — set CMC_PUBLISH_DIR / publish_dir or AETHER_PUBLISH_DIR.
export AETHER_PUBLISH_DIR="${AETHER_PUBLISH_DIR:-}"
export CMC_PUBLISH_DIR="${CMC_PUBLISH_DIR:-}"

export AETHER_PUBLISH_GROUP="${AETHER_PUBLISH_GROUP:-}"
# SSH publish target must be set by the operator (no hardcoded account@host).
export AETHER_PUBLISH_SSH_TARGET="${AETHER_PUBLISH_SSH_TARGET:-}"
if [[ -n "${AETHER_PUBLISH_DIR}" ]]; then
  export AETHER_PROD_CHANNEL="${AETHER_PROD_CHANNEL:-file://${AETHER_PUBLISH_DIR}}"
else
  export AETHER_PROD_CHANNEL="${AETHER_PROD_CHANNEL:-}"
fi
export AETHER_MAX_CHANNEL="${AETHER_MAX_CHANNEL:-https://conda.modular.com/max-nightly}"

_resolve_conda_output() {
  local candidate="${1:-${ROOT}/build/channel}"
  mkdir -p "${candidate}"
  (cd "${candidate}" && pwd)
}

export AETHER_CONDA_OUTPUT="${AETHER_CONDA_OUTPUT:-${ROOT}/build/channel}"
AETHER_CONDA_OUTPUT="$(_resolve_conda_output "${AETHER_CONDA_OUTPUT}")" || exit 1
export AETHER_CONDA_OUTPUT
export AETHER_TEST_ENV="${AETHER_TEST_ENV:-aether-test-${CI_JOB_ID:-local}}"
export AETHER_PYTHON_VERSIONS="${AETHER_PYTHON_VERSIONS:-3.12 3.13 3.14}"
export AETHER_PKG_PREFIXES="${AETHER_PKG_PREFIXES:-aether}"

# Build/test resolve deps from max-nightly + fortiers (+ conda-forge).
# Prod file:// is publish target (and optional dep source when CONDA_USE_PROD_CHANNEL=1).
conda_ci_channel_args() {
  CONDA_CI_CHANNEL_ARGS=(-c "${AETHER_MAX_CHANNEL}" -c fortiers -c conda-forge)
  if [[ "${CONDA_USE_PROD_CHANNEL:-0}" == "1" && -n "${AETHER_PUBLISH_DIR}" && -d "${AETHER_PUBLISH_DIR}/linux-64" ]]; then
    CONDA_CI_CHANNEL_ARGS=(-c "${AETHER_PROD_CHANNEL}" "${CONDA_CI_CHANNEL_ARGS[@]}")
  fi
}

# conda index / repodata only (pixi handles conda-test envs).
load_mamba() {
  local mamba_dot="${CMC_MAMBA_DOT:-${AETHER_MAMBA_DOT:-}}"
  if command -v conda >/dev/null 2>&1; then
    return 0
  fi
  if [[ -z "${mamba_dot}" || ! -e "${mamba_dot}" ]]; then
    return 0
  fi
  local restore_u=0
  [[ $- == *u* ]] && restore_u=1
  set +u
  # shellcheck disable=SC1090
  . r.load.dot "${mamba_dot}"
  (( restore_u )) && set -u
}

export CONDA_TEST_PKG="aether"
export CONDA_TEST_USE_PROD_STACK=0
export CONDA_TEST_CHANNEL="${AETHER_CONDA_OUTPUT}"
export CONDA_TEST_PROD_CHANNEL="${AETHER_PROD_CHANNEL}"
export CONDA_TEST_MAX_CHANNEL="${AETHER_MAX_CHANNEL}"
# shellcheck source=pixi_test_common.sh
source "${ROOT}/scripts/conda/pixi_test_common.sh"

aether_python() {
  if command -v pixi >/dev/null 2>&1 && [[ -f "${ROOT}/pyproject.toml" ]]; then
    pixi run -e packaging python "$@"
  else
    python3 "$@"
  fi
}

cleanup_test_env() {
  pixi_conda_test_cleanup_all
}

require_publish_dir() {
  if [[ -z "${AETHER_PUBLISH_DIR:-}" ]]; then
    echo "Set CMC_PUBLISH_DIR / publish_dir (site.local.yaml) or AETHER_PUBLISH_DIR" >&2
    return 1
  fi
}
