#!/usr/bin/env bash
# Build Python-loadable Mojo extension (aether_kernels.so).
#
# Used by the hatch wheel hook / conda recipe so published packages ship a
# precompiled .so instead of paying mojo.importer compile cost on first import.
#
# Always compile for x86-64-v3 (AVX2), never host AVX-512 (Ice Lake CI).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${ROOT}/src"
# shellcheck source=lib_mojo_isa.sh
source "${ROOT}/scripts/lib_mojo_isa.sh"

if [[ -z "${CONDA_PREFIX:-}" ]]; then
  if [[ -d "${ROOT}/.pixi/envs/dev" ]]; then
    export CONDA_PREFIX="${ROOT}/.pixi/envs/dev"
  elif [[ -d "${ROOT}/.pixi/envs/packaging" ]]; then
    export CONDA_PREFIX="${ROOT}/.pixi/envs/packaging"
  elif [[ -d "${ROOT}/.pixi/envs/default" ]]; then
    export CONDA_PREFIX="${ROOT}/.pixi/envs/default"
  fi
fi
if [[ -f "${CONDA_PREFIX:-}/etc/conda/activate.d/10-activate-max.sh" ]]; then
  # The Mojo binary needs MODULAR_HOME from the Pixi/conda activation hook.
  source "${CONDA_PREFIX}/etc/conda/activate.d/10-activate-max.sh"
fi

MOJO_BIN="${MOJO_BIN:-}"
if [[ -z "${MOJO_BIN}" ]]; then
  if command -v mojo >/dev/null 2>&1; then
    MOJO_BIN="$(command -v mojo)"
  elif [[ -x "${ROOT}/.pixi/envs/dev/bin/mojo" ]]; then
    MOJO_BIN="${ROOT}/.pixi/envs/dev/bin/mojo"
  elif [[ -x "${ROOT}/.pixi/envs/packaging/bin/mojo" ]]; then
    MOJO_BIN="${ROOT}/.pixi/envs/packaging/bin/mojo"
  elif [[ -x "${ROOT}/.pixi/envs/default/bin/mojo" ]]; then
    MOJO_BIN="${ROOT}/.pixi/envs/default/bin/mojo"
  fi
fi

if [[ -z "${MOJO_BIN}" || ! -x "${MOJO_BIN}" ]]; then
  echo "build_mojo_extensions: mojo not found (set MOJO_BIN or run pixi install)" >&2
  exit 1
fi

echo "Building Mojo shared lib -> ${SRC}/aether_kernels.so"
echo "  mojo: $("${MOJO_BIN}" --version 2>/dev/null | head -1 || true)"
echo "  target-cpu: ${MOJO_TARGET_CPU}"

"${MOJO_BIN}" build --target-cpu "${MOJO_TARGET_CPU}" "${SRC}/aether_kernels.mojo" --emit shared-lib -o "${SRC}/aether_kernels.so" -I "${SRC}"

ls -la "${SRC}/aether_kernels.so"
# Assert while build RPATH still resolves KGEN; strip after so overlays can use py312.
aether_assert_no_avx512 "${SRC}/aether_kernels.so"
aether_assert_ldd_ok "${SRC}/aether_kernels.so"
aether_strip_mojo_rpath "${SRC}/aether_kernels.so"
echo "OK: Mojo extension built (${MOJO_TARGET_CPU})"
