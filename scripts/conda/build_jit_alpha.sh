#!/usr/bin/env bash
# Build a noarch "JIT alpha" of aether for non-linux-64 consumers (macOS).
#
# Root cause: Mojo cannot cross-compile Linux -> macOS and we have no macOS
# builder, so no osx-arm64 binary artifact can be produced here. What CAN be
# produced anywhere is a pure-source package: Python + shipped .mojo sources
# (aether_kernels.mojo + aether_mojo/ + aether_kernel_parts/ already sit at the
# wheel root, so mojo.importer resolves them with zero flags). At runtime
# aether._mojo falls back to mojo.importer (JIT) — and further to SciPy when
# kernels cannot load at all. JIT needs the `mojo` conda package, pinned to
# the same max/mojo stack as pyproject.toml / boreal-io.
#
# Upload with the fortiers `alpha` label so stable stays clean:
#   AETHER_CONDA_OUTPUT=<out> AETHER_FORTIERS_CHANNEL=alpha \
#     AETHER_UPLOAD_FORTIERS_REQUIRED=1 pixi run -e packaging publish-fortiers
#
# Usage:
#   HATCH_VCS_PRETEND_VERSION=2026.10.9a1 bash scripts/conda/build_jit_alpha.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=env_common.sh
source "${ROOT}/scripts/conda/env_common.sh"

VERSION="${HATCH_VCS_PRETEND_VERSION:-${1:-}}"
if [[ -z "${VERSION}" ]]; then
  echo "usage: HATCH_VCS_PRETEND_VERSION=<calver>a<N> bash $0" >&2
  exit 1
fi
case "${VERSION}" in
  *a[0-9]*) ;;
  *) echo "jit-alpha: version '${VERSION}' is not an alpha (expected ...a<N>)" >&2; exit 1 ;;
esac

# Separate output dir: upload_fortiers.sh sweeps every aether-* artifact under
# AETHER_CONDA_OUTPUT, and the alpha label must not carry linux-64 dev builds.
export AETHER_CONDA_OUTPUT="${AETHER_JIT_ALPHA_OUTPUT:-${ROOT}/build/channel-alpha}"
rm -rf "${AETHER_CONDA_OUTPUT}"
mkdir -p "${AETHER_CONDA_OUTPUT}"

RECIPE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/aether-jit-alpha-recipe.XXXXXX")"
trap 'rm -rf "${RECIPE_DIR}"' EXIT

MAX_PIN="$(python3 -c 'import tomllib; print(tomllib.load(open("'"${ROOT}"'/pyproject.toml", "rb"))["tool"]["pixi"]["dependencies"]["max"])')"
MOJO_PIN="$(python3 -c 'import tomllib; print(tomllib.load(open("'"${ROOT}"'/pyproject.toml", "rb"))["tool"]["pixi"]["dependencies"]["mojo"])')"

cat > "${RECIPE_DIR}/recipe.yaml" <<EOF
context:
  name: aether
  version: "${VERSION}"

package:
  name: \${{ name }}
  version: \${{ version }}

source:
  path: ${ROOT}

build:
  noarch: python
  number: 0
  script:
    # Pure-source wheel: hook skips mojo compile; .mojo sources ship anyway.
    - export HATCH_VCS_PRETEND_VERSION="\${{ version }}"
    - export SETUPTOOLS_SCM_PRETEND_VERSION="\${{ version }}"
    - export AETHER_SKIP_MOJO_BUILD=1
    - python -m hatchling build
    - python -m pip install dist/*.whl --no-deps

requirements:
  host:
    - python
    - pip
    - hatchling
    - hatch-vcs
  run:
    - python >=3.12
    - numpy >=1.26
    - xarray >=2024.1
    - pyarrow >=14.0
    - scipy >=1.11
    # JIT fallback (mojo.importer) compiles .mojo at first import: pin the
    # exact pixi/boreal-io stack (both exist for osx-arm64 on max-nightly).
    - max ${MAX_PIN}
    - mojo ${MOJO_PIN}

about:
  homepage: https://github.com/ECCC-MSC/aether
  license: LGPL-3.0-or-later
  summary: aether JIT alpha (noarch; mojo.importer fallback, no prebuilt aether_kernels.so)
  description: >
    Alpha for macOS (osx-arm64) and other non-linux-64 platforms: pure Python
    plus Mojo sources, compiled at first import via mojo.importer (SciPy
    fallback remains when kernels cannot load). First kernel import pays JIT
    cost. aether-regrid / aether-maps / aether-coverage / aether-gallery CLIs
    are Python entry points and work as usual.
EOF

echo "Building aether JIT alpha ${VERSION} (noarch) -> ${AETHER_CONDA_OUTPUT}"
conda_ci_channel_args
echo "  channels: ${CONDA_CI_CHANNEL_ARGS[*]}"

if command -v rattler-build >/dev/null 2>&1; then
  rattler-build build \
    --recipe-dir "${RECIPE_DIR}" \
    --output-dir "${AETHER_CONDA_OUTPUT}" \
    "${CONDA_CI_CHANNEL_ARGS[@]}" \
    --channel-priority disabled
else
  pixi run -e packaging rattler-build build \
    --recipe-dir "${RECIPE_DIR}" \
    --output-dir "${AETHER_CONDA_OUTPUT}" \
    "${CONDA_CI_CHANNEL_ARGS[@]}" \
    --channel-priority disabled
fi

bash "${ROOT}/scripts/conda/index_channel.sh"
echo "OK: JIT alpha built. Upload with:"
echo "  AETHER_CONDA_OUTPUT=${AETHER_CONDA_OUTPUT} AETHER_FORTIERS_CHANNEL=alpha AETHER_UPLOAD_FORTIERS_REQUIRED=1 pixi run -e packaging publish-fortiers"
