#!/usr/bin/env bash
# Install aether from indexed build/channel via pixi; run non-site7/non-georef tests.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=env_common.sh
source "${ROOT}/scripts/conda/env_common.sh"
# shellcheck source=../lib_mojo_isa.sh
source "${ROOT}/scripts/lib_mojo_isa.sh"

ensure_pixi_ci
conda_ci_channel_args

FAIL=0
PASS=0
log_pass() { echo "PASS: $*"; PASS=$((PASS + 1)); }
log_fail() { echo "FAIL: $*"; FAIL=$((FAIL + 1)); }

if ! ls "${AETHER_CONDA_OUTPUT}/linux-64"/aether-*.conda &>/dev/null 2>&1; then
  echo "No aether conda packages built under ${AETHER_CONDA_OUTPUT}/linux-64" >&2
  exit 1
fi
if [[ ! -f "${AETHER_CONDA_OUTPUT}/linux-64/repodata.json" ]]; then
  echo "Missing repodata.json; run index_channel before conda-test" >&2
  exit 1
fi

unset LD_LIBRARY_PATH
pixi_conda_test_cleanup_all

MAX_PIN="$(python3 -c 'import tomllib; print(tomllib.load(open("pyproject.toml", "rb"))["tool"]["pixi"]["dependencies"]["max"])')"

for py in ${AETHER_PYTHON_VERSIONS}; do
  echo "=== Python ${py} (pixi) ==="
  work=$(pixi_conda_test_workdir "${py}")

  write_pixi_conda_test_manifest "${work}" "${py}" \
    "max = \"${MAX_PIN}\"" \
    'numpy = ">=1.26"' \
    'xarray = ">=2024.1"' \
    'pyarrow = ">=14.0"' \
    'scipy = ">=1.11"' \
    'pytest = "*"' \
    "$(pixi_conda_test_pkg_dep "${py}")"

  if ! pixi_conda_test_install "${work}"; then
    log_fail "pixi install python=${py} (max + aether)"
    pixi_conda_test_cleanup "${work}"
    continue
  fi

  if pixi_conda_test_run "${work}" python -c "import aether; print(aether.__version__, aether.__file__)"; then
    log_pass "import aether py${py}"
  else
    log_fail "import aether py${py}"
    pixi_conda_test_cleanup "${work}"
    continue
  fi

  if pixi_conda_test_run "${work}" python -c "
from pathlib import Path
import aether
import aether._mojo as m
root = Path(aether.__file__).resolve().parent.parent
so = root / 'aether_kernels.so'
assert so.is_file() or (root / 'aether_kernels.mojo').is_file(), root
ok = m.available()
print('mojo available', ok, 'root', root)
assert ok, 'aether_kernels failed to load from package'
print('so', so if so.is_file() else 'missing')
"; then
    log_pass "mojo extension loadable py${py}"
  else
    log_fail "mojo extension loadable py${py}"
  fi

  so_path="$(pixi_conda_test_run "${work}" python -c "from pathlib import Path; import aether; print(Path(aether.__file__).resolve().parent.parent / 'aether_kernels.so')" | tail -n1)"
  if [[ -f "${so_path}" ]]; then
    if bash "${ROOT}/scripts/assert_avx2.sh" "${so_path}"; then
      log_pass "AVX2-only .so py${py}"
    else
      log_fail "AVX-512 leaked in .so py${py}"
    fi
    if pixi_conda_test_run "${work}" bash -c "source '${ROOT}/scripts/lib_mojo_isa.sh'; aether_assert_ldd_ok '${so_path}'"; then
      log_pass "ldd .so py${py}"
    else
      log_fail "ldd .so py${py}"
    fi
  else
    log_fail "no aether_kernels.so to assert AVX2 py${py}"
  fi

  echo "=== pytest (not site7/georef) python ${py} ==="
  if pixi_conda_test_run "${work}" env -u PYTHONPATH PYTHONNOUSERSITE=1 \
    pytest -vrf -m "not site7 and not georef" "${ROOT}/tests"; then
    log_pass "pytest unit py${py}"
  else
    log_fail "pytest unit py${py}"
  fi

  pixi_conda_test_cleanup "${work}"
done

echo "=== aether conda test summary: ${PASS} passed, ${FAIL} failed ==="
[[ "${FAIL}" -eq 0 ]]
