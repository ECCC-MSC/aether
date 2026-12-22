#!/usr/bin/env bash
# Upload aether .conda artifacts to the fortiers channel on anaconda.org.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=env_common.sh
source "${ROOT}/scripts/conda/env_common.sh"
# shellcheck source=load_ci_secrets.sh
source "${ROOT}/scripts/conda/load_ci_secrets.sh"

OWNER="${AETHER_FORTIERS_OWNER:-fortiers}"
CHANNEL="${AETHER_FORTIERS_CHANNEL:-}"
API_KEY="${ANACONDA_API_KEY:-${AETHER_ANACONDA_API_KEY:-}}"
FORCE="${AETHER_FORTIERS_FORCE:-}"

read -r -a AETHER_PKG_PREFIXES_ARR <<< "${AETHER_PKG_PREFIXES}"

rattler_upload() {
  if command -v rattler-build >/dev/null 2>&1; then
    rattler-build upload anaconda "$@"
  else
    pixi run -e packaging rattler-build upload anaconda "$@"
  fi
}

if [[ -z "${API_KEY}" ]]; then
  if [[ "${AETHER_UPLOAD_FORTIERS_REQUIRED:-0}" == "1" ]]; then
    echo "ANACONDA_API_KEY (or AETHER_ANACONDA_API_KEY) required for fortiers upload" >&2
    exit 1
  fi
  echo "SKIP fortiers upload: ANACONDA_API_KEY not set"
  exit 0
fi

export ANACONDA_API_KEY="${API_KEY}"

upload_args=(-v -o "${OWNER}")
if [[ -n "${CHANNEL}" ]]; then
  upload_args+=(-c "${CHANNEL}")
fi
if [[ "${FORCE}" == "1" ]]; then
  upload_args+=(-f)
fi

echo "Uploading aether packages -> anaconda.org/${OWNER}"
[[ -n "${CHANNEL}" ]] && echo "  label: ${CHANNEL}"
echo "  source: ${AETHER_CONDA_OUTPUT}"

uploaded=0
already=0
for subdir in linux-64 noarch; do
  src="${AETHER_CONDA_OUTPUT}/${subdir}"
  [[ -d "${src}" ]] || continue
  for prefix in "${AETHER_PKG_PREFIXES_ARR[@]}"; do
    shopt -s nullglob
    for artifact in "${src}/${prefix}"-*.conda; do
      name=$(basename "${artifact}")
      echo "  ${subdir}: ${name}"
      upload_log="$(mktemp)"
      if rattler_upload "${upload_args[@]}" "${artifact}" >"${upload_log}" 2>&1; then
        uploaded=$((uploaded + 1))
        cat "${upload_log}"
      else
        cat "${upload_log}" >&2
        if grep -Eqi 'already exists' "${upload_log}"; then
          echo "  note: ${name} already on fortiers (idempotent OK)"
          already=$((already + 1))
        else
          echo "  WARN: fortiers upload failed for ${name} (use AETHER_FORTIERS_FORCE=1 to replace)" >&2
        fi
      fi
      rm -f "${upload_log}"
    done
    shopt -u nullglob
  done
done

if [[ "${uploaded}" -eq 0 && "${already}" -eq 0 ]]; then
  echo "No aether .conda packages uploaded from ${AETHER_CONDA_OUTPUT}" >&2
  if [[ "${AETHER_UPLOAD_FORTIERS_REQUIRED:-0}" == "1" ]]; then
    exit 1
  fi
  exit 0
fi

echo "Uploaded ${uploaded} package(s) to https://anaconda.org/${OWNER} (${already} already present)"
