# Shared Mojo ISA pin (source from other scripts).
# linux-64:  x86-64-v3 = AVX2 + FMA + BMI2. Not AVX-512 (x86-64-v4 / Ice Lake).
# osx-arm64: apple-m1 baseline (every Apple Silicon Mac). No AVX-512 concept.
# Do not mix --target-cpu with --march / --mcpu.
# shellcheck shell=bash

AETHER_UNAME_S="$(uname -s 2>/dev/null || echo unknown)"
AETHER_UNAME_M="$(uname -m 2>/dev/null || echo unknown)"

if [[ -z "${MOJO_TARGET_CPU:-}" ]]; then
  if [[ "${AETHER_UNAME_S}" == "Darwin" ]]; then
    MOJO_TARGET_CPU="apple-m1"
  else
    MOJO_TARGET_CPU="x86-64-v3"
  fi
fi

# Mojo embeds absolute RPATH to the build env. That breaks loadpy312 overlay
# consumers (python RPATH is ignored when the .so has its own DT_RPATH).
# Strip it so py312's $ORIGIN/../lib (and CONDA_PREFIX/lib) can resolve KGEN.
# macOS: same idea via install_name_tool on LC_RPATH entries (@rpath resolves
# against the consumer's own runpath search list afterwards).
aether_strip_mojo_rpath() {
  local f pe=""
  if [[ "$#" -lt 1 ]]; then
    echo "strip_mojo_rpath: no files" >&2
    return 1
  fi
  for f in "$@"; do
    if [[ ! -f "${f}" ]]; then
      echo "strip_mojo_rpath: missing ${f}" >&2
      return 1
    fi
  done
  if [[ "${AETHER_UNAME_S}" == "Darwin" ]]; then
    if ! command -v install_name_tool >/dev/null 2>&1; then
      echo "strip_mojo_rpath: install_name_tool not found (Xcode CLT required)" >&2
      return 1
    fi
    local rpaths rp
    for f in "$@"; do
      rpaths="$(otool -l "${f}" 2>/dev/null | awk '/cmd LC_RPATH/{getline; getline; print $2}')"
      for rp in ${rpaths}; do
        install_name_tool -delete_rpath "${rp}" "${f}"
        echo "strip_mojo_rpath: removed LC_RPATH ${rp} from ${f}"
      done
    done
    return 0
  fi
  if command -v patchelf >/dev/null 2>&1; then
    pe="$(command -v patchelf)"
  elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/patchelf" ]]; then
    pe="${CONDA_PREFIX}/bin/patchelf"
  elif [[ -n "${PREFIX:-}" && -x "${PREFIX}/bin/patchelf" ]]; then
    pe="${PREFIX}/bin/patchelf"
  fi
  if [[ -z "${pe}" ]]; then
    echo "strip_mojo_rpath: patchelf not found (add packaging dep)" >&2
    return 1
  fi
  for f in "$@"; do
    "${pe}" --remove-rpath "${f}"
    echo "strip_mojo_rpath: removed RPATH from ${f}"
  done
}

aether_with_runtime_libs() {
  # Prefer the active conda/pixi prefix (max ships libKGEN*).
  local p
  for p in "${CONDA_PREFIX:-}" "${PREFIX:-}"; do
    if [[ -n "${p}" && -d "${p}/lib" ]]; then
      if [[ "${AETHER_UNAME_S}" == "Darwin" ]]; then
        case ":${DYLD_FALLBACK_LIBRARY_PATH:-}:" in
          *":${p}/lib:"*) ;;
          *) export DYLD_FALLBACK_LIBRARY_PATH="${p}/lib${DYLD_FALLBACK_LIBRARY_PATH:+:${DYLD_FALLBACK_LIBRARY_PATH}}" ;;
        esac
      else
        case ":${LD_LIBRARY_PATH:-}:" in
          *":${p}/lib:"*) ;;
          *) export LD_LIBRARY_PATH="${p}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" ;;
        esac
      fi
      return 0
    fi
  done
}

# x86-64 only: AVX-512 / zmm cannot appear in arm64 or Darwin builds.
aether_assert_no_avx512() {
  local f
  if [[ "$#" -lt 1 ]]; then
    echo "assert_no_avx512: no files" >&2
    return 1
  fi
  if [[ "${AETHER_UNAME_M}" != "x86_64" ]]; then
    echo "assert_no_avx512: skipped (${AETHER_UNAME_S}/${AETHER_UNAME_M} is not x86-64)"
    return 0
  fi
  for f in "$@"; do
    if [[ ! -f "${f}" ]]; then
      echo "assert_no_avx512: missing ${f}" >&2
      return 1
    fi
    if objdump -d "${f}" 2>/dev/null | grep -Eiq 'zmm[0-9]|avx512'; then
      echo "assert_no_avx512: AVX-512 / zmm found in ${f}"
      return 1
    fi
  done
  echo "assert_no_avx512: ok ($*)"
}

aether_assert_ldd_ok() {
  local f line
  if [[ "$#" -lt 1 ]]; then
    echo "assert_ldd_ok: no files" >&2
    return 1
  fi
  aether_with_runtime_libs
  # macOS has no ldd; otool -L lists install names without resolving them, so
  # this only echoes the table (resolution is validated by import at test time).
  if [[ "${AETHER_UNAME_S}" == "Darwin" ]]; then
    for f in "$@"; do
      if [[ ! -f "${f}" ]]; then
        echo "assert_ldd_ok: missing ${f}" >&2
        return 1
      fi
      otool -L "${f}"
    done
    echo "assert_ldd_ok: otool -L listed (Darwin; resolution checked on import)"
    return 0
  fi
  for f in "$@"; do
    if [[ ! -f "${f}" ]]; then
      echo "assert_ldd_ok: missing ${f}" >&2
      return 1
    fi
    while IFS= read -r line; do
      if [[ "${line}" == *"not found"* ]]; then
        echo "assert_ldd_ok: unresolved library in ${f}: ${line}"
        return 1
      fi
    done < <(ldd "${f}" 2>/dev/null || true)
  done
  echo "assert_ldd_ok: ok ($*)"
}
