#!/usr/bin/env bash
# Fail if any argument is an ELF with AVX-512 / zmm instructions.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=lib_mojo_isa.sh
source "${ROOT}/scripts/lib_mojo_isa.sh"
aether_assert_no_avx512 "$@"
