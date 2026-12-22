# Validation hub

**Claim:** horizontal remaps match librmn/georef/ezscint within float32-class
product tolerances; vertical float64 kernels match pinned Interp1D/vgrid oracles
at ULP-class (`1e-12`–`1e-10`). Neither path claims bitwise identity against
float32 oracles.

## Claim strengths

| Axis | Hardest claim | Softer / product claim | Evidence |
|------|---------------|------------------------|----------|
| **Horizontal** | Mojo↔NumPy COO `≤ 1e-12`; `gdll` lon/lat float32-class | georef `IR_*` / `gdllsval` method tols | [parity/horizontal.md](parity/horizontal.md) |
| **Vertical** | Interp1D/Extrap1D `≤ 1e-12`; vgrid cubes `≤ 1e-10` | ZRefInterp float32 product tols; TestVI surface acceptance | [parity/vertical.md](parity/vertical.md) |

Horizontal georef / ezscint fields are float32; aether weights are float64.
Vertical SSM pins differ from the horizontal georef stack — do not mix loads.

Speed defaults and benches: [performance.md](performance.md).
Feature matrix: [parity/feature-matrix.md](parity/feature-matrix.md).

## Quick command map

Layout: H0 under [`tests/horizontal/`](../tests/horizontal/), V0 under
[`tests/vertical/`](../tests/vertical/). CLI: `pixi run -e dev aether-test
SUITE` (`h0` / `v0` / `h` / `v` / `all` / `site7`; `--except PATTERN` → `-k`).

| Layer | When it runs | What it proves |
|-------|----------------|----------------|
| H0 + V0 (default) | `pixi run test` / `test-synthetic` / `aether-test h0v0` | Identity, mass/ordering, Mojo↔NumPy COO `≤ 1e-12` |
| All collected (no `-m`) | `pixi run test-all` / `aether-test pytest-all` | H0+V0 + oracles/site7 in one process (skip if SSM/data missing) |
| H0 / V0 alone | `test-h0` / `test-v0` | Property / Mojo self-checks |
| Mojo CSR ↔ SciPy apply | `pytest tests/horizontal/test_mojo_csr_apply.py` | Production apply matches SciPy CSR (f32/f64) |
| Ops GEPS apply | `pytest tests/horizontal/test_geps_ens_pres.py -m site7 -s` | Live Z→L cubes; SciPy↔Mojo + printed speedup |
| H1 geometry (`gdll`) | `aether-test h1` / `test-horizontal` (`-m rmn_grid`) | lon/lat vs librmn `c_gdll` |
| H2 georef field parity | `aether-test h2` / `test-georef` | Analytic field through aether and libgeoref |
| H3 ezscint field | `aether-test h3` / `test-ezscint` | nearest/linear vs `c_gdllsval` |
| H1–H3 (3 processes) | `pixi run test-h` / `aether-test h` | georef → rmn_grid → ezscint |
| Vertical V1–V2 | `pixi run test-vertical` / `aether-test v1v2` | Interp1D/Extrap1D + vgrid cubes |
| Vertical V3 (ZRefInterp) | `pixi run test-georef-vertical` / `aether-test v3` | georef `ZRefInterp` float32 |
| Full vertical wrapper | `pixi run test-v` / `aether-test v` | v0 → V1V2 → V3 |
| **Full H+V (compute node)** | `pixi run test-parity` / `aether-test all` | Phased SSM: H0 → H1–H3 → V1 → V2 → V3 |
| Full H+V + site7 | `pixi run test-parity-site7` / `aether-test all --site7` | Same + `-m site7` |
| Gallery / ops smoke | `aether-gallery` (manual / site7) | Visual / ops remaps (not a numerical oracle) |
| Perf scoreboard | `pixi run -e dev perf` | [`docs/perf/results.jsonl`](perf/results.jsonl) + [`scoreboard.md`](perf/scoreboard.md) |

Run `test-parity` on a **compute node**, not the landing node. The wrapper
[`scripts/run_parity_compute.sh`](../scripts/run_parity_compute.sh) reloads SSM
between phases so horizontal georef and vertical Interp1D/vgrid stacks are not
mixed. Each phase runs under **`pixi run -e dev`** (needs `boreal-io` for CI
O/U FSTs). Type-matrix gallery reps include **`O_regional`** / **`X_regional`**
(CIOPS prog or CI `O.fstd` / `X.fstd` fallback).

## Where to go next

| Doc | Role |
|-----|------|
| [parity/horizontal.md](parity/horizontal.md) | H evidence, tols, matrices |
| [parity/vertical.md](parity/vertical.md) | V evidence, SSM pins, coverage |
| [checklist.md](implementation/checklist.md) | Single todo / done checkbox list |
| [science-progress.md](implementation/science-progress.md) | Scientific problem → solution log |
| [performance.md](performance.md) | Apply/build defaults; [perf/scoreboard.md](perf/scoreboard.md) |
| [guide/gotchas.md](guide/gotchas.md) | Practical pitfalls |
