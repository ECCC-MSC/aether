# Vertical remapping — validation report

**Audience:** maintainers of librmn (`Interp1D` / `Extrap1D`), vgrid (`Cvgd_levels*`),
ezinterpv (`N_Visint`), and georef (`ZRefInterp`).

**Claim:** for float64 kernel math (FindPos, all four interps, lapserate/fixed
extrap, Visint-composed pipelines, and vgrid level cubes), aether agrees with
pinned SSM oracles to within `1e-12`–`1e-10` absolute. Surface-layer paths match
TestVI’s own published answers at TestVI’s own tolerances. The georef
`ZRefInterp` facade matches float32 georef within method-specific tolerances
larger than ULPs (by design of the float32 path).

**Status:** M0–M6 landed. Checkboxes: [checklist.md](../implementation/checklist.md).
Hub: [validation.md](../validation.md). Incidents:
[science-progress.md](../implementation/science-progress.md).

## Highlights

| Strength | Tolerance | Where |
|----------|-----------|-------|
| FindPos exact | integer equality | V1 vs `Interp1D_FindPos_X8` |
| Float64 ULP-class | `max‖Δ‖ ≤ 1e-12` | Interp1D / Extrap1D / Visint-composed |
| Float64 tight | `max‖Δ‖ ≤ 1e-10` | vgrid `Cvgd_levels*` |
| TestVI acceptance | state `1.6e-5`, deriv `2e-5` | surface / surfacewind |
| Float32 product | NEAREST/LINEAR `1e-4`; CUBIC* `5e-4` | ZRefInterp V3 |

| Library path | Verdict |
|--------------|---------|
| librmn Interp1D/Extrap1D | **Hard** float64 match (V1) |
| vgrid cubes (listed vcodes) | **Hard** float64 match (V2) |
| Visint-composed (no live `N_Visint`) | **Hard** vs composed Cvgd+Interp1D |
| TestVI surface 7–11, 8, 13 | **Acceptance** at TestVI tols |
| georef ZRefInterp | **Product** float32 tols (V3) |

```bash
# V1 Interp1D
. r.load.dot rpn/libs/20260224/rmn_20.0.16-nvhpc-25.9.0_rhel-9-amd64-64
pixi run test-vertical

# V2 cubes (load intel first)
. r.load.dot main/opt/intelcomp/master/inteloneapi-compiler_2025.3.1_amd64-64
. r.load.dot rpn/libs/20250306/rmn_20.0.8-inteloneapi-2025.0.4_rhel-9-amd64-64
. r.load.dot rpn/libs/20250306/vgrid_6.9.6.1-inteloneapi-2025.0.4_rhel-9-amd64-64
pixi run test-vertical

# V3 ZRef (horizontal georef stack)
. r.load.dot rpn/libs/20260316-beta/georef_1.6.0-inteloneapi-2025.1.0_rhel-9-graniterapids-64
# (+ matching vgrid/rmn — see §4.3)
pixi run test-georef-vertical
```

## Milestone / layer status (M0–M6 · V0–V3)

Progress checkboxes live only in [checklist.md](../implementation/checklist.md)#done.
Architecture: vgrid descriptors → lnP/height cubes → FindPos → Interp1D
(+ Extrap1D) → remapped field. Horizontal `IV_*` / `Extrap` are **not**
vertical.

| ID | Status | Notes |
|----|--------|-------|
| **M0** | Met | FindPos + linear + clamped; V0 + V1 |
| **M1** | Met | nearest / cubic-lagrange / cubic-with-derivs |
| **M2** | Met | lapserate / fixed / abort |
| **M3 / M3b** | Met | vcodes 2001/1001/5005 + 5100/4001/21001/21002 |
| **M4** | Met | Visint facade vs composed Cvgd+Interp1D |
| **M5** | Met | ZRefInterp V3 |
| **M6** | Met | surface / surfacewind TestVI 7–15 |
| **V0** | Met | always-on property + Mojo + surface goldens |
| **V1–V3** | Met | phased SSM in `test-parity` |

### Standing exclusions

- Do not port SPI / Tcl / FSTD vertical UX.
- Do not enable Mojo in georef/ZRef children until kernel V1 is green.
- Gallery / viz stay Python-only.
- Horizontal georef SSM ≠ vertical ezinterpv SSM.

---

## Details

## 1. Scope of the claim

| In scope | Out of scope |
|----------|--------------|
| FindPos indices | SPI / Tcl / FSTD UX |
| Interp1D: nearest, linear, cubic Lagrange, cubic-with-derivs | Horizontal `IV_*` / GPC |
| Extrap1D: clamped, lapserate, fixed, abort | Live ctypes `N_Visint` (SSM ships static `.a` only) |
| Surface / surfacewind orchestration + TestVI SL stubs | Production physics library SL (we use TestVI stubs) |
| vcode cubes: 2001, 1001, 1002, 5002, 5005, 5100, 4001, 21001, 21002 | Vcodes not listed |
| Georef ZRefInterp subset: NEAREST/LINEAR/CUBIC* × CLAMPED/LAPSERATE on `LVL_PRES` | ZRef `fixed` / `abort` / height-level enums beyond PRES |

### What “bit identical” means here

| Strength | Definition used in this report | Where claimed |
|----------|--------------------------------|---------------|
| **Exact** | Integer arrays equal elementwise | FindPos vs `Interp1D_FindPos_X8` |
| **Float64 ULP-class** | `max‖Δ‖_∞ ≤ 1e-12` with `rtol=0` | Interp1D / Extrap1D / Visint-composed |
| **Float64 tight** | `max‖Δ‖_∞ ≤ 1e-10` with `rtol=0` | `Cvgd_levels_8` / `Cvgd_levels_2ref_8` |
| **TestVI acceptance** | `‖Δstate‖_∞ ≤ 1.6e-5`, `‖Δderiv‖_∞ ≤ 2e-5` | Surface cases 7–11, 8, 13 |
| **Float32 product** | Method-dependent `METHOD_TOL` vs georef float32 | ZRefInterp V3 |

We do **not** claim bitwise identity of IEEE bit patterns against every compiler
or every optimization level. We claim agreement against the **pinned SSM
binaries** below, under the stated absolute tolerances, with `rtol=0` wherever
float64 oracles apply.

---

## 2. Architecture under test

```mermaid
flowchart TB
  subgraph oracles ["Pinned oracles (SSM)"]
    RMN["librmn 20.0.16<br/>Interp1D_*8_ / Extrap1D_*8_"]
    VGD["libvgrid 6.9.6.1<br/>Cvgd_levels_8 / _2ref_8"]
    GEO["libgeoref 1.6.0<br/>ZRefInterp float32"]
    TVI["TestVI.f90 goldens<br/>cases 7–15 literals"]
  end

  subgraph aether ["aether.vertical"]
    FP["find_pos"]
    I["interp_*"]
    E["apply_extrap"]
    L["levels / levels_visint_lnp_mb"]
    VI["VerticalInterpolator<br/>videfset / visint"]
    SURF["surface_remap<br/>+ SL stubs"]
    ZR["ZRefInterpolator"]
  end

  FP --> RMN
  I --> RMN
  E --> RMN
  L --> VGD
  VI --> VGD
  VI --> RMN
  SURF --> TVI
  ZR --> GEO
```

### Dual-coordinate surface path (M6)

Surface / surfacewind is intentionally **not** a single-coordinate remap:

```mermaid
flowchart LR
  P0["P0 mb"] --> LNP["lnP cubes<br/>vcode 5005 A/B"]
  LNP --> POS["FindPos"]
  POS --> INTERP["Interp1D clamp<br/>on lnP"]
  SL["z0, ilmo, hbound<br/>[+ lat]"] --> FLUX["SL fluxGradient"]
  Z["z_src / z_dst m"] --> FLUX
  FLUX --> JOIN["cubic join<br/>dtdlnp at SL top"]
  INTERP --> JOIN
  JOIN --> EX["Extrap1D_Surface*<br/>on height"]
  Z --> EX
```

FindPos and interpolation stay on **lnP**. Surface-layer physics and
`Extrap1D_Surface*` run on **height in metres**. That matches
`VerticalInterpolation_Body_90.inc` (~L539–802).

---

## 3. Validation layers

```mermaid
flowchart TB
  V0["V0 — always on<br/>property + Mojo↔NumPy + TestVI surface"]
  V1["V1 — ctypes librmn Interp1D/Extrap1D"]
  V2["V2 — ctypes libvgrid cubes"]
  V3["V3 — ctypes libgeoref ZRefInterp"]
  V0 --> V1
  V1 --> V2
  V2 --> V3
```

| Layer | Marker / command | Oracle | Arrays | Pass criterion |
|-------|------------------|--------|--------|----------------|
| **V0** | always-on (`pixi run test` / `test-synthetic`) | none / self | float64 | Identity, clamp edges, abort raises, Mojo↔NumPy `≤ 1e-12` |
| **V0-surface** | always-on `tests/vertical/test_vertical_surface.py` | TestVI answer literals | float64 state; SL float32 internals | state `1.6e-5`, deriv `2e-5` |
| **V1** | `-m vertical` / `pixi run test-vertical` | `interp1d_*8_` / `extrap1d_*8_` | float64 `(n_ij, n_lev)` | `max‖Δ‖ ≤ 1e-12` (`rtol=0`); FindPos exact |
| **V2** | same marker | `Cvgd_levels_8` / `Cvgd_levels_2ref_8` | float64 | `max‖Δ‖ ≤ 1e-10` (`rtol=0`) |
| **V3** | `-m georef_vertical` / `pixi run test-georef-vertical` | `ZRefInterp` float32 | float32 field | NEAREST/LINEAR `1e-4`; CUBIC* `5e-4` |

Layout convention (all V1/V2 kernels): C-contiguous `(n_ij, n_lev)` with levels
contiguous per column — the same logical shape as Fortran Interp1D, with
**0-based** `posn` in aether corresponding to Fortran **1-based** `posn − 1`.

---

## 4. Pinned SSM stacks

Three stacks are required. They are **not** interchangeable with the horizontal
georef stack used for `test-georef`.

### 4.1 Kernel / Visint V1 — librmn Interp1D

| Component | Package |
|-----------|---------|
| rmn | `rpn/libs/20260224/rmn_20.0.16-nvhpc-25.9.0_rhel-9-amd64-64` |
| pixi | ``pixi_ssm` in site.local.yaml` |

```bash
. r.load.dot rpn/libs/20260224/rmn_20.0.16-nvhpc-25.9.0_rhel-9-amd64-64
. r.load.dot "${PIXI_SSM:-}"
pixi run test-vertical
```

Oracle symbols (ctypes, `tests/support/vertical_oracle.py`):
`Interp1D_FindPos_X8`, `Interp1D_Linear_X8`, `Interp1D_NearestNeighbour_X8`,
`Interp1D_CubicLagrange_X8`, `Interp1D_CubicWithDerivs_X8`,
`Extrap1D_LapseRate_X8`, `Extrap1D_Fixed_X8`.

### 4.2 Cube V2 — libvgrid

| Component | Package |
|-----------|---------|
| Intel oneAPI runtime | `main/opt/intelcomp/master/inteloneapi-compiler_2025.3.1_amd64-64` |
| rmn (vgrid link) | `rpn/libs/20250306/rmn_20.0.8-inteloneapi-2025.0.4_rhel-9-amd64-64` |
| vgrid | `rpn/libs/20250306/vgrid_6.9.6.1-inteloneapi-2025.0.4_rhel-9-amd64-64` |

```bash
. r.load.dot main/opt/intelcomp/master/inteloneapi-compiler_2025.3.1_amd64-64
. r.load.dot rpn/libs/20250306/rmn_20.0.8-inteloneapi-2025.0.4_rhel-9-amd64-64
. r.load.dot rpn/libs/20250306/vgrid_6.9.6.1-inteloneapi-2025.0.4_rhel-9-amd64-64
. r.load.dot "${PIXI_SSM:-}"
pixi run test-vertical
```

The Intel package must be loaded **first** — otherwise `librmn.so` fails to
resolve `libirng.so`.

### 4.3 ZRef V3 — georef (horizontal stack)

| Component | Package |
|-----------|---------|
| vgrid | `rpn/libs/20260316-beta/vgrid_6.9.11.1-inteloneapi-2025.1.0_rhel-9-graniterapids-64` |
| rmn | `rpn/libs/20260316-beta/rmn_20.1.0-b6-inteloneapi-2025.1.0_rhel-9-graniterapids-64` |
| georef | `rpn/libs/20260316-beta/georef_1.6.0-inteloneapi-2025.1.0_rhel-9-graniterapids-64` |

```bash
. r.load.dot rpn/libs/20260316-beta/vgrid_6.9.11.1-inteloneapi-2025.1.0_rhel-9-graniterapids-64
. r.load.dot rpn/libs/20260316-beta/rmn_20.1.0-b6-inteloneapi-2025.1.0_rhel-9-graniterapids-64
. r.load.dot rpn/libs/20260316-beta/georef_1.6.0-inteloneapi-2025.1.0_rhel-9-graniterapids-64
. r.load.dot "${PIXI_SSM:-}"
pixi run test-georef-vertical
```

### 4.4 ezinterpv note

SSM `ezinterpv_20.0.1.4` ships **static** `libezinterpv90.a` only — there is no
ctypes `N_Visint`. Visint end-to-end checks therefore assert against a
**composed** oracle (`Cvgd_levels_8` → FindPos → Interp1D → Extrap1D) that
implements the same call sequence Visint uses. Surface cases additionally
replay TestVI’s published `r_stateAnswer` / `r_derivAnswer` literals.

---

## 5. Coverage matrices

### 5.1 Interp1D × Extrap1D (V1 vs librmn 20.0.16)

| Interp ↓ \ Extrap → | clamped | lapserate | fixed | abort |
|---------------------|:-------:|:---------:|:-----:|:-----:|
| FindPos | exact indices (asc + desc) | — | — | — |
| nearestneighbour | V1 `1e-12` | V1 pipeline `1e-12` | V1 pipeline `1e-12` | V0 raises `ExtrapAbort` |
| linear | V1 `1e-12` | V1 pipeline `1e-12` | V1 pipeline `1e-12` | V0 raises |
| cubiclagrange | V1 `1e-12` | V1 pipeline `1e-12` | V1 pipeline `1e-12` | V0 raises |
| cubicwithderivs | V1 `1e-12` (state + deriv) | V1 pipeline | V1 pipeline | V0 raises |
| surface | — | — | — | see §5.3 |
| surfacewind | — | — | — | see §5.3 |

Orientations: every V1 Interp1D cell above is parametrized **ascending and
descending**. Destination levels include interior points and points past both
edges.

Harness: [`tests/vertical/test_vertical_parity.py`](../../tests/vertical/test_vertical_parity.py).

### 5.2 Visint-composed facade (V1)

| Case family | Interp | Extrap | Grid | Orient | Tol |
|-------------|--------|--------|------|--------|-----|
| Example.f90-shaped | linear | clamped | 5002 A/B | asc | `1e-12` |
| TestVI 2–6 shaped | cubicwithderivs / cubiclagrange / nearest / linear | clamped / lapserate | 5005 | asc + one desc | `1e-12` |
| TestVI 23–25 shaped | various | clamped | pressure / hybrid | — | `1e-12` |

Oracle: `rmn_pipeline_visint` = Cvgd cube (Pa, `in_log`) shifted to Visint
`ln(mb)` + Interp1D/Extrap1D. Facade cubes are cross-checked against the same
Cvgd shift before remapping.

Harness: [`tests/vertical/test_vertical_v1_visint.py`](../../tests/vertical/test_vertical_v1_visint.py).

### 5.3 Surface / surfacewind (V0-surface vs TestVI)

Grid fixture from [`inspiration/ezinterpv/test/toctoc_5005`](../../inspiration/ezinterpv/test/toctoc_5005)
(`pref = 100000` Pa; source VIPT indices 3/5/8/10; dest VIPM 2/6/7/9/13),
dumped with [`scripts/dump_toctoc_5005.py`](../../scripts/dump_toctoc_5005.py).

| TestVI case | Interp | Extrap | What is asserted | Result |
|-------------|--------|--------|------------------|--------|
| 7 | cubiclagrange | surface | state vs golden; deriv = 0 | pass @ `1.6e-5` / `2e-5` |
| 8 | cubicwithderivs | **clamped** | state + deriv (baseline for 9) | pass |
| 9 | cubicwithderivs | surface | state + deriv | pass |
| 10 | cubiclagrange | surface | state; deriv = 0 | pass |
| 11 | cubiclagrange | surface | same as 7 with reversed source order | pass |
| 12 | cubiclagrange | surfacewind | `MethodError` (missing Y) | pass — see caveat |
| 13 | cubicwithderivs | **clamped** | Y-component baseline | pass |
| 14 | cubicwithderivs | surfacewind | `MethodError` (missing Y) | pass — see caveat |
| 15 | cubiclagrange | surfacewind | `MethodError` (missing Y) | pass — see caveat |

**Caveat (surfacewind goldens):** TestVI cases 12/14/15 select `extraptype=surfacewind`
but the call site never passes `r_y_state*`. `N_Visint` returns
`MISSING_SURFACE_DATA` and leaves the pre-zeroed output alone — the published
all-zero answers are the **error path**, not a physics golden. Aether raises
`MethodError` instead. The wind Extrapolation body and wind SL stubs are
ported from `Extrap1D_SurfaceWind_Body.inc` / TestVI and are exercised by
construction; they are **not** yet checked against a non-trivial numerical
golden.

Precision note (from TestVI itself): surface stubs downcast to `real(4)`.
Aether evaluates `FH` / `PHIH` / wind stubs in float32 and keeps Visint
arithmetic (`ft`, `dtdz`, `dzdlnp`, cubic join) in float64 — matching the
`test48=8` build that ships the goldens.

Harness: [`tests/vertical/test_vertical_surface.py`](../../tests/vertical/test_vertical_surface.py).

### 5.4 vgrid cubes (V2)

| vcode | Kind | `in_log` | Horizontal shapes | Tol |
|-------|------|----------|-------------------|-----|
| 2001 | pressure | T/F | `(1,1)`, `(3,2)` | `1e-10` |
| 1001 | sigma | T/F | `(1,1)`, `(2,2)` | `1e-10` |
| 5005 | hybrid staggered | T/F | `(1,1)`, `(3,1)` | `1e-10` |
| 5100 | SLEVE 2-ref | T/F | 1-col | `1e-10` |
| 4001 | MAGL height | F only | 1-col | `1e-10` |
| 21001 | hybrid height | F only | 1-col | `1e-10` |
| 21002 | hybrid height + SLEVE | F only | 1-col | `1e-10` |

Vcodes **1002** / **5002** share the 1001 / 5005 formulas (same BODY) and are
covered through the Visint facade path.

Harness: [`tests/vertical/test_vertical_v2_cubes.py`](../../tests/vertical/test_vertical_v2_cubes.py).

### 5.5 Georef ZRefInterp (V3)

Analytic field on `LVL_PRES` (mb → `ln(p_mb)`):

\[
f(\ln p) = 1 + 2\ln p + 0.05(\ln p)^2
\]

| Interp | Extrap | Orient | `METHOD_TOL` (`max‖Δ‖`) |
|--------|--------|--------|-------------------------|
| NEAREST | CLAMPED, LAPSERATE | asc, desc | `1e-4` |
| LINEAR | CLAMPED, LAPSERATE | asc, desc | `1e-4` |
| CUBIC | CLAMPED, LAPSERATE | asc, desc | `5e-4` |
| CUBICWITHDERIVS | CLAMPED, LAPSERATE | asc, desc | `5e-4` |

Matrix size: 4 × 2 × 2 = **16** cells + smoke = **17** tests green (2026-08-05).

Georef options are process-global and sticky; each cell runs in a **forked
child** with Mojo forced off (`tests/support/parity_harness.py`).

Harness: [`tests/vertical/test_zref_parity.py`](../../tests/vertical/test_zref_parity.py).

---

## 6. Results summary (measured)

Validated dates: kernels **2026-08-04**; cubes / Visint / ZRef / surface
**2026-08-05**.

| Subsystem | Oracle binary | Strength | Tolerance | Status |
|-----------|---------------|----------|-----------|--------|
| FindPos | rmn 20.0.16 | Exact | indices equal | green |
| Interp1D × clamped | rmn 20.0.16 | Float64 ULP-class | `1e-12` | green |
| Interp1D × lapserate/fixed | rmn 20.0.16 | Float64 ULP-class | `1e-12` | green |
| Visint facade (composed) | Cvgd + rmn 20.0.16 | Float64 ULP-class | `1e-12` | green |
| Level cubes | vgrid 6.9.6.1 | Float64 tight | `1e-10` | green |
| Surface TQ (TestVI 7–11) | TestVI literals | TestVI acceptance | `1.6e-5` / `2e-5` | green |
| Surface baselines 8, 13 | TestVI literals | TestVI acceptance | same | green |
| Surfacewind error path (12/14/15) | TestVI call-site behaviour | API contract | `MethodError` | green |
| ZRefInterp `LVL_PRES` | georef 1.6.0 float32 | Float32 product | `1e-4`–`5e-4` | green |
| Mojo ↔ NumPy (kernels + cubes) | self | Float64 ULP-class | `1e-12` | green |

### Representative suite counts (2026-08-05)

| Command | Result |
|---------|--------|
| `pytest -m 'not site7 and not georef and not georef_vertical'` (default vertical + synthetic) | 186 passed, 30 skipped |
| `pixi run test-synthetic` (incl. surface) | 148 passed |
| `pixi run test-vertical` with both V1 + V2 SSM stacks | 18+ V1/V2 cells green when libs load; clean skip otherwise |
| `pixi run test-georef-vertical` | 17 passed |

The 30 default-suite skips are the optional Interp1D oracle cells that need the
nvhpc rmn 20.0.16 trampoline when that package is not loaded — not failures.

---

## 7. How the oracles are wired

```mermaid
sequenceDiagram
  participant T as pytest
  participant A as aether.vertical
  participant O as ctypes oracle
  participant L as SSM .so

  T->>A: remap / levels / visint
  T->>O: same inputs
  O->>L: Interp1D_*8_ / Cvgd_levels_8 / ZRefInterp
  L-->>O: reference array
  O-->>T: ref
  A-->>T: got
  T->>T: assert_allclose(got, ref, rtol=0, atol=…)
```

| Role | Path |
|------|------|
| Vertical API | [`src/aether/vertical/`](../../src/aether/vertical/) |
| Surface SL + Extrap1D | [`_surface_sl.py`](../../src/aether/vertical/_surface_sl.py), [`_surface_extrap.py`](../../src/aether/vertical/_surface_extrap.py) |
| V1 oracle | [`tests/support/vertical_oracle.py`](../../tests/support/vertical_oracle.py) |
| V2 oracle | [`tests/support/vgrid_oracle.py`](../../tests/support/vgrid_oracle.py) |
| V3 oracle | [`tests/support/zref_oracle.py`](../../tests/support/zref_oracle.py) |
| Fork / DiffReport | [`tests/support/parity_harness.py`](../../tests/support/parity_harness.py) |
| toctoc dump | [`scripts/dump_toctoc_5005.py`](../../scripts/dump_toctoc_5005.py) |

### Shared analytic column (V1 / V3)

For kernel and ZRef work we use a smooth quadratic in \(\ln p\) so that
linear/cubic methods have a known interior error structure and edge behaviour
is isolated to the extrap layer:

\[
f(\ln p) = a + b\ln p + c(\ln p)^2
\]

Source levels are tested ascending and descending; destination levels mix
interior points with points below the lowest and above the highest source
level.

---

## 8. Gaps and honest limitations

| Gap | Impact | Mitigation / status |
|-----|--------|---------------------|
| No ctypes `N_Visint` | Cannot call live ezinterpv binary | Composed Cvgd+Interp1D oracle + TestVI literals |
| Surfacewind physics has no non-trivial golden | Wind Extrapolation body unproven numerically | Port matches Body.inc; cases 12/14/15 assert error path only |
| V3 float32 tol ≫ ULP | Not bit-identical to georef | Same regime as horizontal georef parity; recorded `METHOD_TOL` |
| ZRef does not expose fixed/abort | Those modes untested through georef | Covered at Interp1D / Visint layer |
| Mojo off in V3 children | GPU/Mojo path not in ZRef parity | Mojo↔NumPy V0 still green for kernels/cubes |
| Mojo stencil buffer bug elsewhere | Unrelated to vertical float64 path | See [performance.md#mojo-numpy-buffer-bug](../performance.md#mojo-numpy-buffer-bug) |
| Abort vs librmn not ctypes-compared | Behaviour tested by exception type only | V0 asserts `ExtrapAbort` |

---

## 9. Reproduce checklist (for reviewers)

1. **Kernels only (V1):** load §4.1 → `pixi run test-vertical` → expect FindPos
   exact + Interp/Extrap `1e-12` cells green.
2. **Cubes (V2):** load §4.2 (Intel first) → same command → expect vcode cells
   green at `1e-10`.
3. **Surface (no SSM):** `pytest -q tests/vertical/test_vertical_surface.py` → 11 passed
   against hardcoded TestVI answers.
4. **ZRef (V3):** load §4.3 → `pixi run test-georef-vertical` → 17 passed.
5. On any failure, read the assertion’s `max|Δ|` / `DiffReport` line; compare to
   the tolerance table in §6 before concluding algorithmic drift.

---

## 10. Verdict for library maintainers

| Library | Functionality claimed | Evidence | Closeness |
|---------|----------------------|----------|-----------|
| **librmn** Interp1D / Extrap1D | FindPos + 4 interps × clamped/lapserate/fixed | ctypes vs 20.0.16 `*_X8` | **Bit-identical class** (`≤ 1e-12`, FindPos exact) |
| **libvgrid** | Primary + follow-on vcodes → P/Z/lnP cubes | ctypes vs 6.9.6.1 `Cvgd_levels*` | **Bit-identical class** (`≤ 1e-10`) |
| **ezinterpv** Visint (non-surface) | Videfset / Visetopt / Visint session | Composed oracle = Visint’s call sequence | **Bit-identical class** (`≤ 1e-12`) |
| **ezinterpv** surface | Cases 7–11 (+ clamped 8/13) | TestVI published answers | **Within TestVI’s own thresholds** |
| **ezinterpv** surfacewind | Error path 12/14/15; physics ported | Body.inc + MethodError | Physics golden **pending** live Y-array case |
| **georef** ZRefInterp | PRES × NEAREST/LINEAR/CUBIC* × CLAMPED/LAPSERATE | ctypes vs 1.6.0 float32 | **Product-close** (`1e-4`–`5e-4`), not ULP |

**Bottom line:** for the float64 mathematical core that librmn and vgrid own,
aether matches the pinned binaries tightly enough that residual differences are
indistinguishable from floating-point noise under absolute tolerances of
`1e-12` / `1e-10`. Surface TQ matches the ezinterpv TestVI acceptance band.
Georef ZRef agreement is the expected float32 product tolerance, consistent
with aether’s horizontal georef parity policy.

Milestone checklist: Highlights + Checklist above.
Hub: [validation.md](../validation.md).
Implementation diary: [DEV_LOG.md](../implementation/DEV_LOG.md). Scientific log:
[science-progress.md](../implementation/science-progress.md). Checkboxes:
[checklist.md](../implementation/checklist.md).
