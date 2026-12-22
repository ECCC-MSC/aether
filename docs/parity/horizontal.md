# Horizontal remapping — validation report

**Audience:** maintainers of librmn (ezscint `gdll` / `gdllsval`), georef
(`GeoRef.interp` / `IR_*`), and aether horizontal remapping.

**Claim:** aether’s float64 grid/weight math matches itself (Mojo↔NumPy) at
ULP-class tolerances; lon/lat meshes for L/A/G/N/Z(/U) agree with pinned
librmn `gdll` within float32 round-trip; remapped analytic fields agree with
georef float32 `IR_*` (and optionally ezscint `gdllsval`) within method-specific
product tolerances — **not** vertical-style `1e-12` field remaps against
float32 oracles.

**Status:** H0–H3 harness landed. Checkboxes:
[checklist.md](../implementation/checklist.md). Vertical: [vertical.md](vertical.md).
Hub: [validation.md](../validation.md). Asks: [open-questions.md](open-questions.md).
Incidents: [science-progress.md](../implementation/science-progress.md).

## Highlights

| Layer | Pass criterion | Command |
|-------|----------------|---------|
| **H0** | Identity, mass, Mojo COO `≤ 1e-12` | `pixi run test` / `aether-test h0` |
| **H1** | lon/lat `atol ≤ 1e-4` (wrap-aware) | `aether-test h1` / `test-h` (`-m rmn_grid`) |
| **H2** | `METHOD_TOL` on finite ∩ vs georef | `aether-test h2` / `test-georef` |
| **H3** | nearest/linear vs `gdllsval` | `aether-test h3` / `test-ezscint` |

Default H2 `METHOD_TOL`: nearest `1e-3`, linear `5e-3`, cubic `1e-1`,
conservative `1e-2` (overrides in `tests/horizontal/test_georef_parity.py`).

```bash
. r.load.dot rpn/libs/20260316-beta/vgrid_6.9.11.1-inteloneapi-2025.1.0_rhel-9-amd64-64
. r.load.dot rpn/libs/20260316-beta/rmn_20.1.0-b6-inteloneapi-2025.1.0_rhel-9-amd64-64
. r.load.dot rpn/libs/20260316-beta/georef_1.6.0-inteloneapi-2025.1.0_rhel-9-amd64-64
. r.load.dot "${PIXI_SSM:-}"
pixi run test-horizontal
```

## Layer status (H0–H3)

Progress checkboxes live only in [checklist.md](../implementation/checklist.md)#done.

| Layer | Status | Key evidence |
|-------|--------|--------------|
| **H0** | Met | methods / conservative / Mojo COO+CSR / cross-grid / O·UV·MaskYY·N/S |
| **H1** | Met | `rmn_grid_oracle` + synth L/A/G/B + CI HRDPS/PSN/U |
| **H2** | Met | HRDPS/PSN/O/U/B→L + synth L/A; UV analytic wind; spawn children; NumPy build baseline |
| **H3** | Met | `ezscint_oracle` nearest/linear on synth L; categorical nearest on WMS-style dest |

### Standing exclusions

- Bitwise float64 COO dump vs georef (no portable weight stream).
- AGG proxies (`average`, …) until real builders replace `approx`.
- Conservative on U/Y; georef 1.6.0 src≠dst L AGG reject.
- **H2 curvilinear conservative:** georef 1.6.0 probe on CI `HRDPS.fstd`→`L.fstd` with `IR_CONSERVATIVE` / `IR_NORMALIZED_CONSERVATIVE` fails (`GeoRefError: Failed to interpolate` / “Invalid interpolation method”). Keep `hrdps_to_l` (and `synth_l_coarsen`) in the conservative skip set until upstream accepts Z/curvilinear AGG. Aether polygon path remains H0-covered.
- Length/point `IV_*` (M10); weightindex UV H2 vs georef `IR_WEIGHTINDEX` deferred — [checklist Todo](../implementation/checklist.md#todo).
- Land / `GeoRef_InterpMask` on U (upstream rejects); MaskYY panel ownership is implemented.
- Gallery remains visual smoke only (`pixi run gallery-conservative` → `conservative_z_to_l_mass`).

---

## Details

## 1. Scope of the claim

| In scope | Out of scope |
|----------|--------------|
| H0 property + Mojo↔NumPy COO | Bitwise float64 COO vs georef |
| H1 `gdll` geometry: L, A, B, G, N, Z, U | — |
| H2 georef field: nearest / linear / cubic / conservative† | AGG proxies until real builders |
| H3 ezscint `gdllsval` nearest / linear on L | Cubic/conservative via ezscint (different API) |
| Real CI FST geometry + analytic \(f=\cos\phi\sin\lambda\) | Ops TT as ground truth; gallery as oracle |
| **O** construct + Mojo↔NumPy `ll_to_xy` + H2 `o_to_l` | QTree C port; L→O / O→U not in matrix |
| **U** `from_yin_yang` panel path + H2 `u_to_l` | L→U not in matrix; flat getll→Y rejected |

† Conservative: aether L/A/B axes + curvilinear polygon (Mojo twin @ `n_dst≥50k`);
georef 1.6.0 identity L↔L only in H2 (HRDPS Z→L / src≠dst L AGG rejected — see Standing exclusions).

### What “hard” means here

| Strength | Definition | Where claimed |
|----------|------------|---------------|
| **Float64 COO self** | Exact `(row,col)` keys; `max‖Δw‖ ≤ 1e-12` | H0 Mojo↔NumPy |
| **Float32 geometry** | `max‖Δlon‖, max‖Δlat‖ ≤ 1e-4` after wrap (tighter on A/G) | H1 vs `gdll` |
| **Float32 product** | Method-dependent `METHOD_TOL` on finite ∩ | H2 georef / H3 ezscint |

We do **not** claim IEEE bit-pattern identity of remapped fields against georef
or ezscint. Those paths are float32-native.

---

## 2. Architecture under test

```mermaid
flowchart TB
  subgraph oracles ["Pinned oracles SSM"]
    RMN["librmn 20.1.0-b6<br/>c_ezgdef_fmem / c_gdll / c_gdllsval"]
    GEO["libgeoref 1.6.0<br/>GeoRef.interp float32"]
  end

  subgraph aether ["aether horizontal"]
    GR["Grid / rpn_grids"]
    W["build_weights COO float64"]
    R["Regridder apply"]
  end

  GR --> RMN
  W --> GEO
  R --> GEO
  R --> RMN
```

---

## 3. Validation layers

```mermaid
flowchart TB
  H0["H0 — always on<br/>property + Mojo COO"]
  H1["H1 — ctypes librmn gdll"]
  H2["H2 — georef IR_* field"]
  H3["H3 — ezscint gdllsval"]
  H0 --> H1
  H1 --> H2
  H2 --> H3
```

| Layer | Marker / command | Oracle | Pass criterion |
|-------|------------------|--------|----------------|
| **H0** | always-on / `test-synthetic` | self | Identity, mass, Mojo COO `≤ 1e-12` |
| **H1** | `-m rmn_grid` / `test-horizontal` | `c_gdll` | lon/lat `atol ≤ 1e-4` (wrap-aware) |
| **H2** | `-m georef` / `test-georef` | `GeoRef.interp` | `METHOD_TOL` on finite ∩ |
| **H3** | `-m ezscint` / `test-ezscint` | `c_gdllsval` | nearest/linear product tols |

---

## 4. Pinned SSM stack

| Component | Package |
|-----------|---------|
| vgrid | `rpn/libs/20260316-beta/vgrid_6.9.11.1-inteloneapi-2025.1.0_rhel-9-amd64-64` |
| rmn | `rpn/libs/20260316-beta/rmn_20.1.0-b6-inteloneapi-2025.1.0_rhel-9-amd64-64` |
| georef | `rpn/libs/20260316-beta/georef_1.6.0-inteloneapi-2025.1.0_rhel-9-amd64-64` |
| pixi | ``pixi_ssm` in site.local.yaml` |
| CI grids | ``georef_ci_grids` in site.local.yaml` |

```bash
. r.load.dot rpn/libs/20260316-beta/vgrid_6.9.11.1-inteloneapi-2025.1.0_rhel-9-amd64-64
. r.load.dot rpn/libs/20260316-beta/rmn_20.1.0-b6-inteloneapi-2025.1.0_rhel-9-amd64-64
. r.load.dot rpn/libs/20260316-beta/georef_1.6.0-inteloneapi-2025.1.0_rhel-9-amd64-64
. r.load.dot "${PIXI_SSM:-}"
pixi run test-horizontal
```

Graniterapids variants of the same packages are also accepted when present on
`LD_LIBRARY_PATH` (see `tests/support/georef_oracle.py` / `rmn_grid_oracle.py`).

---

## 5. Coverage matrices

### 5.1 H1 geometry (`tests/horizontal/test_grid_parity.py`)

| Grid | Source | Pass |
|------|--------|------|
| L | synth `cxgaig` + `ezgdef_fmem` | float32-class |
| A | synth `ezgdef_fmem` | exact / machine |
| G | synth `ezgdef_fmem` | `~1e-5` lat |
| N | CI `PSN.fstd` | float32-class (cigaxg/`llfxy` port) |
| Z | CI `HRDPS.fstd` | float32-class |
| U | CI `U.fstd` | getll footprint smoke |
| B | synth | float32-class (pole-inclusive; ≡ georef getll) |

### 5.2 H2 georef field (`tests/horizontal/test_georef_parity.py`)

| Scenario | Methods | Notes |
|----------|---------|-------|
| `hrdps_to_l` | nearest / linear / cubic | CI Z→L; conservative skip |
| `synth_l_identity` | + conservative / normalized | L↔L |
| `synth_l_coarsen` | stencil | conservative skip (georef 1.6.0) |
| `psn_to_l` | nearest / linear / cubic | CI `PSN.fstd` → `L.fstd` |
| `synth_a_to_l` | nearest / linear / cubic | temp A GRID → L |
| `synth_b_to_l` | nearest / linear / cubic | temp B GRID → L; nearest tol `1e-1` |
| `o_to_l` | nearest / linear / cubic | CI `O.fstd` → `L.fstd`; psn-class tols |
| `u_to_l` | nearest / linear / cubic | CI `U.fstd` → `L.fstd`; `from_yin_yang` panels |

**Not in H2 matrix (documented gaps):** synth G GRID `getll` is NaN in georef
1.6.0 — G geometry is covered in H1 via `c_gdll`. Do not use flat getll→Y for U
(empty footprint); use `Regridder.from_yin_yang` / panel path.

Default `METHOD_TOL`: nearest `1e-3`, linear `5e-3`, cubic `1e-1`,
conservative `1e-2`. Per-scenario overrides in the test module.

### 5.3 H3 ezscint (`tests/horizontal/test_ezscint_parity.py`)

| Case | Interp | Tol |
|------|--------|-----|
| synth L→L points | nearest | `1e-3` |
| synth L→L points | linear | `5e-3` |
| WMS dest (linspace endpoints, categorical) | nearest | ≤0.5% class disagree |

---

## 6. Data policy

- Prefer **real FST geometry** (CI libgeoref grids; site7 type reps for gallery).
- Remap **analytic** \(f=\cos\phi\sin\lambda\) — never treat ops `TT` as oracle truth.
- Synthetic FSTs via `cxgaig_` / `fst24` for controlled L/A/G identity cases.

---

## 7. Gaps / known issues

**Oracle policy:** georef is primary. Where georef and librmn/ezscint disagree,
match georef. Use librmn/ezscint only when georef has no comparable path (e.g.
H1 `gdll` geometry, H3 `gdllsval`).

### Priority (next work)

Open product items: [checklist.md Todo](../implementation/checklist.md#todo). Horizontal P0–P4
eng track is closed (see checklist Done — O/U/B, `test-horizontal` order, H2
spawn / NumPy baseline).

### Parked / not aether blockers

| Gap | Notes |
|-----|-------|
| **G via georef FST** | Synth G GRID → `getll` NaN in georef 1.6.0 — upstream; H1 `gdll` covers geometry. |
| Georef COO dump | Not exposed portably — cannot claim bitwise weights vs georef. |
| AGG / `IV_*` | Proxies only — feature work, not H2 for real `IR_*` (M10 blocked). |
| Gallery | Visual / ops smoke by design. |
---

## 8. Code entry points

| Piece | Path |
|-------|------|
| H0 conservative / stencil | `tests/horizontal/test_conservative.py`, `tests/horizontal/test_methods.py`, `tests/horizontal/test_mojo_parity.py` |
| H1 oracle / tests | `tests/support/rmn_grid_oracle.py`, `tests/horizontal/test_grid_parity.py` |
| H2 harness | `tests/support/georef_oracle.py`, `tests/support/parity_harness.py`, `tests/horizontal/test_georef_parity.py` |
| H3 oracle / tests | `tests/support/ezscint_oracle.py`, `tests/horizontal/test_ezscint_parity.py` |

**Bottom line:** horizontal “hard” validation is layered — float64 self-parity and
geometry vs librmn where comparable, float32 product parity vs georef/ezscint
on real grids — without pretending remaps are ULP-identical to float32 libraries.
