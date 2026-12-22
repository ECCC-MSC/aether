# Checklist: GESPS `interp_forcings` interpolation (7 types)

**Scope:** spatial / vertical **interpolation** only — what aether must provide to
replace `d.cstintrp` / legacy `cstintrp` / `d.cstvintrp` inside the Maestro
`interp_forcings` job. Out of scope here: unit convert (`fstop`), IAU time blend,
`editfst` packaging, `csttrsmax` / `cststampoce`, `avg_neighbours`.

**Ops sources**

| Item | Path |
|------|------|
| Suite | `gesps_20260317/forecast` |
| Task | `…/loop_hours/forcings/interp_forcings` |
| Module | `components/forecast/surge_prog/modules/forcings/interp_forcings.tsk` |
| Config | `…/config/…/loop_hours/forcings.cfg` |
| Wind recipe | [gesps-wind-interp.md](gesps-wind-interp.md) |
| Vertical oracle | [`inspiration/d.cstintrp/src/cstintrp/cstvintrp.F90`](../../inspiration/d.cstintrp/src/cstintrp/cstvintrp.F90) |

Flip a box only when a harness / site test proves the claim against ops gold
(or an agreed synthetic oracle). Living project list:
[checklist.md](../implementation/checklist.md) (Ocean / `d.cstintrp`).

## Listing-faithful prog bench (aether vs ops WallTime)

Ops jobs run **2** horizontal `d.cstintrp` calls (IAU + prog); fixtures and this
bench cover the **prog** stream only (same multi-hour FST hour counts). Ops
Maestro `WallTime` is the **full job** (IAU + prog + blend + I/O, 1 CPU) — do
not treat it as apply-only.

```bash
pixi run -e dev python scripts/bench_gesps_listing.py
# optional: --listings-dir PATH --suite-date 20260812000000 --types wind,pressure
```

| Type | Prog hours (fixtures) | Ops listing WallTime (20260812, full job) |
|------|----------------------|---------------------------------------------|
| wind / pressure | 46 | 236 s / 143 s |
| ice / current / i_vel | 16 (3-hourly) | 92 / 108 / 106 s |
| w_temp / salinity | 2 (horiz vs `before_vert`) | 166 / 164 s |

Helper: [`tests/support/gesps_listing_bench.py`](../../tests/support/gesps_listing_bench.py)
(scrapes listings when present; else reference table). Quick smoke:
`scripts/bench_gesps_interp_all.py --limit 1`.

### Sample runs (site8, `uwgdir` defaults)

`apply` / `warmμ` are **remap-only** (no FST load/compare). UV after footprint
uwgdir SpMV, row-parallel 2-RHS Mojo CSR, yin‖yang SpMV, Mojo compact rotate
(`bench_gesps_listing.py` full horizon, ~2026-08-13):

| type | n | warmμ apply (s) | ops WallTime (s) | max\|Δ\| | status |
|------|---|-----------------|------------------|---------|--------|
| wind | 46 | **2.32** | 236 (~5.1 s/h) | 3.55 | PASS (under ops hour-norm; was ~5.6) |
| current | 16 | **2.89** | 108 (~6.8 s/h) | 1.54 | PASS |
| i_vel | 16 | **2.90** | 106 (~6.6 s/h) | 0.93 | PASS |
| pressure | 46 | 0.46 | 143 | 61.5 | **PASS on RMSE≤1** (abs notches noted; tol 46 kept) — [pressure notes](gesps-pressure-interp.md) |
| ice | 16 | 0.49 | 92 | 0.74 | PASS |
| w_temp | 2 | 0.40 | 166 | 0.11 | PASS (P@/@@∩BTMY) |
| salinity | 2 | 0.40 | 164 | 0.03 | PASS (P@/@@∩BTMY) |

Ops times are full-job; aether is prog-apply+compare only. T/S listing mode uses
**one level per prog cube** (n=2); ops horiz remaps all levels in one call.

---

## Type matrix (ops → aether)

| Type | Nomvars | Source → dest | Ops tool(s) | Weights | Interp needs |
|------|---------|---------------|-------------|---------|--------------|
| **wind** | UU/VV | U YY → O eORCA12 | `d.cstintrp` | `weights_yy25_eorca12` | UV mixt, `nsprd 4`, `dnbdy/debdy` |
| **pressure** | PN | U YY → O | `d.cstintrp` | same YY | **scalar** U→O mixt (same grids/opts) |
| **current** | UUW/VVW | O025 → O12 | `d.cstintrp` | `weights_orca025_eorca12` | UV mixt, `nsprd 4`, `dnbdy/debdy` **+ `snbdy/sebdy`** |
| **i_vel** | UUI/VVI | O025 → O12 | `d.cstintrp` | same ORCA | same as current (UV) |
| **ice** | GL | O025 → O12 | `d.cstintrp` | same ORCA | scalar O→O mixt (+ ops `threshold_min=0` post-step) |
| **w_temp** | TM (+ levels) | O025 → O12 then depth | **legacy `cstintrp`** → **`d.cstvintrp`** | ORCA horiz; `tmask_eORCA12.fst` / `_TMA` vert | scalar O→O + **ocean vertical** |
| **salinity** | SALW (+ levels) | O025 → O12 then depth | legacy `cstintrp` → `d.cstvintrp` | same as w_temp | same as w_temp |

Typical ops flags (from listings / `forcings.cfg`):

```text
# index[0] GEPS YY (wind, pressure)
d.cstintrp … -nr BTMY -glbsrc F -nsprd 4 -mtrsh 0.5 \
  -niter_max_weight_solver 10 -dnbdy T -debdy T -uwgdir weights_yy25_eorca12
  # intyp=mixt (default / weight metadata)

# index[2] ORCA025 2-D (current, ice, i_vel)
d.cstintrp … -glbsrc T -nsprd 4 -mtrsh 0.5 \
  -niter_max_weight_solver 8 -dnbdy T -debdy T -snbdy T -sebdy T \
  -uwgdir weights_orca025_eorca12

# index[1] ORCA025 3-D (w_temp, salinity) — horizontal then vertical
cstintrp … -uwgdir weights_orca025_eorca12   # empty FORCINGS_cstint_opt in cfg
d.cstvintrp -fs <horiz_out> -fr tmask_eORCA12.fst -nr _TMA -fd <vert_out>
```

---

## A. Shared horizontal (`d.cstintrp` / `cstintrp`)

Capabilities all seven types rely on (directly or via shared remappers).

### Done (library)

- [x] Grids **U** (Yin–Yang panels) and **O** (ORCA / eORCA)
- [x] Method **`mixt`** (aggregation + bilinear blend) + Mojo aggregation path
- [x] Dest wet mask via **BTMY** / `dst_mask` + `mtrsh`
- [x] Ocean dest folds / E–W: **`dnbdy` / `debdy`** (+ repeats) via `ocean_bdy`
- [x] Source-side **`snbdy` / `sebdy`** kwargs on `Regridder` (needed for ORCA025)
- [x] Land helpers: `zland` / `landval` / **`nsprd`** on non-U sources
- [x] **U-source `nsprd`** — per Yin/Yang panel (`spread_stacked_u`) before SpMV /
      scalar apply; if no mask, finite samples are wet (no-op when all wet)
- [x] **`apply_uv`** on U panels (MaskYY) and on O (mesh-local `di3d`/`dj3d`);
      O UV also spreads with `nsprd` before rotate
- [x] Scalar `Regridder.apply` for O→O / structured paths
- [x] Optional load of cstintrp **`-uwgdir`** Fortran sequential-unformatted
      weights (`aether.cstintrp_weights` → COO `Weights`; YY panels or O→O)

### Gaps (product / parity)

- [ ] **`niter_max_weight_solver` / `sdfrm`** — deferred until weight-solver
      semantics matter (ops sets solver iters; `sdfrm=T` in listings). Not blocking
      if mixt + precomputed-uwgdir parity is enough.


---

## B. Per-type interpolation checklist

### 1. wind (U → O, UV) — 

- [x] Panel U→O mixt remappers + MaskYY ownership
- [x] UV frame: panel `uv2wd` → merge → dest `wd2uv` (`apply_uv_interpuv_yy`)
- [x] Dest O + BTMY + `dnbdy`/`debdy` attrs
- [x] Site fixtures + compare vs `d.cstintrp` gold (`--tol 20`, ocean + halo)
- [x] U `nsprd` per panel (no-op on all-wet wind sources; see A)
- [x] Optional `uwgdir` load (`--uwgdir`; default remains in-process mixt)
- [x] UV speed: footprint-restrict uwgdir SpMV; Mojo 2-RHS row-parallel CSR;
      yin‖yang parallel SpMV; Mojo compact E/O rotate (`AETHER_UV_PROFILE=1`)

### 2. pressure (U → O, scalar)

- [x] Building blocks: U panels, mixt, MaskYY merge (scalar path)
- [x] **Scalar** U→O mixt apply (not `apply_uv`) with same dest/bdy as wind
- [x] Fixtures + compare vs ops `d.cstintrp` gold (`PN`, `weights_yy25_eorca12`)
- [x] U `nsprd` on scalar YY (same as wind; no-op on all-wet PN)
- [x] Validity: RMSE audit (mixt≡uwgdir, nsprd no-op; coastal/deep); gate
      listing/compare on **RMSE≤1 Pa**; abs tol **46** unchanged for notches —
      [gesps-pressure-interp.md](gesps-pressure-interp.md)

### 3. current (O → O, UV)

- [x] O→O mixt + dest/src ocean bdy kwargs
- [x] O mesh UV bases / `apply_uv`
- [x] End-to-end O025→eORCA12 UV harness vs ops gold (`UUW`/`VVW`,
      `weights_orca025_eorca12`, `snbdy/sebdy`)
- [x] `nsprd` on O UV (spread then `apply_uv`)
- [x] Mojo compact O UV rotate + stacked 2-RHS SpMV (warmμ ~3.6 s/h smoke)

### 4. i_vel (O → O, UV)

- [x] Same as **current** with nomvars `UUI`/`VVI` (reuse remapper; new gold)

### 5. ice (O → O, scalar)

- [x] Scalar O→O mixt + `nsprd` (non-U)
- [x] Fixtures + compare vs ops gold (`GL`)
- [x] Note: ops `threshold_min=0` is **not** interp — leave to job layer

### 6. w_temp (O → O scalar + ocean vertical)

Horizontal:

- [x] O025→eORCA12 scalar mixt parity (ops uses **legacy `cstintrp`** + `uwgdir`;
      aether `mixt` / optional `uwgdir` load is the counterpart)
- [x] Multi-level cube apply (many `ip1` / depth levels per time)

Vertical (`d.cstvintrp` / [`cstvintrp.F90`](../../inspiration/d.cstintrp/src/cstintrp/cstvintrp.F90)):

- [x] Companion API **separate from** atmospheric `VerticalRemapper` /
      `to_pressure` (depth cells, not hybrid/pressure) — `aether.ocean_vinterp`
- [x] `ip1` → depth (`rpndepth2cdf`-equivalent) for src and ref
- [x] Cell-edge reconstruction from centered depths (`upbns0` / `upbnr0`,
      default upper bound at 0)
- [x] Depth **overlap weights** `wwgt(ks,kd)` (conservative cell–cell overlap
      as in `cstvintrp.F90` ~L514–535)
- [x] 3-D land-sea masks from src + ref (`_TMA` / `tmask_eORCA12.fst`)
- [x] Horizontal mask spread `nsprdh` (`near_coast_spread` per level)
- [x] Vertical mask spread `nsprdv` (fill from kup/kdn)
- [x] Column apply: \(\sum_k w_{k\to d}\,f_k\) with dest mask / `ignmrf`
- [x] Optional `corrbt` (column integral correction) if product needs it —
      GESPS call today is bare `-fs/-fd/-fr/-nr` only (not implemented; not required)
- [x] Fixtures: post-horiz + post-vert gold vs ops `w_temp` job

### 7. salinity (O → O scalar + ocean vertical)

- [x] Same horizontal + vertical checklist as **w_temp** (`SALW` gold)

---

## C. Ocean vertical companion (`cstvintrp`) — capability breakdown

Inspiration program assumptions (header of `cstvintrp.F90`):

- Horizontal grids **already match** (vertical-only stage after horiz remap)
- Depths from `ip1` are **cell centers**
- Interpolate **or** spread through land-sea masks

| Capability | Ops symbol | aether today | Need |
|------------|------------|--------------|------|
| Depth from RPN `ip1` | `rpndepth2cdf` | `ocean_vinterp.ip1_to_depth` | done |
| Edge depths from centers | `upbns0`/`upbnr0` | `cell_edges_from_centers` | done |
| Overlap remapping | `wwgt` | `depth_overlap_weights` | done |
| 3-D wet masks | `@@` / `_TMA` | per-level `src_wet` / `dst_wet` | done |
| Horiz spread on masked | `-nsprdh` | `near_coast_spread` per level | done |
| Vert spread on masked | `-nsprdv` | `spread_vertical` | done |
| Ignore ref mask | `-ignmrf` | `ignmrf=` on apply | done |
| Bottom correction | `-corrbt` | — | optional; not in GESPS bare call |
| Same-grid assert | `nochkg` | — | optional |

GESPS invocation (no optional flags):

```text
d.cstvintrp -fs <after_horiz> -fd <after_vert> \
  -fr …/tmask_eORCA12.fst -nr _TMA
```

---

## D. Suggested delivery order

1. **Close wind gaps** that hurt all YY types: U `nsprd`; optional `uwgdir`.
2. **pressure** scalar U→O harness (cheap reuse of wind geometry).
3. **ice** then **current** / **i_vel** O025→O12 (scalar then UV; prove
   `snbdy`/`sebdy` + `nsprd` on O).
4. **Ocean vertical companion** (depth edges + `wwgt` + mask spreads) with
   synthetic + `tmask` gold.
5. **w_temp** / **salinity** full horiz→vert chain vs ops listings.

---

## E. Explicitly not required for “interp only”

- `fstop.py` unit conversion (knots→m/s, mb→Pa, K→C)
- IAU + `fst_time_blend.py`
- `CSTSTAMPOCE` / `CSTTRSMAX` / `avg_neighbours.py`
- Writing final `…_eorca12_H###` via `editfst`
- Replacing Maestro task wiring

Those stay in the suite unless product asks for a full job substitute.

---

## Related

- [gesps-wind-interp.md](gesps-wind-interp.md) — wind U→O mixt results
- [gesps-pressure-interp.md](gesps-pressure-interp.md) — PN U→O scalar
- [gesps-o025-interp.md](gesps-o025-interp.md) — ice / current / i_vel
- [gesps-ocean-vinterp.md](gesps-ocean-vinterp.md) — `cstvintrp` companion + T/S
- [checklist.md](../implementation/checklist.md) — Ocean / `d.cstintrp` companions
- [parity/feature-matrix.md](../parity/feature-matrix.md) — mixt / UV / O claims
- [guide/horizontal.md](../guide/horizontal.md) — mixt, masks, ocean bdy
- [guide/vertical.md](../guide/vertical.md) — atmospheric vertical (not ocean depth)
