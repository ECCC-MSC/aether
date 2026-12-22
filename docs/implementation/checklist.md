# Aether checklist

**Single living checkbox list.** Flip a box only when tests or a demo prove the
feature. Evidence and tolerances: [validation.md](validation.md),
[parity/horizontal.md](parity/horizontal.md), [parity/vertical.md](parity/vertical.md).
Scientific incidents: [science-progress.md](science-progress.md). Colleague
asks: [parity/open-questions.md](parity/open-questions.md).

**Legend:** `H0`–`H3` horizontal validation layers · `V0`–`V3` / `M0`–`M6`
vertical · `P*` engineering tracks · DX / GPU / ops.

---

## Todo

### Blocked / needs input

- [ ] **M10** Remaining `IV_*` geometry family (length / point / within /
  intersect / …) — **blocked**; see
  [open-questions](parity/open-questions.md#m10--deferred-iv_-geometry-family)

### Next engineering

- [ ] Full TileTensor scatter-add GPU kernel (+ optional build-weights GPU)

### boreal-postproc Grid APIs (issues #23–27, #31–33)

Consumer: boreal-postproc Spooki plugins. Index-space crop/mosaic is **not** a remap.

- [x] **#23** `cut` / `Grid.cut` — inclusive 0-based window; rewrite `ni/nj/ig*` / axes
- [x] **#24** `merge_grids` — adjacent same-projection tiles → one rectangle
- [x] **#25** `Grid.spacing` — neighbour dx/dy metres (centered/forward/backward)
- [x] **#26** Dataset UU/VV via `apply_uv` + `extrap="nearest"`
- [x] **#27** `VerticalRemapper` height ASL/AGL + FIXED/ABORT on Tier 1
- [x] **#31** `stenfilt` — Spooki FilterDigital separable digital filter (Mojo)
- [x] **#32** `spatial_weighted_average` — Spooki SpatialWeightedAveraging (Mojo)
- [x] **#33** `spatial_weighted_average` — Spooki golden parity (exclude_edges KM, TYPE_X POINTS, global wrap)

### GenPhysX Grid APIs (issues #5–14)

Consumer: GenPhysX M1–M2. Recipe: [use-cases/genphysx.md](use-cases/genphysx.md).
SPI/georef inspiration under `inspiration/` (0-based aether indices vs 1-based
librmn `gdllfxy`).

- [x] **#6** `Grid.xy_to_ll` (fractional + half-index; L/Z/E/N/S/T/O/X)
- [x] **#9** `Grid.grd_typ_s()` → `GU`/`LU` from `lon_periodic()`
- [x] **#10** `method_for_celldim` (`1`→nearest, `2`→conservative; dest M/U/Y error)
- [x] **#8** `grids_from_fst` (unique `>>`/`^^` pairs; first data-record fallback)
- [x] **#14** `Grid.fst_descriptors()` (`ax`/`ay` + ig*; no FST writer)
- [x] **#7** `Grid.bounds` / `footprint_polygon` (edge ring, wrap → globe)
- [x] **#11** `cell_edges_1d` / `cell_corners` (SPI `i±0.5`)
- [x] **#12** Raster/GeoTIFF source — **wontfix** (GenPhysX mosaics GDAL → Dataset)
- [x] **#13** Conservative dest U/Y/M — **deferred** (`MethodError`; use #16 Accum for AVERAGE mosaics)
- [x] **#5** Umbrella: children implemented or closed; skill mentions GenPhysX helpers
- [x] **#16** SPI GeoScan AVERAGE + NOP — `spi_average` / `SpiAverageAccumulator` (scalar; not `method_for_celldim`)

### Ocean / `d.cstintrp` parity

Gaps vs inspiration `d.cstintrp` after O / X / UV / M H0+ / curvilinear
conservative / real `average` / `mixt`/`mixtbc` / UV on O·X·M landed.
Polygon/TIN conservative covers the mass-remap path for most cases.

GESPS `interp_forcings` (7 types, interp-only): see
[use-cases/gesps-interp-forcings-checklist.md](use-cases/gesps-interp-forcings-checklist.md).

- [x] Companion: ocean vertical (`cstvintrp`-like depth remap + mask spread;
  separate from atmospheric `VerticalRemapper`) — `aether.ocean_vinterp`;
  GESPS **w_temp** / **salinity** harness
- [x] U-source `nsprd` (ops `-nsprd 4` on YY wind/pressure; per-panel)
- [x] Optional load of cstintrp `-uwgdir` for bit-level / skip cold mixt
- [x] Site harnesses: pressure (U scalar); ice / current / i_vel (O025→O12)
- [ ] Companion: grid-angle / tidal UV (`cstharotate`-like LAAN + amp/phase)

**Deferred (product gate):** SCRIP `scrip0` / `scrip1` — implement only if
polygon/TIN cons proven insufficient (dest M, `scrip1` order-1, general
mesh beyond M→struct, ocean SCRIP halo collapse, or client-required
`scrip*` API). Prefer `Method.CONSERVATIVE` until then.

**Deferred (product gate):** `sdfrm` — implement only once cstintrp
weight-solver / local-deformation behavior is clear (and a client needs
T/F parity). Z/`#` grids already remap without an `sdfrm` flag.

**Deferred (product ask):** grid types `Q` / `W` / `R` — see
[open-questions G8](parity/open-questions.md#g8--grid-types-q-w-r).

**Deferred (perf):** Mojo KD / ball-tree — not hot after analytic Y + MaskYY
+ footprint-first U panels (SciPy `cKDTree` + `AETHER_KD_WORKERS` enough).

---

## Done (implementation order)

Chronological from git / delivery order. Newest work at the **bottom** of each
block.

### Foundation / DX

- [x] Pixi + hatch scaffold; `pixi run test`
- [x] Mojo↔Python extension importable (`aether_kernels`)
- [x] README + LGPL-3.0-or-later; georef BSD as algorithmic inspiration
- [x] Typed exception hierarchy
- [x] Viz CLI / coastline+mesh (`aether.viz`, `aether-maps`)
- [x] Regrid HTML gallery (`aether-gallery`; resume-safe)
- [x] Weight Parquet round-trip / reuse
- [x] GDPS g1 → global L integration (`-m site7`)
- [x] Unique-grid coverage matrix (`aether-coverage`)
- [x] Type-matrix gallery + coverage markdown
- [x] OSS publish recipe (wheel/conda, no CMC C libs) — [packaging.md](packaging.md)
- [x] Easy plugin registry (`aether.registry`)

### Horizontal methods and grids

- [x] nearest, linear, cubic (`IR_*`)
- [x] extrap: undef, value, abort; combine: replace / min / max / sum / average
- [x] AGG proxies: maximum, minimum, sum, variance, square, counts,
  vector_average (average is real aggregation — see below);
  accum/buffer/nop reject (multi-pass via `combine_fields`)
- [x] subnearest, sublinear; weightindex apply
- [x] `L` lat-lon (0–360 vs −180–180); `A`/`B` global; `G` Gaussian
- [x] `E` rotated; `Z`/`#` deformed; `N`/`S` polar stereo; `T` oblique stereo;
  Lambert `!` (explicit params + igaxg95 gribtable); `Y` irregular
- [x] Cross-grid synthetic E/Z/U↔L
- [x] Rectilinear conservative L/A/B (georef `w=A_ov/A_src`)
- [x] H0 Mojo↔NumPy stencil COO `≤ 1e-12`; Mojo build enabled (`n_dst ≥ 65_536`)
- [x] H1 geometry vs librmn `gdll` (`-m rmn_grid`)
- [x] H2 georef field parity (`-m georef`; HRDPS/PSN/synth L/A…)
- [x] H3 ezscint `gdllsval` nearest/linear
- [x] `test-horizontal` = three processes (georef → rmn_grid → ezscint)
- [x] Compute-node `pixi run test-parity` (phased SSM H0–H3 + V1–V3)

### Apply / Mojo performance

- [x] Vectorized SciPy CSR apply (GDPS wall)
- [x] Mojo numpy buffer fix (`from_numpy_array` spans) — see science-progress
- [x] Apply A2/A3: layout reshape + cached touched mask
- [x] Apply A4/A7: float32 + chunked multi-RHS
- [x] Apply A8: Dataset multi-var workers
- [x] Apply A10: Mojo CSR SpMV default (`AETHER_APPLY_BACKEND=mojo`)
- [x] Mojo CSR ↔ SciPy parity + live GEPS ens.pres (`-m site7`)
- [x] U-panel footprint / analytic Y / gallery spawn + `AETHER_KD_WORKERS`
- [x] Perf scoreboard DB (`docs/perf/`; job-aware `cpu_count`)
- [x] **P2.2** Mojo hot `rpn_grids`: rotated E geo↔egrid, `ps_ll_to_xy`,
  `t_ll_to_xy`, Lambert ll↔xy_m; try/NumPy fallback; H0
  `test_rpn_grids_mojo_parity`; bench `bench_rpn_grids_mojo.py` (~26–41×
  kernels, ~2× E→L build — [performance.md](performance.md))

### Vertical (M0–M6 / V0–V3)

- [x] **M0** FindPos + linear + clamped (V0 + V1 Interp1D)
- [x] **M1** nearest / cubic-lagrange / cubic-with-derivs
- [x] **M2** extrap lapserate / fixed / abort
- [x] **M3** vgrid cubes: 2001, 1001, 5005
- [x] **M3b** 5100 SLEVE, 4001 MAGL, 21001/21002 hybrid height
- [x] **M4** Videfset / Visint facade (composed Cvgd+Interp1D; 1002/5002)
- [x] **M5** Georef ZRefInterp parity (clamped/lapserate subset) — V3
- [x] **M6** surface / surfacewind (TestVI 7–15 goldens)
- [x] VerticalRemapper Tier-1/2 UX (0.4.2)
- [x] Vertical Mojo spans + `parallelize` over `n_ij`

### Horizontal product grids and features (post–H harness)

- [x] **O** tripole / ORCA (`ll_to_xy` Mojo↔NumPy; H2 `o_to_l`; KD stride)
- [x] **U** Yin-Yang panel path + H2 `u_to_l` (`from_yin_yang`)
- [x] **RG** ECMWF reduced Gaussian (`N320`/`O*`; native bilinear; Mojo apply)
- [x] **B** pole-inclusive ↔ georef / `gdll` (`synth_b_to_l`)
- [x] **P3** `test-horizontal` process order (ezscint pollution)
- [x] **P4** H2/V3 children NumPy build baseline; H2 **spawn** (not fork)
- [x] Gallery type-reps `O_regional` / `X_regional` (CI FST fallbacks)
- [x] **X** positional (2-D `>>`/`^^`; reuses O WithinCell)
- [x] UV / wind rotation MVP (`InterpUV` + weightindex cosa/sina)
- [x] Curvilinear conservative Z/E/#/O/X polygon clip + Mojo twin
  (`n_dst ≥ 50k`); `IV_CONSERVATIVE` / `IV_NORMALIZED_CONSERVATIVE` real
- [x] MaskYY Define/Apply; U panel yin-priority merge
- [x] Test suite layout `tests/horizontal|vertical` + `aether-test` /
  `h0`/`v0`/`test-all`
- [x] **G1** Type-matrix: process-local type-rep cache + parent preload of
  `G_global` seeded into spawn workers (`gallery.py`)
- [x] UV H2 georef field parity (L/E/Z + N/S `psn_to_l` + U InterpYYUV;
  `test_georef_uv_field_parity`; weightindex H2 still deferred)
- [x] Lambert `!` `igaxg95` gribtable decode (`from_rpn` via ig1/ig2;
  explicit kwargs still win)
- [x] **M** TIN H0 (`from_rpn` + barycentric nearest/linear COO;
  `test_m_tin.py`)
- [x] Ocean land / source masks (`src_mask` / `numpy.ma`, `dst_mask` +
  `mtrsh`, `zland` / `landval`; `Weights.with_src_mask` renorm;
  `tests/horizontal/test_masks.py`)
- [x] Near-coast spreading (`nsprd`; field-fill `mapospread_direct`-style +
  expanded wet mask; cubic floors requested `nsprd` to ≥2; `test_masks.py`)
- [x] Ocean boundary folds/halos/`nbdyf` (`OceanBdy` attrs + Regridder
  `snbdy`/`sebdy`/`*rep`/`nbdyf`; `ocean_neighbor`; nsprd + O corners;
  `test_ocean_bdy.py`)
- [x] Real aggregation (`average` / `aggr`; `nwgt` / `naggrmax`;
  reverse-locate + Chebyshev equal weights; other AGG stay nearest
  proxies; `test_aggregation.py`)
- [x] `mixt` / `mixtbc` (aggr + linear/cubic blend; threshold
  `nwgtb+1` = 5 / 13; `test_mixt.py`)
- [x] UV / `InterpUV` on **O** / **X** (mesh `di3d`/`dj3d`) and **M**
  (geographic EN); H0 in `test_uv.py` (no georef H2 O)
- [x] **M** beyond H0: cubic≡bary (`approx=linear_bary_on_tin`);
  M→structured triangle-overlap conservative; optional H2
  `test_georef_m_parity.py` (skip without `AETHER_M_FST` / CI fixture);
  SCRIP gated (polygon/TIN cons covers M→struct)
