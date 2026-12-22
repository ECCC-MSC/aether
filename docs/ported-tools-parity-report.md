# Aether — ported tools & parity/correctness report

**Date:** 2026-09-11 · **Node:** a-compute-node · **Tree:** `github.com/itsgifnotjiff/aether` @ `60fb23a` (+WIP stenfilt #31)
**Sources:** `docs/parity/feature-matrix.md`, `docs/parity/horizontal.md`, `docs/parity/vertical.md`, `docs/validation.md`, `docs/implementation/checklist.md`, `tests/`, git history.

## TL;DR

Aether re-implements the CMC remap/interp toolchain — **georef**, **librmn**
(Interp1D/Extrap1D, ezscint `gdll`/`gdllsval`), **vgrid** (`Cvgd_levels*`),
**ezinterpv** Visint + TestVI surface, **SPI** (WMS GetMap, GeoScan AVERAGE),
**d.cstintrp** (ocean aggregation/masks/boundaries), **Spooki** (barbs,
isolines, extrema, UV2WD, spatial-weighted-average, stenfilt, cut/merge/spacing),
and **earthkit-regrid/MIR** N320 — in pure Python + Mojo + NumPy, no C/Fortran
runtime deps. Every ported tool is covered by always-on property tests (H0/V0)
and, where an oracle exists, ctypes tests against pinned SSM binaries at
ULP-class tolerances (`1e-12`–`1e-10`) or float32 product tolerances
(`1e-3`–`1e-1`). Default suite (2026-09-11): **573 passed, 1 failed, 20
skipped** in 72 s.

---

## 1. Tools ported into aether

| Source (inspiration/) | What was ported | aether entry points |
|---|---|---|
| **georef 1.6.0** (BSD) | `IR_*` methods: nearest, linear/bilinear, cubic, conservative, normalized_conservative, subnearest, sublinear, weightindex; extrap undef/value/abort; combine replace/min/max/sum/average | `Regridder`, `Regridder.apply_uv`, method registry |
| georef | Grid geometry **L, A, B, G, E, Z/#, N/S, T, ! (Lambert), Y, U** (Yin-Yang stitch), plus **O** (tripole/ORCA, WithinCell+Vertex_Map), **X** (positional), **M** (TIN barycentric), **RG** (reduced Gaussian) | `grids.*`, `Regridder.from_yin_yang`, `Grid.from_rpn` |
| georef | `InterpUV` / `InterpYYUV` / `IR_WEIGHTINDEX` (UV rotation, cosa·sina), MaskYY Define/Apply | `apply_uv`, `aether.masks`, `test_yymask` |
| georef | `ZRefInterp` vertical facade (float32) | `ZRefInterpolator` |
| **librmn 20.1.0-b6 / 20.0.16** | `gdll` / `gdllfll` / `cigaxg`+`llfxy` geometry (lon/lat meshes for all grid types) | `Grid.lon_lat`, `rpn_grids` (Mojo) |
| librmn | `Interp1D`: FindPos, nearest, linear, cubic Lagrange, cubic-with-derivs; `Extrap1D`: clamped, lapserate, fixed, abort | `aether.vertical` (`find_pos`, `interp_*`, `apply_extrap`) |
| librmn (ezscint) | `gdllsval` field sampling | H3 parity only (aether path = `Regridder`) |
| **vgrid 6.9.6.1 / 6.9.11.1** | `Cvgd_levels*` level cubes, vcodes **2001, 1001, 1002, 5002, 5005, 5100 (SLEVE), 4001 (MAGL), 21001/21002 (hybrid height)** | `levels`, `levels_visint_lnp_mb`, `to_pressure` |
| **ezinterpv / TestVI** | Visint session (Videfset/Visetopt/Visint); surface/surfacewind: SL `fluxGradient` stubs, `Extrap1D_Surface*`, dual-coordinate lnP/height path; TestVI cases 7–15 goldens | `VerticalRemapper` (Tier 1/2), `vinterp`, `_surface_sl`, `_surface_extrap` |
| **SPI (Tcl/WMS, GeoScan)** | GetMap tile dest (lon/lat, `sample=origin/endpoints/centers`; row 0 = north); `i±0.5` cell edges/corners; GeoScan AVERAGE + NOP (MENF) | `grids.wms_tile`, `Grid.cell_edges_1d`/`cell_corners`, `spi_average` / `SpiAverageAccumulator` |
| **d.cstintrp** (ocean) | `average`/`aggr` index-box aggregation (`nwgt`/`naggrmax`, Chebyshev radius); `mixt`/`mixtbc` blend; land/source masks (`ma`, `mtrsh`, `zland`, `landval`); `nsprd` coast spreading; boundary folds/halos/`nbdyf` (NEMO/CICE); `-uwgdir` Fortran weight round-trip; `cstvintrp`-like ocean depth remap | `method="average"/"mixt"/...`, `Weights.with_src_mask`, `OceanBdy`, `ocean_vinterp`, `cstintrp_weights` |
| **Spooki** (C++ plugins) | Wind **barbs** (matplotlib geometry + native-grid encoding); **isolines** (marching squares); **extrema** (8-neighbour H/L, disk uniqueness); **UV2WD / WD2UV** (E grid, Yin-Yang U, geographic EN `gdlluvfuv`); **SpatialWeightedAveraging** (KM `ez_calcdist`, `exclude_edges`, TYPE_X POINTS, global Z wrap); **stenfilt** (FilterDigital, Mojo); **cut** (index-space crop + descriptor rewrite); **merge_grids** (adjacent tiles); **spacing** (neighbour dx/dy m); **transect** (geodesic bilinear / Bresenham); **transform_points** | `barbs`, `isolines`, `extrema`, `aether.uv` (`uv2wd`/`wd2uv`), `spatial_weighted_average`, `stenfilt`, `cut`, `merge_grids`, `Grid.spacing`, `transect`/`bresenham_line`, `transform_points` |
| **earthkit-regrid / MIR** | N320 reduced-Gaussian → lat/lon matrices (MIR-identical apply) | `interpolate_n320_to_latlon`, `ReducedGGRegridder`, `MirMatrixRegridder` |
| xESMF / scipy / xarray | CSR SpMV apply pattern, Dataset-in/Dataset-out UX, conservative remap reference | `_regridder_apply` (Mojo CSR + SciPy fallback), `to_pressure`, `VerticalRemapper` |
| new (no upstream) | CLI + ops: `aether-regrid`, `aether-gallery`, `aether-maps`, `aether-coverage`; weight Parquet round-trip/reuse | `aether.cli`, `gallery_cli`, `maps_cli`, `coverage_cli` |

Deferred / product-gated (not ported): grid types Q/W/R; SCRIP `scrip0/1`;
`sdfrm`; `cstharrotate`-like tidal UV; remaining `IV_*` geometry family (M10,
blocked).

## 2. Validation architecture

**Oracle policy:** georef is primary. Where georef and librmn/ezscint disagree,
match georef. librmn/ezscint only where georef has no comparable path
(H1 `gdll` geometry, H3 `gdllsval`). Vertical: pinned SSM binaries via ctypes.

**No bitwise claims** against float32 oracles — aether is float64 weights,
oracles are float32-native.

| Layer | Oracle (pinned SSM) | Pass criterion |
|---|---|---|
| **H0** (always-on) | self + Mojo↔NumPy | identity, mass/ordering, COO `max‖Δw‖ ≤ 1e-12` |
| **H1** | librmn 20.1.0-b6 `c_gdll` | lon/lat `atol ≤ 1e-4` (wrap-aware) |
| **H2** | libgeoref 1.6.0 `GeoRef.interp` | `METHOD_TOL`: nearest `1e-3`, linear `5e-3`, cubic `1e-1`, conservative `1e-2` |
| **H3** | ezscint `c_gdllsval` | nearest `1e-3`, linear `5e-3`; WMS categorical ≤0.5% class disagree |
| **V0** (always-on) | self + TestVI answer literals | property; surface state `1.6e-5`, deriv `2e-5`; Mojo↔NumPy `≤ 1e-12` |
| **V1** | librmn 20.0.16 `Interp1D_*_X8` / `Extrap1D_*_X8` | FindPos exact indices; interps `max‖Δ‖ ≤ 1e-12` (rtol=0), asc + desc |
| **V2** | libvgrid 6.9.6.1 `Cvgd_levels_8` / `_2ref_8` | vcode cubes `max‖Δ‖ ≤ 1e-10` |
| **V3** | libgeoref 1.6.0 `ZRefInterp` | NEAREST/LINEAR `1e-4`; CUBIC* `5e-4`; 4×2×2 = 16 cells + smoke |
| **site7** | live CI/ops FST (a site-local path) | SciPy↔Mojo apply parity on real cubes; gallery = visual smoke only |

## 3. Tests per ported tool

Layout: `tests/horizontal/` (62 files), `tests/vertical/` (11 files),
`tests/support/` (oracle shims: `rmn_grid_oracle`, `georef_oracle`,
`ezscint_oracle`, `vertical_oracle`, `vgrid_oracle`, `zref_oracle`,
`parity_harness` fork/spawn + DiffReport). 751 tests collected in total.

### 3.1 Horizontal remap core (georef IR_* / librmn)

| Tool | Tests | Evidence |
|---|---|---|
| nearest/linear/cubic/sub*/extrap/combine | `test_synthetic_ll`, `test_methods`, `test_cross_grids` | H0 property |
| conservative / normalized_conservative (L/A/B + curvilinear polygon, Mojo @ n_dst≥50k) | `test_conservative`, `test_conservative_curvilinear` | mass conservation; L identity vs georef H2 |
| grid geometry L/A/B/G/E/Z/#/N/S/T/!/Y | `test_grids`, `test_e_llxy_parity` (vs librmn/SPI #17), `test_polar_stereo_roundtrip`, `test_grid_parity` | H0 + H1 `c_gdll` ≤ 1e-4 |
| U Yin-Yang stitch / MaskYY | `test_cross_grids`, `test_yymask`, `test_u_perf_parity` | H0; H2 `u_to_l` |
| O tripole / X positional | `test_o_fst` (CI O.fstd), `test_x_fst` (CI X.fstd), `test_o_mojo_parity`, `test_cross_grids` | H0 Mojo↔NumPy; H2 `o_to_l` |
| M TIN | `test_m_tin`, `test_georef_m_parity` (optional `##` FST) | bary nearest/linear/cubic≡bary; M→struct cons |
| RG N320 / MIR matrices | `test_reduced_gg`, `test_mir_matrix` | earthkit-regrid matrices; Mojo apply |
| E/Z/# curvilinear `>>`/`^^` (ez_cherche) | `test_e_llxy_parity`, `test_cross_grids` | #17/#21/#22 |
| # tile windows | `test_hash_tiles` | FST grtyp # tiles (#20) |
| GenPhysX Grid API (xy_to_ll, cell_edges, bounds, fst_descriptors, method_for_celldim…) | `test_genphysx_grid_api`, `test_bounds_intersects` (#18), `test_transform_points` | issues #5–#14 |
| WMS GetMap dest | `test_wms_nearest_categorical` (H0), `test_wms_capa_live` (site7 vs ezscint/georef) | H3-style categorical |
| SPI GeoScan AVERAGE/NOP | `test_spi_average`, `test_genphysx_grid_api` (#16) | H0 + MENF |
| H2 field parity matrix (HRDPS Z→L, PSN, synth L/A/B, O→L, U→L; UV analytic wind) | `test_georef_parity` (-m georef) | METHOD_TOL, spawn children |
| H3 ezscint | `test_ezscint_parity` (-m ezscint) | synth L→L nearest/linear |

### 3.2 UV / wind (georef InterpUV + Spooki UV2WD)

| Tool | Tests |
|---|---|
| InterpUV + weightindex cosa/sina (L/E/Z/N/S/U/O/X/M) | `test_uv` (26 tests, H0), H2 analytic wind in `test_georef_parity` |
| UV2WD / WD2UV E grid + Yin-Yang U | `test_uv_u` |
| grid UU/VV → geographic EN (gdlluvfuv) | `test_uv_en` |
| Dataset UU/VV via apply_uv + extrap=nearest (#26) | `test_regrid_dataset_uv` |

### 3.3 Ocean (d.cstintrp)

| Tool | Tests |
|---|---|
| land/source masks (ma/mtrsh/zland/landval), renorm | `test_masks` (19 tests) |
| nsprd coast spreading | `test_masks` |
| boundary folds/halos/nbdyf (NEMO/CICE) | `test_ocean_bdy` |
| average/aggr (nwgt/naggrmax, Chebyshev) | `test_aggregation`, `test_aggregation_mojo_parity` (Mojo↔NumPy) |
| mixt/mixtbc (threshold 5/13) | `test_mixt` |
| uwgdir Fortran weight round-trip | `test_cstintrp_weights` |
| cstvintrp-like ocean depth remap (w_temp/salinity) | `test_ocean_vinterp` + site7 GESPS harness |
| GESPS interp_forcings vs d.cstintrp (7 types) | `test_gesps_interp`, `test_gesps_wind_interp` (-m site7, RMSE tol) |

### 3.4 Spooki plugins (recent ports)

| Tool | Tests | Oracle |
|---|---|---|
| barbs (geometry + native encoding) | `test_barbs` (10 tests) | matplotlib geometry |
| isolines (marching squares) | `test_isolines` | property + analytic |
| extrema (8-neighbour H/L, disk uniqueness) | `test_extrema` | synthetic relief |
| SpatialWeightedAveraging (#32) | `test_spatial_weighted_average` (16 tests) | H0 + `ez_calcdist` formula |
| SpatialWeightedAveraging golden (#33) | `test_spatial_weighted_spooki` (needs `SPOOKI_DIR` + Spooki FST fixtures) | Spooki published goldens; known residuals: test_1/11 ~41 cells, test_16 19, test_17/18 1 (product path needs boreal-io lon/lat — see `docs/parity/boreal-io-spatial-weighted-lonlat.md`) |
| stenfilt FilterDigital (#31, Mojo) | `test_stenfilt` (12 Spooki cases) | Spooki reference cases |
| cut (#23) | `test_cut` | index-space invariants + descriptor rewrite |
| merge_grids (#24) | `test_merge` | H0 |
| spacing (#25) | `test_spacing` | haversine, difference types, wrap |
| transect / transform_points | `test_transect`, `test_transform_points` | geodesic bilinear invariants |

### 3.5 Vertical (librmn / vgrid / ezinterpv / georef)

| Tool | Tests | Oracle & tol |
|---|---|---|
| FindPos + 4 interps × clamped/lapserate/fixed/abort, asc+desc | `test_vertical_parity` (-m vertical, V1) | rmn 20.0.16 ctypes; FindPos exact, `≤ 1e-12` |
| vcode cubes 2001/1001/1002/5002/5005/5100/4001/21001/21002 | `test_vertical_v2_cubes` (V2) | vgrid 6.9.6.1 ctypes; `≤ 1e-10` |
| Visint facade (Example.f90-shaped, TestVI 2–6/23–25 shaped) | `test_vertical_v1_visint` (V1) | composed Cvgd+Interp1D (no live `N_Visint` — SSM ships static `.a`); `≤ 1e-12` |
| surface/surfacewind | `test_vertical_surface` (V0, always-on) | TestVI 7–15 literals; state `1.6e-5`/deriv `2e-5`; 12/14/15 = error path (`MethodError`) |
| ZRefInterp PRES × CLAMPED/LAPSERATE | `test_zref_parity` (-m georef_vertical, V3) | georef 1.6.0 float32; `1e-4`–`5e-4`; 17 green 2026-08-05 |
| VerticalRemapper Tier-1/2 UX, height ASL/AGL + FIXED/ABORT (#27) | `test_vertical_remapper`, `test_remapper_height` | synthetic |
| level cube / Visint property | `test_vertical_levels`, `test_vertical_visint`, `test_vertical` (V0) | property + edges |
| Mojo↔NumPy vertical kernels | `test_vertical_mojo_parity` | `≤ 1e-12` |

### 3.6 Apply engine / engineering

| What | Tests |
|---|---|
| Mojo CSR SpMV vs SciPy (A10, f32/f64) | `test_mojo_csr_apply`, `test_mojo_parity`, `test_rpn_grids_mojo_parity` |
| apply layout / touched cache / float32 / chunked RHS (A2–A7) | `test_apply_layout` |
| Dataset multi-var workers (A8) | `test_dataset_var_workers` |
| U-panel footprint / KD / analytic Y | `test_u_perf_parity` |
| live GDPS g1 → global L | `test_gdps_g1` (-m site7) |
| live GEPS ens.pres: Z→L then PRES→PRES, SciPy↔Mojo + chain | `test_geps_ens_pres` (-m site7) |
| gallery / coverage / package boundary / errors / GPU stub | `test_gallery`, `test_coverage_and_gpu`, `test_package_boundary`, `test_errors` |

## 4. Test runs

### 4.1 Fresh run — 2026-09-11, a-compute-node

`pixi run -e dev test` (= `aether-test h0v0`, always-on H0+V0, no SSM):

```
1 failed, 573 passed, 20 skipped, 157 deselected, 1 warning in 71.74s
```

- 157 deselected = oracle/site7 cells that need SSM or a site-local path (clean skips).
- **1 failure:** `tests/horizontal/test_bounds_intersects.py::test_rotated_e_crude_aabb_false_exclude_or_include`
  (deterministic; asserts the crude `bounds()` AABB is unsafe on a >180° rotated
  E window — GenPhysX #18 documented residual; mesh_north 86.65 vs AABB north
  90.0). Needs either a bounds() fix or a relaxed/skipped assertion.
- The 20 skips are conditional (FST fixtures, SPOOKI_DIR, GPU stub).

### 4.2 Documented green runs (oracle layers, compute node)

| Date | Run | Result |
|---|---|---|
| 2026-08-04 | V1 Interp1D/Extrap1D kernels vs rmn 20.0.16 | green (`≤ 1e-12`, FindPos exact) |
| 2026-08-05 | H0–H3 full (georef 1.6.0 / rmn 20.1.0-b6 / ezscint, CI HRDPS/PSN/O/U FSTs) | all layers met |
| 2026-08-05 | V2 vgrid cubes + Visint composed + ZRef V3 + TestVI surface | green; V3 17 passed; default suite 186 passed / 30 skipped (suite has since grown to 751 collected) |
| 2026-08-05 | Live GEPS ens.pres (site7): Mojo CSR ↔ SciPy, Z→L → PRES chain | parity + timings (H ~4–5 ms, V ~1.7 ms warm apply) |

Full phased run: `pixi run test-parity` (compute node; reloads SSM between
H0 → H1–H3 → V1 → V2 → V3 so horizontal/vertical stacks are not mixed).

### 4.3 Rerun commands

```bash
# always-on (no SSM)
pixi run -e dev test                    # h0v0
# oracle layers (load SSM first — see docs/validation.md)
pixi run -e dev test-horizontal         # H2 → H1 → H3 (3 processes)
pixi run -e dev test-vertical           # V1 + V2
pixi run -e dev test-georef-vertical    # V3
pixi run -e dev test-parity             # phased full, compute node
pixi run -e dev test-parity-site7       # + live site7
```

## 5. Known gaps (honest limits)

1. **`test_bounds_intersects` red** (above) — only current failure in default suite.
2. **surfacewind physics** has no non-trivial golden (TestVI 12/14/15 assert the
   `MethodError` path only; wind SL stubs ported but unproven numerically).
3. **Spooki goldens** skip without `SPOOKI_DIR`; with it, small residuals at
   KM `d≈r` boundary cells; product path blocked on boreal-io Spooki-parity
   lon/lat (#33 ticket, `docs/parity/boreal-io-spatial-weighted-lonlat.md`).
4. **georef 1.6.0** rejects conservative Z→L / src≠dst L AGG — HRDPS
   conservative stays in the skip set (aether polygon path is H0-covered).
5. **Bitwise vs georef** unclaimable (no portable weight dump); float32 product
   tols only. AGG/`IV_*` length-point family blocked (M10).
6. **Deferred by product gate:** Q/W/R grids, SCRIP, `sdfrm`, tidal UV.

## 6. Claim summary

| Axis | Hardest claim | Status |
|---|---|---|
| Horizontal self | Mojo↔NumPy COO `≤ 1e-12` | green (H0) |
| Horizontal geometry | lon/lat vs `c_gdll` `≤ 1e-4` | green (H1) |
| Horizontal field | vs georef `IR_*` `METHOD_TOL` | green (H2) |
| Horizontal sampling | vs ezscint `gdllsval` | green (H3) |
| Vertical kernels | vs Interp1D/Extrap1D `≤ 1e-12`, FindPos exact | green (V1) |
| Vertical cubes | vs vgrid `Cvgd_levels*` `≤ 1e-10` | green (V2) |
| Vertical surface | TestVI acceptance `1.6e-5`/`2e-5` | green (V0-surface); wind golden pending |
| Vertical ZRef | vs georef float32 `1e-4`–`5e-4` | green (V3) |
| Live ops data | SciPy↔Mojo apply parity on GEPS/GDPS cubes | green (site7) |
