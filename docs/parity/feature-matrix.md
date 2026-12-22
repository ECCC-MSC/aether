# Feature parity matrix

What aether implements vs the libraries it was inspired by. Claim strengths:
[validation.md](../validation.md). Evidence: [horizontal.md](horizontal.md),
[vertical.md](vertical.md).

## Grid types (`grtyp`)

| grtyp | aether | vs librmn `gdll` (H1) | vs georef field (H2) | Notes |
|-------|--------|----------------------|----------------------|-------|
| **L** | done | float32-class | nearest/linear/cubic/cons† | Lon 0–360 vs −180–180 |
| **A** | done | exact / machine | synth A→L stencil | |
| **B** | done | float32-class | synth B→L stencil | Pole-inclusive (≡ georef/librmn) |
| **G** | done | ~1e-5 lat | FST `getll` NaN | Prefer H1 `gdll` |
| **E** | done | float32-class `gdxyfll` | via Z/E axes | Pure E: analytic `ez_ll2ergd`; regional E+`>>`/`^^`: `ez_cherche` axis interp (#17/#21/#22) |
| **Z** / **#** | done | HRDPS Z | HRDPS→L stencil | Regional Z+E: `ez_cherche` extrap (#22) |
| **N** / **S** | done | PSN float32-class | PSN→L stencil | |
| **T** | done | — | — | Explicit clat/clon/d60 |
| **!** | done | — | — | Lambert; igaxg95 gribtable decode |
| **Y** | done | — | — | Irregular / point |
| **RG** | done | — | — | ECMWF reduced GG (`N320`/`O*`); native bilinear; [reduced-gg.md](../guide/reduced-gg.md) |
| **U** | done | panel getll smoke | U→L stencil (`u_to_l`) | Yin-Yang; `from_yin_yang` + MaskYY merge when poles/axes |
| **O** | done | — | O→L stencil (`o_to_l`) | ORCA/tripole; georef WithinCell+Vertex_Map; Mojo↔NumPy; gallery type-rep `O_regional` |
| **X** | done | — | — | Positional 2-D `>>`/`^^`; reuses O `ll_to_xy` (CI `X.fstd` ≡ `O.fstd`); gallery type-rep `X_regional`; no georef LL2XY / librmn |
| **M** | H0+ | — | opt. `##` FST | TIN: bary nearest/linear/cubic(≡bary); M→struct cons; H2 skip-ok |
| **Q** / **W** / **R** | deferred | — | — | Product ask — [open-questions G8](open-questions.md#g8--grid-types-q-w-r) |

† Conservative: aether L/A/B axes; georef identity L↔L (src≠dst L AGG rejected in 1.6.0).

## Horizontal methods

| Method | Implementation | georef `IR_*` | In H2 matrix? |
|--------|----------------|---------------|---------------|
| `nearest` | real stencil | `IR_NEAREST` | yes |
| `linear` / `bilinear` | real stencil | `IR_LINEAR` | yes |
| `cubic` | real stencil | `IR_CUBIC` | yes (looser tol) |
| `conservative` | real L/A/B + curvilinear polygon (Mojo @ `n_dst≥50k`) | `IR_CONSERVATIVE` | L identity only (H2: HRDPS Z→L still skipped) |
| `normalized_conservative` | real L/A/B + curvilinear (Mojo @ `n_dst≥50k`) | `IR_NORMALIZED_CONSERVATIVE` | L identity only |
| `subnearest` / `sublinear` | real | — | property only |
| `average` / `aggr` | real index-box aggregation (`nwgt`/`naggrmax`) | AGG / `IR_AVERAGE` (cstintrp) | **no** (d.cstintrp oracle; G2) |
| `spi_average` / `geoscan_average` | real GeoScan scatter ROUND/AABB + Accum/NOP | SPI `Def_GridInterpAverage` | **no** (H0 synthetic; GenPhysX MENF) |
| `mixt` / `mixtbc` | real aggr + linear/cubic blend (threshold 5 / 13) | cstintrp `mixt`/`mixtbc` | **no** |
| AGG proxies (`maximum`, `sum`, …) | nearest/bilinear proxy | AGG | **no** |
| `iv_conservative` / `iv_normalized_conservative` | real polygon **field** alias | GPC geom in georef | property only |
| other `IV_*` (length / point / within / …) | bilinear proxy | GPC geom burn | **no** — **M10 blocked** ([open-questions](open-questions.md#m10--deferred-iv_-geometry-family)) |
| `weightindex` | apply / Parquet | — | reuse path |
| `apply_uv` (InterpUV / cosa·sina) | real H0 + U panel; O/X mesh bases; M=EN | `InterpUV` / `InterpYYUV` / `IR_WEIGHTINDEX` | H2 analytic wind (L/E/Z, PSN N, U nearest/linear; O not in georef UV2WD; weightindex H2 deferred) |

**ezscint H3:** nearest/linear on synth L→L via `gdllsval`, plus categorical nearest on a WMS-style dest mesh (linspace endpoints, row 0 = north).

### Claim strength (horizontal)

| Strength | Tolerance | Where |
|----------|-----------|-------|
| Float64 COO self | `max‖Δw‖ ≤ 1e-12` | Mojo↔NumPy |
| Float32 geometry | lon/lat `≤ 1e-4` | vs `c_gdll` |
| Float32 product | method `METHOD_TOL` | vs georef / ezscint |

## Vertical

| Feature | aether | Oracle | Tol / note |
|---------|--------|--------|------------|
| FindPos | done | librmn Interp1D_8 | exact indices |
| nearest / linear / cubic Lagrange / cubic+derivs | done | Interp1D_8 | `≤ 1e-12` |
| clamped / lapserate / fixed / abort | done | Extrap1D_8 / raise | `≤ 1e-12` / `ExtrapAbort` |
| surface / surfacewind | done | TestVI 7–15 | state `1.6e-5`; wind = error path |
| vcodes 2001, 1001, 1002, 5002, 5005 | done | vgrid 6.9.6.1 | `≤ 1e-10` |
| 5100, 4001, 21001, 21002 | done | vgrid 2ref | `≤ 1e-10` |
| Visint facade | done | composed Cvgd+Interp1D | no live `N_Visint` `.so` |
| ZRefInterp PRES × CLAMPED/LAPSERATE | done | georef float32 | `1e-4`–`5e-4` |

### Claim strength (vertical)

| Strength | Where |
|----------|-------|
| Float64 ULP-class (`1e-12`) | Interp1D / Extrap1D / Visint-composed |
| Float64 tight (`1e-10`) | vgrid cubes |
| TestVI acceptance | surface TQ |
| Float32 product | ZRef V3 |

## Library summary

| Library | What aether copied / matched | Hardest claim |
|---------|------------------------------|---------------|
| **georef** | `IR_*` methods, projections, ZRefInterp | Float32 product (H2 / V3) |
| **librmn** | `gdll` geometry, Interp1D/Extrap1D | H1 float32-class; V1 `1e-12` |
| **ezscint** | `gdllsval` field sample | H3 nearest/linear |
| **ezinterpv** | Visint session + TestVI surface | Composed `1e-12`; surface acceptance |
| **vgrid** | `Cvgd_levels*` formulas | Listed vcodes `1e-10` |

## Still open

From [checklist.md](../implementation/checklist.md) Todo: GPU TileTensor; length/point `IV_*`
(M10 blocked); deferred grids `Q` / `W` / `R`; ocean / `d.cstintrp` parity
(companions). SCRIP gated (only if polygon/TIN cons insufficient); `sdfrm`
gated (until weight-solver / deformation semantics are clear). **M** TIN H0+
(cubic/cons; H2 optional), **O** / **X**, UV (L/E/Z/N/S/U + O/X mesh + M EN),
ocean land masks + `nsprd` + folds/halos/`nbdyf`, real `average`/`aggr` +
`mixt`/`mixtbc`, and Mojo `rpn_grids` (P2.2) are done.

Next: [horizontal.md](horizontal.md) · [vertical.md](vertical.md) · [gotchas.md](../guide/gotchas.md)
