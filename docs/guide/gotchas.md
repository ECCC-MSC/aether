# Gotchas

Practical pitfalls. Full gap tables: [parity/horizontal.md](../parity/horizontal.md) §7,
[parity/vertical.md](../parity/vertical.md) gaps, [checklist.md](../implementation/checklist.md) Todo.
Incidents: [science-progress.md](../implementation/science-progress.md).

## Horizontal

| Gotcha | What to do |
|--------|------------|
| **`isel` vs `cut`** | Slicing `y`/`x` keeps parent `ni/nj/ig1..ig4` / `>>`/`^^`. FST write then emits the **parent** grid. Use `cut` / `Grid.cut` (inclusive 0-based window). `merge_grids` mosaics adjacent same-projection tiles. Neither remaps (`Regridder`). `U` cut keeps `grtyp=U` (Spooki `^>` path); `merge_grids` rejects Yin-Yang (`ERROR_MATRICES_YINYAN`). O/M out of scope for v1. |
| **B-grid** | Pole-inclusive (georef / librmn): `Δlon=360/(ni−1)`, latitudes include ±90. Matches `gdll` and H2 `synth_b_to_l`. |
| **Conservative** | Real spherical overlap on L/A/B axes; curvilinear Z/E/#/O/X via convex polygon clip (`conservative_curvilinear`); **M→structured** via triangle–cell overlap (`conservative_tin`). Dest M unsupported. U/Y unsupported. Georef 1.6.0 rejects HRDPS Z→L `IR_CONSERVATIVE` (“Invalid interpolation method”) and often rejects src≠dst L AGG — H2 keeps those skips. |
| **`sdfrm`** | No T/F flag. Z/`#` remaps use aether stencils/KD without cstintrp `caggrt` / `niter_max_weight_solver`. Deferred until weight-solver / local-deformation semantics are clear. |
| **Curvilinear Mojo** | Polygon Mojo path is clip/search only (`n_dst ≥ 50k`); cell quads / areas / bboxes stay NumPy. |
| **AGG / other `IV_*`** | `average` / `aggr` is real index-box aggregation (`nwgt`/`naggrmax`; Fortran `R=max(nwgt-1,0)` so 0 and 1 both mean nearest-only). `mixt`/`mixtbc` blend aggr with linear/cubic per dest when aggr donors `≥5` / `≥13`. Other AGG (`maximum`, …) and length/point/within `IV_*` stay nearest/bilinear proxies — **not** H2. Area `iv_conservative` is real (field alias). **M10** blocked — [open-questions](../parity/open-questions.md#m10--deferred-iv_-geometry-family). |
| **U field parity** | Use `Regridder.from_yin_yang` (panel footprint merge). With poles + rotated axes, overlap uses **MaskYY** yin-priority (`AX∈[45,315]`, `AY∈[-45,45]`); else closer-panel KD. Flat getll→Y is wrong; H2 covers CI `U.fstd`→`L.fstd` as `u_to_l`. Land/`InterpMask` on U still unsupported upstream. |
| **G via georef FST** | Synth G GRID → `getll` NaN in georef 1.6.0; use H1 `c_gdll` for geometry. |
| **H2 children force NumPy build** | Spawned H2 cells patch Mojo off so georef field tols use a NumPy weight-build baseline. H0 covers Mojo↔NumPy COO build + Mojo CSR apply. H3 does not disable Mojo. Opt-in: `AETHER_BUILD_BACKEND=mojo`. |
| **`test-h` / `aether-test h` order** | Three pytest processes: georef (H2) → rmn_grid (H1) → ezscint (H3). Avoids ezscint grid-table pollution of forked H2 children. Same as `test-horizontal`. |
| **Suite layout** | H0 modules live in `tests/horizontal/` (`-m h0`); V0 in `tests/vertical/` (`-m v0`). Deselect: `aether-test h0 --except PATTERN`. |
| **`test-parity` = compute node** | `pixi run test-parity` / `aether-test all` chains H0→H1–H3→V1→V2→V3 with **SSM reloads between phases**. Do not run on the landing node; use `test-parity-site7` only when you want live ops FSTs. |
| **O type-rep / gallery** | `O_regional` is in `TYPE_REP_IDS`; gallery calls `attach_positional_lonlat` (open_fst skips O/X `>>`/`^^`). Missing ops FST → CI ``O.fstd` (set `georef_ci_grids` in site.local.yaml)`. |
| **X type-rep / gallery** | `X_regional` same path; CI fallback `X.fstd` (same mesh as `O.fstd`). H1/H2 oracles unavailable for primary X. |
| **UU/VV scalar remap** | Remapping UU alone is wrong on rotated / ocean meshes. Use `Regridder.apply_uv(uu, vv)` (`interpuv` or `weightindex` / `auto`). O/X use mesh-local i/j bases (`di3d`/`dj3d`); M is geographic EN. Unsupported: T/`!`/Q/W/R. U remap uses `from_yin_yang`; on-grid `uv2wd`/`wd2uv` split panels onto the E path. On-grid true-north UUN/VVN is `grid_uv_to_en`, not `uv2wd` then L `wd2uv`. No georef H2 claim for O UV. |
| **UV leading dims** | `apply_uv` / InterpUV accept `(..., ny, nx)`. Dest lat/lon are gathered with spatial-modulo flat indices (`#37`). Yin-Yang panel splits use `uu[..., :yin_ny, :]`, not `uu[:yin_ny]`. |
| **UV + MAXIMUM extrap** | Spooki vector paths keep a 0-initialized buffer and only write samples whose dest maps within ~0.5 source-index of the mesh; farther exterior stays 0. Within that margin, `extrap=maximum\|minimum` uses edge-pair bilinear with **tx/ty past [0,1]** (linear past the last interval) — not VALUE’s t→0\|1 clamp. `apply_uv` applies the near-mask when `extrap_value` is default (`#37`). |
| **NEAREST vs ezscint** | Scalar NEAREST can leave sparse interior residuals (IHG `test_13`: max\|d\|~0.54 K, ~38 cells over 0.1 on a TYPE_N mesh). Do not loosen thermo catalog atol; treat as KD/tie-break drift vs ezscint (`#37`). |
| **YinYang UV remaps** | U→non-U uses panel SpMV + MaskYY merge (`apply_uv_interpuv_yy`). Non-U→U runs full InterpUV per dest panel then concatenates (`apply_uv_interpuv_to_u`, georef `yyin==0 && yyout==1`) — never SpMV the stacked U. U→Z residual vs ezscint may remain (max\|d\|~1.3 / ~0.3% cells \|d\|>0.1 at catalog atol 1e-4) (`#37`). |
| **Cubic = RPN/ezscint** | Horizontal cubic uses librmn ``interp_mod.cubic`` / ``ez_rgdint_3_*`` weights (not Keys/Catmull-Rom). Lon-periodic sources wrap the 4-point x stencil (`periodic_lon`); must **not** fall back to bilinear. NumPy + Mojo share the kernel. Tiny grids (`nx<4` or `ny<4`) still degrade to bilinear (`#37`). |
| **Repeated lon seam → ``lon_period=nx-1``** | Z/A axes that store both ``0°`` and ``360°`` (`lon_seam_repeated`) must wrap with period ``nx-1``. Wrapping with ``nx`` double-counts the ghost column and skips the last unique neighbour — the residual on IHG Z→U cubic SpMV (`#37`). |
| **Z E poles via CF rlon** | open_fst may attach CF `rlon`/`rlat`+lon/lat and drop `>>`/`^^`. `Grid.from_dataset` still recovers E poles from `fst_meta_records` (`extract_fst_axis_e_ig`) so UV2WD / rotated `ll_to_xy` see `xlat1…xlon2` (`#37`). |
| **U dest UV compact** | InterpUV compact finite-gather must not feed 1-D lat/lon into `_u_wd2uv` (panel `yin_ny` slice). U→non-U rotate on the full 2-D mesh; non-U→U uses per-panel InterpUV (`#37`). |
| **TYPE_U spacing** | `Grid.spacing` / `grid_spacing` splits Yin/Yang panels so the stitch row is not a geographic neighbour. Non-PS earth radius is ``6371000`` m (GeoRef ``EARTHRADIUS`` / RPN); N/S stay ``6.371e6``. Spooki goldens use ``c_gdll`` panel lon/lat + ``ezCalcDist``; open_fst lon/lat still leave O(100)–O(500) m localized residuals (catalog ``test_19–21``, SENSITIVE TO OPTIMIZATION) — `#37` Theme 5. |
| **`>>`/`^^` without CF lon/lat** | `Grid.from_dataset` falls back to FST positional `>>`/`^^`. If those axis records are `grtyp=E`, their ig1..ig4 are **E poles** and axes are rotated tic/tac — not geographic lon/lat (`#37`). Geographic axes (no E tip-tac) meshgrid as lon/lat. |
| **Ocean land masks** | Opt-in: `src_mask` / `numpy.ma` (wet=1), `dst_mask` + `mtrsh` (default 0.5), `zland` / `landval` (cstintrp coupling: `zland`⇒0; `landval==-999.9`⇒no fill; `999.9`⇒mean of wet). Dry source donors are dropped and weights renormed — not baked into Parquet. U-panel `src_mask` / `nsprd` apply **per Yin/Yang panel** (`spread_stacked_u`); `nsprd>0` without a mask uses finite samples as wet. Non-U `nsprd` still requires a mask. When `nsprd>0`, cubic floors to ≥2. |
| **cstintrp `uwgdir`** | Fortran sequential-unformatted (`numwgt; nwgt; wgt; iwgt; jwgt; mwgt`), not FST. `aether.cstintrp_weights` → COO. GESPS YY files are typically big-endian. Do not commit ~1 GB ops binaries; pass `--uwgdir` on compare scripts. |
| **Ocean depth remap** | `apply_ocean_vinterp` is **not** `to_pressure` / `VerticalRemapper`. Depths are cell centers (m); edges from `upbns0`-style reconstruction; overlap `wwgt` as in `cstvintrp`. |
| **Ocean folds / halos** | Grid attrs `nbdy`/`webdy`/`nrepeat`/`werepeat` (or Regridder `snbdy`/`sebdy`/`*rep`); NEMO defaults T/F⇒`nrepeat=1`, `sebdy`⇒`werepeat=2`. Used by `nsprd` neighbors + O `_cell_corners` / Mojo `o_ll_to_xy`. `nbdyf` dest rim copy after apply. SCRIP-style halo collapse deferred (gate: only if polygon cons insufficient). |
| **UNDEF 0.5-cell halo** | On **lon-periodic** (global) sources only, `extrap=undef` VALUE-clamps dests within **0.5 source-index in y** (poles at fy=`−0.5` / `ny−0.5` when the last lat is ±89.85). Farther points and all exterior dests on non-periodic / regional sources stay NaN so postproc `VALUE=#` fill can fire and O→L UV analytic remaps stay clean (`#37` IHP poles). |
| **KD far-gate** | Curvilinear `ll_to_xy` rejects queries farther than ~1 source cell (NaN → undef). Needed so bilinear/nearest do not fill antipodes (N→global wedges). For xESMF `nearest_s2d`-style full dest coverage: `AETHER_KD_FAR_GATE=0` or `Regridder(..., far_gate=False)`. Equidistant donors resolve to the **minimum flat source index** (`KD_TIE_*`, #39). Lock an external dense map with `Weights.from_nearest_src_idx` + `Regridder(..., weights=...)`. |
| **M TIN** | Cubic ≡ barycentric linear (`meta["approx"]=linear_bary_on_tin`, georef-faithful). Conservative is **M→structured only** (triangle overlap, equal `w/3` to nodes); dest `grtyp=M` raises. Optional H2: `AETHER_M_FST` or CI `M.fstd` (`test_georef_m_parity`); skips without fixture. SCRIP gated — prefer polygon/TIN cons unless dest M / `scrip1` / general mesh needed. |
| **Gallery ≠ oracle** | Visual / ops smoke only. |

## Vertical

| Gotcha | What to do |
|--------|------------|
| **Hybrid A/B coords** | `Axis.from_dataarray` reads CF `hyb_a`/`hyb_b`/`hyb_c` plus `fst_vcode`/`fst_vctype` on the vertical coordinate (open_fst Spooki fixtures). Missing tables still raise a clear `MethodError`. Hybrid→pressure needs `surface='P0'` or `companions={'p0': ...}`; SLEVE (vcode 5100) also accepts `companions={'p0_ls': ...}` / `P0LS`, else falls back to P0 (`#37`). |
| **Horizontal SSM ≠ vertical SSM** | Do not mix graniterapids georef stack with amd64 Interp1D/vgrid pins. Load the stack that matches the marker. Prefer `pixi run test-parity` (phased reloads) over a single mixed shell. |
| **No live `N_Visint`** | SSM ships static `libezinterpv90.a` only. V1 asserts vs composed Cvgd+Interp1D. |
| **Surfacewind goldens** | TestVI 12/14/15 never pass Y arrays → `MISSING_SURFACE_DATA`; aether raises `MethodError`. TQ surface goldens are the real numeric check. |
| **ZRef subset** | Georef exposes CLAMPED/LAPSERATE only (no fixed/abort through ZRef). |
| **Mojo off in V3 children** | Same pattern as H2 — NumPy baseline in forked oracle processes. |
| **Intel first for V2** | Load `inteloneapi-compiler_…` before rmn/vgrid or `libirng.so` fails. |

## Performance / Mojo

| Gotcha | What to do |
|--------|------------|
| **Single 2-D field ≈ SciPy** | Mojo CSR wins on **multi-field** cubes (5–37×). Gallery wall is I/O. |
| **GEPS gallery wall ≠ apply** | 128 panels ~80 s wall; each remap apply ~3 ms. Do not quote wall as SpMV time. |
| **Editable without `.so`** | First import may compile via `mojo.importer`; rebuild after kernel edits — [install.md](install.md). |
| **Raw `UnsafePointer` from numpy** | Read-after-free if origin is untracked. Use `from_numpy_array` spans — [performance.md#mojo-numpy-buffer-bug](../performance.md#mojo-numpy-buffer-bug). Vertical/conservative still have latent `_f64_ptr` helpers. |
| **Gallery spawn** | Use spawn (not fork); pin `AETHER_KD_WORKERS=1` in children. **G1**: parent preloads `G_global` once and seeds each worker via `ProcessPoolExecutor` initargs; lazy `_TYPE_REP_CACHE` for other type-reps. |

## API / data

| Gotcha | What to do |
|--------|------------|
| **`reuse_weights=True`** | Requires an existing Parquet at `filename`. |
| **Lon convention** | L grids: 0–360 vs −180–180 — pick deliberately for plotting. |
| **Float32 oracles** | Georef / ezscint / ZRef fields are float32; aether weights are float64. Product tols, not bit-identity. |
| **Ops TT is not truth** | Remap analytic fields for parity; gallery ops fields are smoke. |

Next: [flags.md](flags.md) · [parity/feature-matrix.md](../parity/feature-matrix.md)
