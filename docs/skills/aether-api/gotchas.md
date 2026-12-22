# aether API gotchas (users)

Practical pitfalls for remapping with the public API. Maintainer / test / SSM
rows live in [guide/gotchas.md](../../guide/gotchas.md).

## Horizontal

| Gotcha | What to do |
|--------|------------|
| **Lon convention** | L destinations: pick 0–360 vs −180–180 deliberately (plotting and grid constructors). |
| **B-grid** | Pole-inclusive: `Δlon=360/(ni−1)`, latitudes include ±90. |
| **Conservative** | Real spherical overlap on L/A/B; curvilinear Z/E/#/O/X via polygon clip; **M→structured** via TIN overlap. **Dest M unsupported.** **U/Y unsupported.** `method_for_celldim(2, dst)` raises on dest M/U/Y (no bilinear fallback). |
| **AGG / `IV_*` proxies** | `average`/`aggr` and `mixt`/`mixtbc` are real. Other AGG names and length/point/within `IV_*` are nearest/bilinear **proxies** — not full geometry family. Prefer named methods you intend. |
| **SPI GeoScan AVERAGE** | `spi_average` / `geoscan_average` (or `SpiAverageAccumulator`) — source-driven ROUND/AABB scatter + Accum/NOP. Not cstintrp `average` and not `conservative`. Multi-tile MENF must use the accumulator. |
| **Yin–Yang (U)** | Use `Regridder.from_yin_yang` or stacked `subgrid="all"`. Apply the stacked cube — a single panel raises `MethodError`. Flat getll→Y is wrong. With poles + rotated axes, overlap uses MaskYY yin-priority; else closer-panel KD. `src_mask` / `nsprd` run per panel. |
| **UU/VV as scalars** | Remapping UU alone is wrong on rotated / ocean / stereo meshes. Use `Regridder.apply_uv(uu, vv)`. O/X use mesh-local i/j bases; M is geographic EN. Unsupported: T/`!`/Q/W/R. U remap needs `from_yin_yang` then `apply_uv`; on-grid `uv2wd`/`wd2uv` split Yin/Yang onto the E path. True-north UUN/VVN: `grid_uv_to_en`, not `uv2wd` then L `wd2uv`. |
| **M TIN cubic** | Cubic ≡ barycentric linear on triangles (`meta["approx"]=linear_bary_on_tin`). Conservative is M→structured only. |
| **O / X lonlat** | May need positional lon/lat attachment when `>>`/`^^` are absent from FST opens. |
| **Regional rotated Z/E** | `ll_to_xy` uses `ez_cherche` linear extrap off `>>`/`^^` (not `left=nan`). `extrap=undef` still drops dests whose indices ROUND/floor outside `[0, nx) × [0, ny)`. Global wrap only when `rlon` span > 350°. |
| **GenPhysX rasters** | No GeoTIFF source in aether. Mosaic with GDAL then `Regridder`. |

## Weights and data

| Gotcha | What to do |
|--------|------------|
| **`reuse_weights=True`** | Requires an existing Parquet at `filename`. Missing file → error. |
| **Vertical has no Parquet** | Only horizontal `Regridder` weights persist. Rebuild vertical each call. |
| **Float32 vs float64** | Many ops / reference fields are float32; aether weights are float64. Expect product tolerances, not bit-identity. |
| **Ops TT ≠ truth** | Remap analytic fields for numerical checks; gallery / ops fields are smoke. |
| **Gallery ≠ oracle** | Visual / ops smoke only — not a parity claim. |

## Ocean masks and folds

| Kwarg / attr | Notes |
|--------------|--------|
| `src_mask` / `numpy.ma` | Wet=1. Dry source donors dropped; weights renormed (not baked into Parquet). U-panel: per Yin/Yang panel. |
| `dst_mask` + `mtrsh` | Default threshold `0.5`. |
| `zland` / `landval` | cstintrp-style coupling: `zland`⇒0; `landval==-999.9`⇒no fill; `999.9`⇒mean of wet. |
| `nsprd` | Default 0. Pre-interp 4-neighbor coast fill. Non-U needs a source mask; U panels use finite samples if omitted. When `nsprd>0`, cubic floors to ≥2. |
| Halos | Grid attrs `nbdy`/`webdy`/`nrepeat`/`werepeat` (or Regridder `snbdy`/`sebdy`/`*rep`). NEMO defaults: T/F⇒`nrepeat=1`, `sebdy`⇒`werepeat=2`. |

## Performance (what to quote)

| Gotcha | What to do |
|--------|------------|
| **Single 2-D field** | ≈ SciPy. Mojo CSR wins on **multi-field** cubes. |
| **Gallery wall time** | Dominated by I/O and panel loops — not SpMV. Quote apply time separately. |

## Vertical (user path)

| Gotcha | What to do |
|--------|------------|
| **Hybrid / sigma** | Pass surface pressure (`surface="P0"` or `companions={"p0": ...}`). |
| **Preferred API** | `to_pressure` / `vinterp` / `VerticalRemapper` — not Visint/ZRef unless you need that shape. |
| **Ocean depth** | GESPS T/S after horiz uses `apply_ocean_vinterp` (`cstvintrp`), not `to_pressure`. |
| **ZRef extrap** | Georef-style path exposes CLAMPED / LAPSERATE only (no fixed/abort through ZRef). |

## Deferred / unsupported (do not assume)

- `sdfrm` T/F weight-solver flag — not implemented; Z/`#` remaps use aether stencils.
- SCRIP `scrip0`/`scrip1` — gated; prefer `Method.CONSERVATIVE`.
- Grid types `Q` / `W` / `R` — not supported.
- Dest `grtyp=M` conservative — raises.
- PGSM-style products (thickness, precip increments, field algebra) — out of scope.

Next: [SKILL.md](SKILL.md) · [guide/gotchas.md](../../guide/gotchas.md) ·
[parity/feature-matrix.md](../../parity/feature-matrix.md)
