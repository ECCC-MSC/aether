# Use case: GenPhysX model-grid remap

GenPhysX M1–M2 should consume aether `Grid` / `grids` / `Regridder` /
`transform_points`, not a SPI `georef` reimplementation. GitLab issues #5–14,
#16–#20.

## Happy path (M1)

```python
from aether import Regridder, grids_from_fst, method_for_celldim

dsts = grids_from_fst("grid.fst")          # one Grid per >>/^^ pair
dst = dsts[0]
assert dst.grd_typ_s() in {"GU", "LU"}     # GEM TOPO digital-filter flag
method = method_for_celldim(celldim, dst)  # 1→nearest, 2→conservative
out = Regridder(dem, dst, method=method)(dem)
```

Fractional index → lon/lat (cell corners at `i±0.5`):

```python
lon, lat = dst.xy_to_ll(i, j)
west, south, east, north = dst.bounds()  # crude AABB — see footprint note
ring = dst.footprint_polygon()   # closed (N, 2); may unwrap across the dateline
if dst.intersects_lonlat_bbox(tile_w, tile_s, tile_e, tile_n):
    ...
```

`bounds()` is a **crude AABB**. On rotated **E** / **Y** / **U** it can span
>180° lon or truncate lat vs the mesh — do **not** use it alone to cull USGS
tiles. Prefer `intersects_lonlat_bbox` (projection hit-test, #18).

Rewrite the same tic/tac later (GenPhysX M8 writer, **not** aether):

```python
meta = dst.fst_descriptors()  # grtyp, ig1..ig4, ni, nj, ax, ay
```

## Raster / GeoTIFF (#12, wontfix)

Aether stays Dataset/Grid in. GenPhysX mosaics USGS/SRTM tiles with GDAL, then
`Regridder(da, dst, ...)`. No `Grid.from_gdal`.

## USGS `#` tile windows (#20)

Topo FSTs (`me_usgs2002`) store many grtyp `#` ME records that are windows into
a parent `>>`/`^^` mesh (`ig3`/`ig4` 1-based origin, `ni`/`nj` tile size). Use:

```python
import numpy as np
from aether import grids_from_fst_hash_tiles, SpiAverageAccumulator

tiles = grids_from_fst_hash_tiles("me_usgs2002.fst", nomvar="ME")
acc = SpiAverageAccumulator(dst, celldim=1)
for tile in tiles:
    tw = float(np.nanmin(tile.grid.lon))
    ts = float(np.nanmin(tile.grid.lat))
    te = float(np.nanmax(tile.grid.lon))
    tn = float(np.nanmax(tile.grid.lat))
    if not dst.intersects_lonlat_bbox(tw, ts, te, tn):
        continue
    acc.accumulate(tile.grid, tile.field)
out = acc.finalize()
```

Each tile is built with **`ig*=0`** and sliced geographic axes. Do **not** pass
window `ig3`/`ig4` into `from_rpn` as E poles (nonzero ig on Z/# selects
rotation).

## SPI GeoScan AVERAGE (#16 / #19) — MENF multi-tile

Tcl `fstdfield gridinterp … AVERAGE False` per tile then `NOP True` is **not**
`nearest`, `conservative`, or cstintrp `average`. Use
`SpiAverageAccumulator` (alias method `geoscan_average` / `spi_average`):

```python
from aether import SpiAverageAccumulator

acc = SpiAverageAccumulator(dst, celldim=2)  # GenX::Param(Cell)
for tile_grid, me in usgs_tiles:
    acc.accumulate(tile_grid, me)
out = acc.finalize()  # Buffer / Accum; uncovered stays NaN
```

`accumulate` batch-projects then scatters via **Mojo** when available (NumPy
`add.at` fallback; `AETHER_SPI_AVERAGE_BACKEND=scalar|numpy|mojo`). GenPhysX
can drop its local vectorized celldim=1 duplicate.

Single-tile only: `Regridder(src, dst, method="spi_average", celldim=1|2)`.
Do **not** change `method_for_celldim` — it stays nearest/conservative.

## Conservative dest U/Y/M (#13, deferred)

`-celldim 2` on dest **M**, **U**, or **Y** raises `MethodError` (no bilinear
fallback). For SPI AVERAGE mosaics use `SpiAverageAccumulator` (#16). Yin and
Yan panels are generated **separately** (do not merge into dest U). v1 dests
for conservative are L/Z/E/#.

`conservative` is mass overlap (`w = A_ov / A_src`). cstintrp `average` is a
donor-cell AGG mean — not the celldim-2 mapping and not GeoScan AVERAGE.

## Indices

Aether `xy_to_ll` / `ll_to_xy` are **0-based**. librmn `gdllfxy` / `gdxyfll` are
1-based (`i_aether = i_rmn - 1`). SPI `fstdfield stats -project` is 0-based like
aether.

Pure **E** without regional ``>>``/``^^`` uses analytic ``ez_ll2ergd`` spacing
(#17). **Regional E** (RDPS-like positional axes) uses ``ez_cherche`` axis
interpolation with rotated lon in ``[0, 360)`` — same as **Z/#** with E poles
(#21/#22). Off-axis queries extrapolate (SPI `gdxyfll`); they are not NaN.
Do not change GeoScan AVERAGE semantics to paper over index drift.
