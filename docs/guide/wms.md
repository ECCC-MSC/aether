# WMS GetMap destination meshes

WMS consumers remap a source field onto an arbitrary `(height, width)` lon/lat
mesh in EPSG:4326. Use [`grids.wms_tile`](../../src/aether/grid.py) rather than
hand-building `Grid(lon=2d, lat=2d, grtyp="L")`.

## SPI origin vs endpoints vs OGC centres

| `sample` | Pixel locations | Matches |
|----------|-----------------|---------|
| `"origin"` (default; alias `"spi"`) | `west + i/width * Δlon`, NW corner of pixel `(i, j)` | SPI / Tcl CMCDataServer GetMap/GFI |
| `"endpoints"` | `np.linspace(west, east, width)` including BBOX corners | inclusive edge mesh (**not** SPI) |
| `"centers"` | `west + (i + 0.5) * dx` | OGC WMS pixel centres |

`row0="north"` (default) puts image row 0 at `north` (PNG / WMS). Origin
latitudes are then `north - j/height * (north-south)`; last sample is at
`east - dx`, `south + dy`, not the opposite bbox corner. Use `row0="south"`
when the dest must match `grids.latlon` (lat increasing).

On CAPA 2.5 km, inclusive linspace (`endpoints`) and OGC centres both disagree
with live SPI PNG by ~18%. `origin` (`i/width`) is the SPI dest. Default for a
CMC WMS replacement is origin + row0 north.

## `grtyp` Y vs L

`grids.wms_tile` defaults to `grtyp="Y"`: this is a 2D query mesh, not a regular
L source with RPN `ig1..ig4`. `x_axis` / `y_axis` are still set (the mesh is
separable) so L-style `ll_to_xy` works if you pass `grtyp="L"`.

Constructing `Grid(..., grtyp="L")` **without** axes is a lie: `LHandler.ll_to_xy`
needs axes or it falls back to the generic KD path. Stencil **dest** still reads
`dst.lon` / `dst.lat` as query points, so GetMap nearest can work by accident.
Prefer `grids.wms_tile`.

## Longitude wrap

`Grid.__post_init__` maps lon to `[-180, 180)` via
`np.mod(arr + 180, 360) - 180`, so **`+180` becomes `-180`**. `wms_tile` wraps
`x_axis` the same way so L `ll_to_xy` and dest lon agree. A tile with `east=180`
is surprising at the east edge; that is documented wrap behaviour, not a unique
WMS convention.

## Recipe

```python
from aether import Regridder, grids

dst = grids.wms_tile(-100, 40, -60, 60, width=256, height=256)
out = Regridder(ds, dst, method="nearest")(ds)
```

Weight reuse (`reuse_weights=True`) verifies `Grid.fingerprint()` (including
corner samples) so a cache keyed only on dest shape cannot apply the wrong BBOX.
See [flags.md](flags.md). Worked example (GetMap + cache + categorical nearest):
[use-cases/wms-getmap.md](../use-cases/wms-getmap.md).
