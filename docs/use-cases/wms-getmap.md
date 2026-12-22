# Use case: WMS GetMap pixels (SPI / CMCDataServer)

Remap an FST (or xarray) field onto a **GetMap tile**: a `(height, width)`
lon/lat mesh in EPSG:4326 for one BBOX. This is the aether side of a FastAPI
drop-in for SPI/Tcl CMCDataServer (`cmc-data-server` `remap_to_pixels`).

Geometry notes: [guide/wms.md](../guide/wms.md). Weight reuse:
[guide/flags.md](../guide/flags.md).

## What aether owns vs the WMS server

| Layer | Owner | Notes |
|-------|--------|-------|
| Dest mesh (SPI origin / OGC centres) | **aether** | `grids.wms_tile` |
| Nearest / bilinear stencil + apply | **aether** | `Regridder(..., method="nearest")` |
| Parquet weights + geometry check | **aether** | `reuse_weights=True` compares `Grid.fingerprint()` |
| Colormap / `IntervalMap` / PNG | WMS server | `HALPRECIPACCUMNINJO`, nodata white, compositing |
| GetMap query parse (BBOX, WIDTH, HEIGHT, TIME) | WMS server | |

SPI PNG class-disagreement on CAPA 2.5 km was ~18% when the dest used inclusive
linspace (`endpoints`) or OGC centres; the SPI dest is `i/width` origin.
aether’s oracle is ezscint `gdllsval` / georef at the **same dest lon/lat**.
Match SPI sampling first; do not retune nearest to chase a palette.

## Happy path

Default sampling matches SPI/Tcl GetMap/GFI: pixel `(i, j)` at the northwest
corner of that pixel (`lon = west + i/width * Δlon`), image row 0 = north.
Last sample is at `east - dx`, `south + dy` — not the opposite bbox corner.

```python
from pathlib import Path

from aether import Regridder, grids
from aether.errors import WeightError

# ds: xarray Dataset/DataArray with lon/lat (boreal-io open_fst is fine)
west, south, east, north = -100.0, 40.0, -60.0, 60.0
width, height = 256, 256

dst = grids.wms_tile(
    west, south, east, north, width, height,
    sample="origin",  # SPI/Tcl i/width (default)
    row0="north",     # PNG / WMS (default)
)

cache = Path("getmap_weights.parquet")
try:
    rg = Regridder(
        ds,
        dst,
        method="nearest",   # categorical / classed fields
        filename=cache,
        reuse_weights=cache.is_file(),
        extrap="undef",
    )
except WeightError:
    # Parquet was built for a different src/dst (BBOX, mesh, method, …).
    cache.unlink(missing_ok=True)
    rg = Regridder(
        ds, dst, method="nearest", filename=cache, extrap="undef"
    )

out = rg(ds)  # same vars; last two dims are (height, width)
# WMS server colorizes `out` — that is not aether.
```

Do **not** construct `Grid(lon=lon2d, lat=lat2d, grtyp="L")` without axes.
That path can still sample dest lon/lat as query points, but `grtyp="L"` is
wrong and dest-as-source later is wrong. `grids.wms_tile` sets `grtyp="Y"` and
keeps `x_axis`/`y_axis` consistent with wrapped lon.

## SPI origin vs endpoints vs OGC centres

| `sample` | Pixel locations | When |
|----------|-----------------|------|
| `"origin"` (default; alias `"spi"`) | `west + i/width * Δlon`, NW corner | CMC SPI GetMap replacement |
| `"endpoints"` | `linspace(west, east, width)` including corners | inclusive edge mesh (**not** SPI) |
| `"centers"` | `west + (i + 0.5) * dx` | Strict OGC pixel centres |

On CAPA 2.5 km, `endpoints` and `centers` both sit ~18% vs live SPI PNG
(channel-sum>30). Use `origin` for a SPI replacement.

```python
ogc = grids.wms_tile(west, south, east, north, width, height, sample="centers")
```

## Weight cache (do not key only on dest shape)

Tiles often share `256×256` and similar lon/lat min/max while **corners differ**
(origin vs endpoints vs centres, or a shifted BBOX). aether stores `meta["src"]` /
`meta["dst"]` from `Grid.fingerprint()` (shape, range, **four corner samples**)
and **refuses** reuse when they do not match — even if your filename hash was
shape-only.

| Caller habit | What happens |
|--------------|----------------|
| `reuse_weights=path.exists()` + sloppy filename | `WeightError` if geometry/method mismatch; delete and rebuild |
| Same `dst` object / same `wms_tile(...)` args | Reuse applies (ms-scale when CSR is warm) |
| Old Parquet without fingerprints | `WeightError` unless `AETHER_REUSE_TRUST_LEGACY=1` |

Recommended filename key (server-side): source fingerprint + dest fingerprint
+ method + extrap — or let aether raise and rebuild.

## Methods

| Field | `method` |
|-------|----------|
| Classed / categorical (NINJO precip bins, weather type) | `nearest` |
| Smooth continuous | `bilinear` / `linear` |

Nearest is containing-cell in **source index space** (`src.ll_to_xy(dst.lon,
dst.lat)` then round), not a lon/lat KD-tree of cell centres.

## Checks that belong in aether CI

| Suite | What it proves |
|-------|----------------|
| `pixi run test-synthetic` | H0: WMS dest + categorical nearest vs containing-cell; `wms_tile`; mismatched Parquet raises |
| `pixi run test-ezscint` | H3: categorical WMS dest vs `gdllsval` (≤0.5% disagree; target 0) |
| `tests/horizontal/test_wms_capa_live.py` | Optional live CAPA 2.5 km; skips if the snapshot tree is missing |

If H3 already matches ezscint at the same dest points, leftover SPI PNG error
is colormap / nodata / sampling in the server.

## Consumer sketch (`cmc-data-server`)

Replace:

```python
dst = Grid(lon=lon2d, lat=lat2d, grtyp="L")
```

with `grids.wms_tile(west, south, east, north, width, height)` after parsing
BBOX (SPI `i/width` origin). Catch `WeightError` on reuse,
unlink the parquet, rebuild.
