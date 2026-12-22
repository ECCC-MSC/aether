<div align="center">
  <img src="aether-logo.png" alt="Aether — interpolate, connect, elevate" width="420"/>
</div>

# aether

Mojo-accelerated **xarray-in / xarray-out** remapping for CMC and CF grids —
horizontal (georef-style) and vertical (Interp1D / vgrid / Visint).

No C or Fortran **runtime** dependencies. Algorithms are reimplemented in Mojo +
NumPy; weights live as **Parquet**. Apply defaults to **Mojo CSR** SpMV
(SciPy fallback). Wheels and conda ship a prebuilt `aether_kernels.so`.

## Why it is fast

Multi-field cubes are where Mojo CSR wins. Single 2-D fields ≈ SciPy; gallery
walls are I/O. Vertical apply is a separate Mojo path (`FindPos` once, then
column / planar interp).

| Workload (a compute node · 2026-08-05) | SciPy / baseline | Mojo | Speedup |
|--------------------------------------|-----------------:|-----:|--------:|
| Synthetic bilinear, **64 fields** f64 | 82.8 ms | **2.23 ms** | **~37×** |
| Workload **160 fields** f32 | 108.7 ms | **4.1 ms** | **~26×** |
| Live GEPS horizontal, 128 fields f32 | 58.7 ms | **10.9 ms** | **5.4×** |
| Live GEPS horizontal, 36 levels | 37.9 ms | **2.1 ms** | **18×** |
| Live GEPS chain Z→L then PRES→PRES | — | **H ~4–5 ms · V ~1.7 ms** | warm apply |

Ops preview — GEPS Z→L, 128 panels in **~80 s** wall; each remap apply lands in
**~3 ms** (`scripts/geps_regrid_gallery.py`). Polar stereo N dest: 48 panels in
**~27 s**. Full scoreboard: [docs/performance.md](docs/performance.md).

## Install

Developer checkout:

```bash
# Optional: copy site.local.yaml.example to site.local.yaml and set pixi_ssm.
#   . scripts/site_env.sh && . r.load.dot "$PIXI_SSM"
pixi install && pixi install -e dev
pixi run test-synthetic
```

Consumer install, once a build is published:

```bash
pixi add -c conda-forge -c https://conda.modular.com/max-nightly aether
```

An institutional conda channel, operational suite root, or georef fixtures belong in gitignored `site.local.yaml` (see `site.local.yaml.example`). The common jobs below use `/path/to/file.std` until you set `ops_suites_root`.

More paths (editable `.so`, conda publish): [docs/guide/install.md](docs/guide/install.md).

## Major features

- **Horizontal stencil** — nearest / bilinear / cubic (+ sub*); Mojo build above large `n_dst`
- **Conservative** — real spherical overlap on rectilinear L/A/B
- **CMC grids** — L/A/B/G/E/Z/#/N/S/T/!/Y/U (Yin-Yang stitch)
- **Weight reuse** — Parquet round-trip
- **Vertical** — `to_pressure` / `VerticalRemapper` (xarray); Visint + ZRef + kernels underneath
- **CLIs** — `aether-regrid`, `aether-gallery`, `aether-maps`, `aether-coverage`

Parity vs georef / librmn / ezscint / ezinterpv / vgrid:
[docs/parity/feature-matrix.md](docs/parity/feature-matrix.md).
Where those trees come from: [docs/INSPIRATION.md](docs/INSPIRATION.md).

## How do I — horizontal

Assume `ds` is already an `xarray.Dataset` with lon/lat (or RPN grid attrs).

**Put my fields on a regular global lat/lon grid**

```python
from aether import Regridder, grids

dst = grids.global_latlon(lon_min=-180, lon_max=180, dlon=1.0, dlat=1.0)
rg = Regridder(ds, dst, method="bilinear")
out = rg(ds)  # same vars / time / levels; new lat/lon
```

**Sample a field onto a WMS GetMap tile (lon/lat, EPSG:4326)**

```python
from aether import Regridder, grids

dst = grids.wms_tile(-100, 40, -60, 60, width=256, height=256)
# sample="origin" (default) matches SPI/Tcl GetMap: i/width NW pixel corner
# sample="endpoints" is inclusive linspace (bbox corners); not SPI
# sample="centers" is OGC WMS pixel centres
out = Regridder(ds, dst, method="nearest")(ds)
```

Details: [docs/guide/wms.md](docs/guide/wms.md).

**Save remapping coefficients (Parquet) and reuse them later**

Weights depend only on **source/dest geometry + method**, not on field values.
Build once, persist to Parquet, skip rebuild on later forecasts / variables.

```python
from aether import Regridder, grids

dst = grids.global_latlon(dlon=0.25, dlat=0.25)

# First run — build and write
rg = Regridder(ds, dst, method="bilinear", filename="weights.parquet")
out = rg(ds)  # also writes weights.parquet

# Later run / next forecast — same grids + method
rg = Regridder(
    ds, dst, method="bilinear",
    filename="weights.parquet",
    reuse_weights=True,  # load Parquet; do not rebuild
)
out = rg(ds)  # apply only (ms-scale when Mojo CSR is warm)
```

**Benefit:** weight **build** can be tens of ms to seconds (large dest, Yin–Yang);
**apply** is the cheap part. Reuse pays off whenever you remap many times on the
same grid pair. Vertical remap has no Parquet path — only horizontal weights
are saved.

**Stitch Yin–Yang (U) onto one target**

```python
from aether import Regridder, grids

dst = grids.global_latlon(dlon=0.25, dlat=0.25)
rg = Regridder.from_yin_yang(ds_yin, ds_yang, dst, method="bilinear")
out = rg(ds_yin)
```

```bash
aether-regrid input.nc -o out.nc -m bilinear --weights w.parquet --reuse-weights
```

**ECMWF N320 (reduced Gaussian) → 0.25° lat/lon**

```python
from aether import interpolate_n320_to_latlon

# MIR-identical when matrix_source is an earthkit-regrid inventory
out = interpolate_n320_to_latlon(
    ds,
    matrix_source=""${AETHER_MATRIX_SOURCE:-}"",
)
```

Details: [docs/guide/reduced-gg.md](docs/guide/reduced-gg.md).

## How do I — vertical

Assume `ds` already has a vertical axis (pressure, or hybrid/sigma + surface pressure).

**Remap to standard isobaric levels (pressure → pressure)**

```python
from aether import to_pressure

out = to_pressure(ds, [1000, 850, 700, 500, 250, 100])  # hPa
```

**Hybrid / sigma → pressure (needs surface pressure)**

```python
from aether import to_pressure

out = to_pressure(ds, [850, 500, 250], surface="P0")
```

**Horizontal then vertical (e.g. GEPS Z → L, then standard PRES)**

```python
from aether import Regridder, grids, to_pressure

dst = grids.global_latlon(dlon=1.0, dlat=1.0)
h = Regridder(ds, dst, method="bilinear")(ds)
out = to_pressure(h, [1000, 850, 700, 500, 250, 100])
```

Env knobs (`AETHER_APPLY_BACKEND`, `AETHER_BUILD_BACKEND`, …):
[docs/guide/flags.md](docs/guide/flags.md).
Walkthrough: [docs/guide/usage.md](docs/guide/usage.md).

## Docs

| Doc | Start here if you want… |
|-----|-------------------------|
| [docs/README.md](docs/README.md) | Full reading map |
| [docs/guide/usage.md](docs/guide/usage.md) | API + CLI recipes |
| [docs/guide/flags.md](docs/guide/flags.md) | Every `AETHER_*` flag |
| [docs/guide/wms.md](docs/guide/wms.md) | WMS GetMap dest (`grids.wms_tile`) |
| [docs/architecture/overview.md](docs/architecture/overview.md) | Data/compute flow + decision trees |
| [docs/architecture/code-map.md](docs/architecture/code-map.md) | Modules & dependencies |
| [docs/parity/feature-matrix.md](docs/parity/feature-matrix.md) | Grtyp × method × library claims |
| [docs/guide/gotchas.md](docs/guide/gotchas.md) | Pitfalls before you ship |
| [docs/performance.md](docs/performance.md) | Speed scoreboard |
| [docs/validation.md](docs/validation.md) | Fidelity hub |

## License

LGPL-3.0-or-later. See [LICENSE](LICENSE). Algorithmic inspiration from georef
(Crown copyright, BSD-style) is documented in `inspiration/georef/LICENSE` when
that tree is present. Issues: the project repository.

Mojo and MAX (Modular) are proprietary runtimes; their terms are separate from
this package license. Building or running Mojo kernels requires a
Modular-compatible install (for example the max-nightly conda channel).

