# Usage

Scannable recipes. How remapping works:

- Horizontal (weights, methods, apply): [horizontal.md](horizontal.md)
- Vertical (kernels, Visint session, ZRef): [vertical.md](vertical.md)

## Horizontal remap (`Regridder`)

```python
from aether import Regridder, grids
import xarray as xr

ds = xr.open_dataset("field.nc")
dst = grids.global_latlon(lon_min=-180, lon_max=180, dlon=0.25, dlat=0.25)
rg = Regridder(ds, dst, method="bilinear", filename="weights.parquet")
out = rg(ds)  # Dataset on lon ∈ [-180, 180]
```

### Save / reuse weights (Parquet)

Horizontal weights are sparse coefficients (COO → CSR on apply). They depend
only on **src/dst geometry + method**, not on TT/HU/… values — so one Parquet
file serves every forecast that shares that grid pair.

```python
# Save: build once and write (filename alone is enough)
rg = Regridder(ds, dst, method="bilinear", filename="weights.parquet")
out = rg(ds)

# Reuse: load instead of rebuilding (file must already exist)
rg = Regridder(
    ds, dst, method="bilinear",
    filename="weights.parquet",
    reuse_weights=True,
)
out = rg(ds)
```

**Benefit:** skip stencil/conservative **build** (often the expensive step —
large `n_dst`, Yin–Yang → dense L, etc.) and pay only **apply** each time.
`reuse_weights=True` without a readable `filename` raises.

Vertical remapping (`to_pressure` / `VerticalRemapper`) does **not** persist
coefficients to Parquet; only horizontal `Regridder` weights do.

### Yin–Yang (U)

```python
rg = Regridder.from_yin_yang(ds_yin, ds_yang, dst, method="bilinear")
# Ctor stacks yin+yang geometry into U; apply the stacked cube (not a single panel).
field_u = np.concatenate([field_yin, field_yang], axis=0)
out = rg(field_u)
# rg(ds_yin) alone raises MethodError — panel shape ≠ stacked grid_in.
```

### Common kwargs

| Kwarg | Default | Notes |
|-------|---------|-------|
| `method` | — | `nearest`, `bilinear`/`linear`, `cubic`, `conservative`, … |
| `extrap` | `"undef"` | `undef`, `value`, `abort` |
| `extrap_value` | `nan` | Used when `extrap="value"` |
| `filename` | `None` | Parquet path for weights |
| `reuse_weights` | `False` | Load existing Parquet instead of building |
| `apply_dtype` | auto | Result dtype only (`AETHER_APPLY_DTYPE`); SpMV is float64 (#44) |

Full flag list: [flags.md](flags.md). Method / grid coverage:
[parity/feature-matrix.md](../parity/feature-matrix.md). Deep dive:
[horizontal.md](horizontal.md).

### ECMWF reduced Gaussian (N320 → lat/lon)

MIR-parity (earthkit `.npz` + Mojo) or native weights — see
[reduced-gg.md](reduced-gg.md):

```python
from aether import interpolate_n320_to_latlon, ReducedGGRegridder

# MIR-identical (needs earthkit-regrid inventory on disk)
out = interpolate_n320_to_latlon(ds, matrix_source="/path/to/earthkit-regrid")

# Native bilinear (no matrix)
rg = ReducedGGRegridder.from_inventory("N320", method="bilinear", extrap="value")
```

## CLI (`aether-regrid`)

```bash
aether-regrid input.nc -o out.nc -m bilinear --dlon 0.25 --dlat 0.25 \
  --weights weights.parquet --reuse-weights --extrap undef
```

Other CLIs (dev / ops):

| Command | Role |
|---------|------|
| `aether-gallery` | HTML regrid gallery (`out/regrid_gallery/`) |
| `aether-maps` | Coastline / mesh validation plots |
| `aether-coverage` | Unique-grid coverage matrix |

```bash
pixi run -e dev gallery
pixi run gallery-synth
pixi run -e dev python scripts/geps_regrid_gallery.py --preview --workers 4
```

## Vertical remap (recommended)

xarray in/out — pressure→pressure and hybrid/sigma→pressure:

```python
from aether import VerticalRemapper, levels, to_pressure, vinterp

out = to_pressure(ds, [1000, 850, 700, 500, 250])
out = vinterp(tt, to=levels.pressure_hpa([850, 500]), method="linear", extrap="clamp")

# hybrid/sigma → pressure needs surface pressure
out = to_pressure(ds, [850, 500], surface="P0")

# Tier 2: explicit Axis
from aether import Axis
vr = VerticalRemapper(
    Axis.from_dataarray(ds["TT"]),
    levels.pressure_hpa([850, 500]),
    companions={"p0": ds["P0"]},
)
out = vr(ds[["TT", "HU"]])
```

### Legacy / parity (`aether.vertical`)

Visint / ZRef / kernels for height, surface*, or Fortran-shaped ports:

| API | Role |
|-----|------|
| `find_pos` / `interp_*` | Direct `(n_ij, n_lev)` kernels |
| `VerticalInterpolator` | Visint-shaped session (vcode + P0) |
| `ZRefInterpolator` | Georef-style `LVL_PRES` mb levels |
| `level_cubes` | vcode → P/Z/lnP cubes (was historically named `levels`) |

```python
from aether.vertical import VerticalGrid, VerticalInterpolator, ZRefInterpolator

vi = VerticalInterpolator()
vi.videfset(dst_grid, src_grid, p0_mb)
vi.visetopt("interptype", "linear")
vi.visetopt("extraptype", "clamped")
field = vi.visint(state)  # (n_ij, n_lev)
```

Concepts and options: [vertical.md](vertical.md).
Evidence: [parity/vertical.md](../parity/vertical.md).

## Grid constructors

```python
from aether import Grid, grids

g = grids.global_latlon(dlon=1.0, dlat=1.0)
g = grids.latlon(lon_min=..., lon_max=..., lat_min=..., lat_max=..., dlon=..., dlat=...)
g = Grid.from_dataset(ds)          # CF / RPN attrs
g = Grid.from_rpn("N", ni, nj, ig1=..., ig2=..., ig3=..., ig4=...)
```

Handlers live under `src/aether/grids/` (L/A/B/G/E/Z/#/N/S/T/!/Y/U).

### Index crop / mosaic (`cut`, `merge_grids`)

Not a remap. `isel` on `y`/`x` leaves parent `ni/nj/ig*`. `cut` rewrites the
RPN subgrid; `merge_grids` is the inverse for adjacent same-projection tiles.

```python
from aether import cut, merge_grids

sub = cut(ds, start=(i0, j0), end=(i1, j1))  # inclusive, 0-based (i, j)
out = merge_grids(left, right)
```

### Point locations (`transform_points`)

Map the same places onto `dst` fractional indices (not field remapping). Pair
order is `(lat, lon)` in / `(j, i)` out; the input container type is preserved.

```python
from aether import transform_points

# list of (lat, lon) → list of (j, i) on dst
ji = transform_points(
    [(45.5019, -73.5674), (43.6511, -79.3470)],
    src, dst,
)

# two 1-d arrays → (j, i) arrays
j, i = transform_points(lats, lons, src, dst)

# fractional (j, i) on src → (j, i) on dst
ji = transform_points([(3.0, 5.0)], src, dst, coords="ij")
```

## Defaults that matter

- **Apply:** Mojo CSR when kernels load; SciPy CSR fallback.
- **Build:** Mojo stencil when `n_dst ≥ 65_536` (else NumPy).
- Override with env vars — see [flags.md](flags.md).

Next: [horizontal.md](horizontal.md) · [vertical.md](vertical.md) ·
[gotchas.md](gotchas.md) · [architecture/overview.md](../architecture/overview.md)
