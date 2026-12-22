# Reduced Gaussian → lat/lon

For ECMWF **classic** (`N320`) / **octahedral** (`O96`) reduced Gaussian
sources. Two remapping paths:

| Path | When | Numerics |
|------|------|----------|
| **MIR** | `matrix_source=` points at an earthkit-regrid inventory | Same as `earthkit.regrid` / MIR `.npz` |
| **Native** | no inventory | Aether bilinear/nearest from Gaussian + `pl` |

Apply always uses Mojo CSR SpMV (SciPy fallback).

Classic `pl` half-tables for N16 / N48 / N320 are embedded from ECMWF Atlas
(`classic_gaussian`, Apache-2.0). Octahedral `pl` uses `20 + 4*j`.

## Colleague drop-in (N320 → 0.25°, MIR parity)

```python
from aether import interpolate_n320_to_latlon

matrix_source = ""${AETHER_MATRIX_SOURCE:-}""
# ds last axis length 542080
out = interpolate_n320_to_latlon(ds, matrix_source=matrix_source)
```

Or session API:

```python
from aether import ReducedGGRegridder

rg = ReducedGGRegridder.from_mir_matrix(
    ""${AETHER_MATRIX_SOURCE:-}"",
    method="linear",
    filename="n320_mir.parquet",
)
out = rg(ds)
```

## Native weights (no MIR matrix)

```python
from aether import ReducedGGRegridder, grids

rg = ReducedGGRegridder.from_inventory(
    "N320",
    method="bilinear",
    extrap="value",  # fill ±90 poles
    filename="n320_native.parquet",
)
out = rg(ds)

src = grids.reduced_gaussian("N320")
```

## Ops script

See **[n320-aifs-dump.md](n320-aifs-dump.md)** for the full dump recipe, MIR
validity numbers, and tech stack.

```bash
pixi run -e dev python scripts/n320_to_latlon_nc.py
# defaults: MIR matrix from maintainer assets, compare to out/AIFS_*.nc

pixi run -e dev python scripts/n320_to_latlon_nc.py --native   # geometry build
pixi run -e dev python scripts/n320_to_latlon_nc.py --compare-only
```

## Note

Native bilinear is **not** bit-identical to MIR. Use `matrix_source=` /
`from_mir_matrix` when matching earthkit outputs matters.
