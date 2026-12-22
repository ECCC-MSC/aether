# N320 → 0.25° lat/lon with aether (AIFS dump)

How to remap an AIFS `before_interp.nc` (N320, flat `i=542080`) to the same
0.25° lat/lon NetCDF her suite writes with earthkit-regrid, using **aether + Mojo**.

## Validity (vs earthkit / MIR)

On the live case `out/before_interp.nc` → compare to `out/AIFS_2025033112.nc`
(42 times × 87 vars, full field including poles):

| Check | Result |
|-------|--------|
| Grid | `(time, lat=721, lon=1440)`, lon `0…359.75`, lat `−90…90` |
| Path | MIR precomputed weights + Mojo CSR SpMV |
| Worst `max\|Δ\|` | `z_50` ≈ **0.032** (rmse ≈ 0.007) |
| Typical atmos fields | `2t` max\|Δ\| ≈ **5e-5**; winds ≈ **1e-6**; `q_*` ≈ **1e-9…1e-12** |
| Poles | Finite (MIR fills ±90°) |
| `z` / `lsm` | Only ~4.76% finite in **both** files (2/42 times) — product sparsity, not a remapper bug |

Differences are **float32-input / float64-dump round-trip** class, not the
Kelvin-scale gaps from native bilinear. Treat MIR-matrix apply as
**earthkit-equivalent** for this grid pair.

Native RG bilinear (`--native`) is a fallback when no `.npz` inventory exists;
it is **not** MIR-identical.

## Tech stack

```text
before_interp.nc          N320 fields (float32, dim i=542080)
        │
        ▼
earthkit-regrid inventory   index.json + mir_16_linear/*.npz
        │                   (MIR linear weights, N320 → 0.25°)
        ▼
aether.mir_matrix           load_npz → Weights (COO/CSR)
        │
        ▼
Mojo apply_weights_csr      multi-field SpMV (SciPy CSR fallback)
        │
        ▼
lat flip N→S → S→N          match AIFS / final lon 0…360 layout
        │
        ▼
NetCDF float64 dump         same shape as AIFS_YYYYMMDDHH.nc
```

| Piece | Role |
|-------|------|
| **MIR `.npz`** | Interpolation coefficients (same as `earthkit.regrid.interpolate`) |
| **aether** | Load matrix, batch all vars/times, write xarray |
| **Mojo CSR** | Fast apply (`aether_kernels`); no MIR runtime at apply time |
| **xarray / netCDF4** | I/O |

Default matrix inventory (ops assets):

``matrix_source` in site.local.yaml`

## Dump the file

From the aether repo (pixi + compute node recommended for the full cube):

```bash
. r.load.dot "${PIXI_SSM:-}"
cd /path/to/aether

# Put inputs in out/ (or pass --input / --reference)
#   out/before_interp.nc
#   out/AIFS_*.nc          # optional, for --compare

pixi run -e dev python scripts/n320_to_latlon_nc.py
```

Defaults:

| Flag | Default |
|------|---------|
| `--input` | `out/before_interp.nc` |
| `--output` | `out/before_interp_latlon025_mir.nc` |
| `--reference` | `out/AIFS_2025033112.nc` |
| `--matrix-source` | maintainer `…/aifs-single/earthkit-regrid` |
| `--weights` | `out/n320_to_025_mir.parquet` (optional cache) |

Useful variants:

```bash
# Remap only (no compare)
pixi run -e dev python scripts/n320_to_latlon_nc.py --no-compare

# Compare an existing dump to AIFS
pixi run -e dev python scripts/n320_to_latlon_nc.py --compare-only

# Native bilinear (no MIR matrix; weaker parity)
pixi run -e dev python scripts/n320_to_latlon_nc.py --native
```

Example wall time on a compute cluster (full 87×42 cube): open ~1 s, load MIR weights ~7 s,
apply ~9 s, `to_netcdf` ~13 s, compare ~74 s → **~2 min** end-to-end with compare.

## Python API (same path)

```python
from aether import interpolate_n320_to_latlon, ReducedGGRegridder
import xarray as xr

matrix_source = ""${AETHER_MATRIX_SOURCE:-}""
ds = xr.open_dataset("before_interp.nc")

out = interpolate_n320_to_latlon(ds, matrix_source=matrix_source)
# or session + Parquet reuse:
rg = ReducedGGRegridder.from_mir_matrix(
    matrix_source, method="linear", filename="n320_mir.parquet"
)
out = rg(ds)
out.to_netcdf("AIFS_latlon025.nc")
```

More detail: [reduced-gg.md](reduced-gg.md).
