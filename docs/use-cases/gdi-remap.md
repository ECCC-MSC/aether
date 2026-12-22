# Use case: ERA5 zarr remapping

Remap a large ERA5-style zarr (0.25° → coarser lat/lon) the way the
**Generalized Dataset Interpolator (GDI)** does — init target zarr, classify
scalar / categorical / UV, shard-wise apply+write — but build and apply
weights with **aether** instead of xESMF.

Reference harness: [`scripts/bench_gdi_aether.py`](../../scripts/bench_gdi_aether.py).

## What aether owns vs what GDI owns

| Layer | Owner | Notes |
|-------|--------|-------|
| Source/dest grids + weights | **aether** | `grids.latlon`, `Regridder(..., method="conservative")`, Parquet reuse |
| Scalar SpMV apply | **aether** | Prefer `rg(da)` / `rg(ds)`; bench uses `aether.build.apply_weights` for plane-level control |
| Target zarr skeleton (shards, codecs, LQ) | GDI / user | `init_target` — not an aether API |
| Shard plan + spawn process pool | GDI / user | Mojo + xarray need **spawn**, not fork |
| NaN renormalization (conservative) | user today | Double-apply valid mask; not a `Regridder` flag yet |
| Geographic EN UV (Cartesian) | user today | GDI-style; distinct from `Regridder.apply_uv` (mesh orientation) |
| Categorical majority | user today | One-hot + conservative; docs otherwise suggest `nearest` |

The aether surface used by this pipeline is small. Most of the bench is product
plumbing (I/O, sharding, classification, timing).

## Happy path (in-memory)

When the cube fits in memory, the documented API is enough:

```python
from aether import Regridder, grids
import xarray as xr

source = xr.open_zarr(src_path, chunks=None, consolidated=False)
dst = grids.latlon(lon=output_lon, lat=output_lat)  # or grids.global_latlon(...)

rg = Regridder(
    source,
    dst,
    method="conservative",
    filename="weights.parquet",
    extrap="undef",
    input_dims=("latitude", "longitude"),
)
out = rg(source)
out.to_zarr(tgt_path)
```

## Out-of-core GDI shape (what the bench does)

For ERA5-scale zarrs you cannot call `rg(source)` on the full Dataset. Pattern:

```python
from aether import Regridder, grids
from aether.build import apply_weights

src_g = grids.latlon(lon=source.longitude.values, lat=source.latitude.values)
dst_g = grids.latlon(lon=dst_lon, lat=dst_lat)

rg = Regridder(
    src_g,
    dst_g,
    method="conservative",
    filename=f"{tgt_path}.weights.parquet",
    reuse_weights=reuse,
    extrap="undef",
    input_dims=("latitude", "longitude"),
)
weights, out_shape = rg.weights, dst_g.shape

# Per shard plane (workers share Parquet via reuse_weights=True):
out = apply_weights(field, weights, out_shape=out_shape, extrap_value=np.nan)
```

Workers must:

1. Use `multiprocessing` **spawn** (fork deadlocks with Mojo/xarray).
2. Cap BLAS / KD threads per child (`AETHER_KD_WORKERS=1`, `OMP_NUM_THREADS=1`).
3. Warm CSR / touched caches once per process after loading weights.

GDI extras still live outside aether (illustrative):

```python
def remap_scalar(a):
    """Conservative with NaN renorm (GDI behaviour)."""
    if np.any(np.isnan(a)):
        v = apply_weights((~np.isnan(a)).astype(np.float32), weights, out_shape, extrap_value=0.0)
        f = apply_weights(np.nan_to_num(a), weights, out_shape, extrap_value=0.0)
        out = f / v
        out[v <= 0] = np.nan
        return out
    return apply_weights(a, weights, out_shape)

# UV: geographic EN via 3D Cartesian (not rg.apply_uv)
# Categorical: one-hot planes → argmax
# Then: open zarr shard → remap → write shard
```

## API gaps this use case surfaces

1. **Shard-friendly apply** — documented first-class path for “weights once → many ndarray planes / zarr shards” (today: reach into `apply_weights`).
2. **NaN-aware conservative** — e.g. `skipna` / renorm so GDI’s double pass isn’t user code.
3. **Geographic UV frame** — alongside mesh-local `apply_uv`.
4. **Categorical policy** — nearest vs conservative majority as a flag.
5. **GDI-compatible dest axes** — pole inclusion / resolution convention (`build_output_axes` in the bench).

None of these require a more verbose `Regridder` ctor; they need higher-level
product helpers around the existing remapper.

## Run the bench

```bash
. r.load.dot "${PIXI_SSM:-}"
cd /path/to/aether

# Needs zarr + layerquantizer for ERA5 LQ codecs
pixi run -e dev python scripts/bench_gdi_aether.py \
    --source "" \
    --target "$PWD/out/era5_1deg_bench.zarr" \
    --resolution 1.0 \
    --start-date 2020-01-01 \
    --end-date 2020-01-07 \
    --max-procs 32

# Second pass: reuse Parquet weights
pixi run -e dev python scripts/bench_gdi_aether.py \
    ... --reuse-weights

# Smoke without ERA5
pixi run -e dev python scripts/bench_gdi_aether.py --synthetic \
    --resolution 2.0 --workdir /tmp/aether_gdi_bench --force-init
```

## Results (compute-cluster, 2026-08-07)

Host `a-compute-node`. Source ERA5 0.25° zarr → 1.0° target, one week of times,
conservative Mojo weights, 32 spawn workers.

| | |
|--|--|
| Source | `a site-local path` |
| Target | `out/era5_1deg_bench.zarr` |
| Grids | src **721×1440**, dst **181×360** |
| Method | `conservative` (`backend=mojo_conservative`) |
| Shards | 52 (55 scalar / 3 categorical / 3 UV pairs classified) |
| `max_procs` | 32 |
| Mojo | available |

### Stage wall clock

| Stage | Time | % wall |
|-------|------|--------|
| open_source | 0.209 s | 0.4% |
| build_dst_grid | 0.020 s | ~0% |
| init_target | 0.637 s | 1.3% |
| open_target | 0.037 s | 0.1% |
| build_weights | 2.663 s | 5.5% |
| plan_work | 0.203 s | 0.4% |
| time_to_first_shard | 7.005 s | 14.3% (spawn + worker init) |
| apply_write / apply_shards | 45.019 s | ~92% |
| **TOTAL** | **48.925 s** | 100% |

### apply_write detail (CPU-seconds summed across workers)

| Component | CPU-s | % of CPU |
|-----------|-------|----------|
| open_zarr | 0.615 s | 0.5% |
| read | 1m 20.92 s | 68.9% |
| apply | 33.818 s | 28.8% |
| write | 2.159 s | 1.8% |
| sum (CPU-s) | 1m 57.51 s | |
| sum shard walls | 2m 02.64 s | |
| apply_write wall | 45.019 s | |
| parallel efficiency | **2.72×** | (ideal ≤ 32) |

By kind (sum of shard walls): scalar 67.4%, vector 32.6%. Shard wall stats:
n=52, min 0.20 s, median 0.37 s, max **37.46 s** (`u_component_of_wind`), mean 2.36 s.

### Reading the numbers

- **Weight build is cheap** (~2.7 s) for this grid pair; most wall is apply+I/O.
- **Read dominates CPU** (~69% of summed worker time) — LQ/zarr decode, not SpMV.
- **Parallel efficiency ~2.7×** with 32 procs: skewed shard costs (surface fields
  ~0.3 s vs multi-level UV ~37 s) + I/O contention on one node.
- Spawn tax is real: ~7 s to first completed shard.
- Parent report showed `OMP_NUM_THREADS=128` at process level; children set
  `OMP_NUM_THREADS=1` in the worker initializer.

GDI’s published multi-node 0.25°→1° runs were on the order of ~15 min across 3
nodes for a larger date range; this single-node week slice is a different
workload size, but the stage mix (weights cheap, I/O+apply dominate) is the
relevant comparison for aether API design.

## Related

- Public horizontal API: [guide/horizontal.md](../guide/horizontal.md), [skills/aether-api/SKILL.md](../skills/aether-api/SKILL.md)
- Performance defaults: [performance.md](../performance.md)
