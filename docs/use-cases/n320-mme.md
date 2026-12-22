# Use case: N320 to 0.25° lat/lon

Remap an AIFS-style **N320** reduced-Gaussian NetCDF (`i=542080`) to a regular
**0.25°** lat/lon cube, matching earthkit-regrid / MIR linear output, with
aether loading MIR `.npz` weights and Mojo applying them.

Ops script: [`scripts/n320_to_latlon_nc.py`](../../scripts/n320_to_latlon_nc.py).  
Longer dump recipe / stack notes: [guide/n320-aifs-dump.md](../guide/n320-aifs-dump.md),
[guide/reduced-gg.md](../guide/reduced-gg.md).

## Why this path

| Need | Choice |
|------|--------|
| Bit-close to earthkit / MIR | `ReducedGGRegridder.from_mir_matrix` (or `interpolate_n320_to_latlon`) |
| Fast apply, no MIR runtime | Mojo CSR SpMV after one-time `.npz` → Parquet |
| Fallback without inventory | `--native` / `from_inventory` — **not** MIR-identical |

This is an in-memory Dataset remap (87 vars × 42 times fits on a compute node).
Unlike the [GDI zarr case](gdi-remap.md), the public `rg(ds)` API is the
right shape — no shard loop required.

## Minimal API

```python
from aether import interpolate_n320_to_latlon, ReducedGGRegridder
import xarray as xr

matrix_source = ""${AETHER_MATRIX_SOURCE:-}""
ds = xr.open_dataset("before_interp.nc")  # last axis length 542080

# One-shot
out = interpolate_n320_to_latlon(ds, matrix_source=matrix_source)

# Session + Parquet reuse
rg = ReducedGGRegridder.from_mir_matrix(
    matrix_source,
    method="linear",
    filename="n320_mir.parquet",
)
out = rg(ds)
out.to_netcdf("AIFS_latlon025.nc")
```

Native (geometry-built bilinear, weaker parity):

```python
rg = ReducedGGRegridder.from_inventory(
    "N320", method="bilinear", extrap="value", filename="n320_native.parquet"
)
out = rg(ds)
```

## Run

```bash
. r.load.dot "${PIXI_SSM:-}"
cd /path/to/aether

# Defaults assume:
#   out/before_interp.nc
#   out/AIFS_2025033112.nc   # reference for compare
pixi run -e dev python scripts/n320_to_latlon_nc.py

pixi run -e dev python scripts/n320_to_latlon_nc.py --no-compare
pixi run -e dev python scripts/n320_to_latlon_nc.py --compare-only
pixi run -e dev python scripts/n320_to_latlon_nc.py --native
```

| Flag | Default |
|------|---------|
| `--input` | `out/before_interp.nc` |
| `--output` | `out/before_interp_latlon025_mir.nc` |
| `--reference` | `out/AIFS_2025033112.nc` |
| `--matrix-source` | maintainer `…/aifs-single/earthkit-regrid` |
| `--weights` | `out/n320_to_025_mir.parquet` |

## Results (compute-cluster, 2026-08-07)

Branch `feat/reduced-gg-n320`, host compute-cluster. Full cube: **87 vars × 42 times**,
MIR linear matrix, Mojo apply, compare to `AIFS_2025033112.nc` (full field
including poles).

### Timers

| Stage | Time | Detail |
|-------|------|--------|
| open_dataset | 1.11 s | `{time: 42, i: 542080}`, n_vars=87 |
| weights | 7.09 s | path=mir, nnz=2 990 888, reuse=False, backend=`mir_npz` |
| remap/apply | 8.94 s | out `{time: 42, lat: 721, lon: 1440}` |
| to_netcdf | 13.15 s | `out/before_interp_latlon025_mir.nc`, **30.35 GB** |
| open_ref | 1.28 s | same lat/lon shape, 87 vars |
| compare | 74.36 s | all 87 vars |
| **TOTAL** | **105.99 s** (~1m46s compute + compare) | wall ~2m17s including pixi |

Remap-only (open + weights + apply + write) is ~**30 s**; compare of the 30 GB
pair dominates the rest.

### Validity vs earthkit / MIR

| Check | Result |
|-------|--------|
| Grid | `(time, lat=721, lon=1440)`, lon `0…359.75`, lat `−90…90` |
| Path | MIR precomputed weights + Mojo CSR |
| Worst `max\|Δ\|` | **`z_50` = 0.0316773** (rmse 0.00706688) |
| Typical | `2t` max\|Δ\| ~5e-5; winds ~1e-6; `q_*` ~1e-9…1e-12 |
| Poles | Finite (MIR fills ±90°) |
| `z` / `lsm` | ~4.76% finite in **both** files (2/42 times) — product sparsity |

Differences are float32-input / float64-dump round-trip class, not the
Kelvin-scale gaps from native bilinear. Treat MIR-matrix apply as
**earthkit-equivalent** for this grid pair.

### Compare table (87 vars)

```text
var                   rmse        max|Δ|       mean|Δ|   finite%      max|ref|
10u            1.95029e-07   3.03246e-06   1.22481e-07   100.00%       26.3303
10v            1.69285e-07   2.73982e-06   1.04359e-07   100.00%       30.6191
2t             1.10001e-05   5.39337e-05   8.84305e-06   100.00%       317.417
2d             1.08433e-05   5.32743e-05   8.71223e-06   100.00%       301.244
z              0.000329097    0.00607884   0.000107786     4.76%       58570.5
msl             0.00354332     0.0151684    0.00285718   100.00%        106019
lsm            1.12483e-08   1.20132e-07   3.04259e-09     4.76%             1
sp              0.00344616     0.0154173    0.00277011   100.00%        104387
z_50            0.00706688     0.0316773    0.00569848   100.00%        204512
z_100           0.00624631     0.0277682    0.00507098   100.00%        163818
z_150           0.00514237     0.0249621    0.00412673   100.00%        140846
z_200           0.00376942     0.0166455    0.00303523   100.00%        123198
z_250           0.00354515     0.0158286    0.00285768   100.00%        108532
z_300           0.00333094      0.014627    0.00269211   100.00%       95918.1
z_400           0.00275259     0.0130698    0.00221092   100.00%       75190.9
z_500           0.00182579    0.00816034    0.00147081   100.00%       58380.5
z_600           0.00158419    0.00699457    0.00128436   100.00%       44109.6
z_700          0.000941483    0.00428198   0.000757919   100.00%       31893.1
z_850          0.000459722      0.002109   0.000370052   100.00%       16767.3
z_925          0.000244308    0.00163082   0.000193325   100.00%       10143.6
z_1000         4.90998e-05   0.000668174   3.52147e-05   100.00%       5149.33
t_50           7.19118e-06   3.19954e-05   5.79373e-06   100.00%       238.635
t_100          7.13865e-06    3.1916e-05   5.75235e-06   100.00%       238.339
t_150          7.21466e-06   3.31554e-05   5.81109e-06   100.00%       237.797
t_200          7.27621e-06   3.19515e-05   5.86226e-06   100.00%       238.635
t_250          7.35854e-06   3.22038e-05   5.92612e-06   100.00%       239.509
t_300          7.43227e-06   3.23633e-05   5.98574e-06   100.00%       248.387
t_400          8.36118e-06   4.43421e-05    6.6723e-06   100.00%       264.162
t_500          9.44291e-06    4.6932e-05   7.53329e-06   100.00%       275.345
t_600          1.00794e-05   4.81853e-05   8.07768e-06   100.00%       285.672
t_700          1.04968e-05    4.9451e-05    8.4384e-06   100.00%       292.582
t_850          1.09387e-05   5.31392e-05    8.8241e-06   100.00%       307.765
t_925          1.10323e-05   5.19716e-05   8.90014e-06   100.00%       313.629
t_1000          1.1124e-05    5.2615e-05   8.96846e-06   100.00%       318.242
q_50            1.0471e-13   5.58463e-13   8.42714e-14   100.00%   3.85278e-06
q_100          9.72162e-14   7.04843e-13   7.80191e-14   100.00%   5.71949e-06
q_150          2.21307e-13   3.16531e-12   1.46457e-13   100.00%   4.73737e-05
q_200          1.09885e-12   1.39941e-11   5.82846e-13   100.00%     0.0001351
q_250          3.29097e-12   5.25231e-11   1.68341e-12   100.00%   0.000466069
q_300          7.22915e-12   1.31286e-10    3.7511e-12   100.00%    0.00120032
q_400          2.32215e-11    3.8636e-10   1.21302e-11   100.00%    0.00363785
q_500          5.17356e-11   7.71242e-10   2.69066e-11   100.00%    0.00702974
q_600          8.67558e-11   1.03239e-09   4.72396e-11   100.00%    0.00987572
q_700          1.32659e-10   1.54684e-09   7.35118e-11   100.00%     0.0128136
q_850          2.28888e-10   2.17234e-09   1.37023e-10   100.00%     0.0177045
q_925          2.94801e-10    2.6882e-09   1.77618e-10   100.00%     0.0209573
q_1000         3.61741e-10   3.16789e-09   2.14708e-10   100.00%      0.024234
u_50           3.59476e-07   4.95531e-06   2.29666e-07   100.00%       37.3256
u_100          5.47665e-07   7.02953e-06   3.53691e-07   100.00%       55.7949
u_150          7.36838e-07   9.76079e-06   4.67568e-07   100.00%       73.7703
u_200          8.09604e-07   1.15132e-05   5.03069e-07   100.00%       95.3498
u_250          8.06296e-07   1.18384e-05   4.96469e-07   100.00%       108.016
u_300          7.58933e-07   1.31369e-05    4.6506e-07   100.00%        104.19
u_400            6.198e-07   1.19393e-05   3.77955e-07   100.00%        90.882
u_500          5.04287e-07   9.03207e-06   3.07405e-07   100.00%       75.8012
u_600          4.15478e-07   6.89923e-06   2.52895e-07   100.00%       61.8853
u_700          3.49477e-07   5.95163e-06   2.12953e-07   100.00%       49.4293
u_850          2.90682e-07   5.30037e-06   1.76227e-07   100.00%       43.8059
u_925          2.78915e-07   4.77236e-06   1.69548e-07   100.00%       40.0976
u_1000         2.17184e-07    3.1907e-06    1.3521e-07   100.00%       26.6805
v_50           1.86594e-07   3.03118e-06   1.12404e-07   100.00%       29.1281
v_100          2.73108e-07   5.72675e-06   1.74324e-07   100.00%       43.5403
v_150          3.62968e-07   5.98571e-06   2.28863e-07   100.00%       49.4683
v_200          4.58533e-07   7.68746e-06   2.73751e-07   100.00%       66.9874
v_250          5.23041e-07   1.19042e-05   2.98374e-07   100.00%       83.3512
v_300          5.29752e-07   1.03206e-05   2.98913e-07   100.00%       78.5915
v_400          4.50076e-07    8.2758e-06   2.52519e-07   100.00%       70.8956
v_500          3.61089e-07   6.67328e-06   2.03112e-07   100.00%       64.9753
v_600          2.96054e-07   5.92561e-06   1.69184e-07   100.00%       49.3978
v_700          2.53822e-07   4.81394e-06   1.47184e-07   100.00%       44.0738
v_850           2.2514e-07   5.17816e-06   1.31125e-07   100.00%       45.7204
v_925           2.3153e-07   4.22095e-06   1.35649e-07   100.00%       38.7716
v_1000         1.88357e-07   2.79536e-06   1.14537e-07   100.00%       30.6192
w_50            1.6641e-10   1.25339e-08   9.50027e-11   100.00%      0.204377
w_100          5.03249e-10   7.29072e-08   2.51599e-10   100.00%       1.13995
w_150          1.03844e-09   1.27154e-07   5.02134e-10   100.00%       2.64051
w_200          1.85261e-09   2.37351e-07   8.91479e-10   100.00%       4.59517
w_250          2.85581e-09   4.06692e-07   1.45794e-09   100.00%       7.83118
w_300          3.43132e-09   6.92369e-07   1.66452e-09   100.00%       8.78753
w_400          4.80753e-09   6.66993e-07   2.27776e-09   100.00%       9.46989
w_500          6.14558e-09   7.77721e-07   3.10526e-09   100.00%       9.13457
w_600          5.98253e-09   7.80587e-07   2.68526e-09   100.00%       10.1479
w_700          6.62349e-09   8.15483e-07   3.30592e-09   100.00%       11.1741
w_850           7.0827e-09   7.20422e-07   3.15365e-09   100.00%       11.7311
w_925          6.66863e-09   7.51436e-07   2.88568e-09   100.00%       10.9285
w_1000         5.49144e-09   7.35037e-07   1.71869e-09   100.00%       10.9285
tcw            9.16884e-07   9.35788e-06   5.50158e-07   100.00%       91.7962
```

## Contrast with GDI / ERA5 use case

| | N320 → 0.25° (this) | ERA5 zarr → 1° ([gdi-remap.md](gdi-remap.md)) |
|--|---------------------|------------------------------------------------------|
| Source | Reduced GG NetCDF | Regular lat/lon zarr |
| API fit | `rg(ds)` / one-shot helper | Shard + spawn; low-level `apply_weights` |
| Weights | MIR `.npz` import | aether conservative build |
| Bottleneck | NetCDF write + compare | Zarr read / I/O under pool |
| Parity target | earthkit MIR | GDI / xESMF-shaped pipeline |

## Related

- [guide/reduced-gg.md](../guide/reduced-gg.md)
- [guide/n320-aifs-dump.md](../guide/n320-aifs-dump.md)
- [use-cases/gdi-remap.md](gdi-remap.md)
