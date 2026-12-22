#!/usr/bin/env python3
"""Workload-shaped apply bench: time × level × variables.

Mimics the bread-and-butter path: ~80 vertical levels (and optionally several
time steps / variables) remapped with cached weights.

Usage::

    pixi run -e dev python scripts/bench_apply_workload.py
    pixi run -e dev python scripts/bench_apply_workload.py --levels 80 --times 4 --vars 8
    AETHER_APPLY_DTYPE=float32 pixi run -e dev python scripts/bench_apply_workload.py
"""

from __future__ import annotations

import argparse
import os
import platform
import time

import numpy as np

from aether import Regridder, grids
from aether import build as abuild
from aether.vectorized import apply_field_chunk


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--levels", type=int, default=80)
    p.add_argument("--times", type=int, default=2, help="Time steps per variable")
    p.add_argument("--vars", type=int, default=4, help="Independent variables")
    p.add_argument(
        "--grid",
        default="S",
        choices=("S", "L"),
        help="S=1°→0.5°, L=0.5°→0.25°",
    )
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()

    if args.grid == "S":
        src = grids.global_latlon(dlon=1.0, dlat=1.0)
        dst = grids.global_latlon(dlon=0.5, dlat=0.5)
    else:
        src = grids.global_latlon(dlon=0.5, dlat=0.5)
        dst = grids.global_latlon(dlon=0.25, dlat=0.25)

    print(f"host={platform.node()}")
    print(
        f"AETHER_APPLY_DTYPE={os.environ.get('AETHER_APPLY_DTYPE', '')!r}  "
        f"AETHER_APPLY_FIELD_CHUNK={os.environ.get('AETHER_APPLY_FIELD_CHUNK', '')!r}"
    )
    t0 = time.perf_counter()
    w = Regridder(src, dst, method="bilinear", extrap="undef").weights
    print(
        f"weights n_src={w.n_src} n_dst={w.n_dst} nnz={w.nnz}  "
        f"(build {time.perf_counter() - t0:.2f}s)"
    )
    n_fields = args.times * args.levels
    chunk = apply_field_chunk(w.n_dst, n_fields, 4)  # f32 itemsize for report
    chunk64 = apply_field_chunk(w.n_dst, n_fields, 8)
    print(
        f"cube per var: times={args.times} levels={args.levels} → {n_fields} fields; "
        f"vars={args.vars}; field_chunk f64={chunk64} f32={chunk}"
    )

    rng = np.random.default_rng(0)
    # Warm CSR caches
    _ = w.csr(np.float64)
    _ = w.csr(np.float32)
    _ = w.touched()

    def bench(label: str, fn) -> float:
        fn()
        best = float("inf")
        for _ in range(args.repeats):
            t1 = time.perf_counter()
            fn()
            best = min(best, time.perf_counter() - t1)
        print(f"  {label:48s}  {best * 1e3:10.1f} ms")
        return best

    for dt, name in ((np.float64, "f64"), (np.float32, "f32")):
        cubes = [
            rng.standard_normal((args.times, args.levels, src.ny, src.nx)).astype(dt)
            for _ in range(args.vars)
        ]

        def one_var():
            return abuild.apply_weights(
                cubes[0], w, out_shape=dst.shape, dtype=dt
            )

        def all_vars():
            return [
                abuild.apply_weights(c, w, out_shape=dst.shape, dtype=dt)
                for c in cubes
            ]

        # Dataset path (A8): build a tiny Dataset and time rg(ds)
        import xarray as xr

        ds = xr.Dataset(
            {
                f"v{i}": (("time", "level", "y", "x"), cubes[i])
                for i in range(args.vars)
            },
            coords={"lon": (("y", "x"), src.lon), "lat": (("y", "x"), src.lat)},
        )
        rg1 = Regridder(
            src, dst, method="bilinear", extrap="undef", weights=w,
            apply_dtype=dt, var_workers=1,
        )
        rg4 = Regridder(
            src, dst, method="bilinear", extrap="undef", weights=w,
            apply_dtype=dt, var_workers=min(4, args.vars),
        )

        def ds_serial():
            return rg1(ds)

        def ds_parallel():
            return rg4(ds)

        print(f"\n=== dtype={name} ===")
        t_one = bench(f"1 var  ({args.times}×{args.levels} fields)", one_var)
        t_all = bench(f"{args.vars} vars sequential (ndarray)", all_vars)
        bench(f"{args.vars} vars Dataset var_workers=1", ds_serial)
        bench(f"{args.vars} vars Dataset var_workers=4", ds_parallel)
        fields_total = args.vars * n_fields
        print(
            f"  throughput  {fields_total / t_all / 1e3:.1f} kfields/s  "
            f"({args.vars} vars × {n_fields} fields)"
        )
        # Project full ops-sized job
        proj_vars, proj_times = 30, 140
        proj = t_one * (proj_vars * proj_times / max(args.times, 1))
        print(
            f"  project ~{proj_vars} vars × {proj_times} times × {args.levels} lev: "
            f"~{proj:.1f}s apply-only (linear scale from 1-var)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
