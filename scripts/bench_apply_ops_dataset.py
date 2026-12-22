#!/usr/bin/env python3
"""Time full Dataset apply on a real GDPS FST (site7).

Opens one g1 prog/pres file eagerly, builds/reuses weights to 1° L, then
applies to as many 2D+ variables as are present (optionally stacked levels).

Usage::

    pixi run -e dev python scripts/bench_apply_ops_dataset.py
    AETHER_APPLY_VAR_WORKERS=4 pixi run -e dev python scripts/bench_apply_ops_dataset.py
"""

from __future__ import annotations

from aether.site_config import get as site_get, join as site_join
import glob
import os
import time
from pathlib import Path

import numpy as np

SITE7 = Path((site_get('ops_suites_root') or ".cmc-no-site-root"))


def main() -> int:
    if not SITE7.is_dir():
        print("SKIP: local-path not available")
        return 0

    files = sorted(
        glob.glob(str(SITE7 / "gdps_*" / "g1" / "gridpt.usr" / "prog" / "pres" / "*"))
    )[:1]
    if not files:
        print("SKIP: no GDPS g1 prog/pres files")
        return 0

    from boreal.io import open_fst

    from aether import Regridder, grids
    from aether.fst_io import pick_open_dataset
    from aether.regridder import resolve_var_workers

    print(f"file={files[0]}")
    print(
        f"AETHER_APPLY_DTYPE={os.environ.get('AETHER_APPLY_DTYPE', '')!r}  "
        f"AETHER_APPLY_VAR_WORKERS={os.environ.get('AETHER_APPLY_VAR_WORKERS', '')!r}"
    )

    t0 = time.perf_counter()
    datasets = open_fst(
        files,
        prefer_mojo=True,
        nomvars=["TT", "HU", "GZ", "UU", "VV", "PN", "P0", "HR"],
        chunks=False,
    )
    t_open = time.perf_counter() - t0
    ds = pick_open_dataset(datasets)
    skip = {"lon", "lat", "longitude", "latitude", "rlon", "rlat", "x", "y"}
    names = [
        v
        for v in ds.data_vars
        if v not in skip
        and ds[v].ndim >= 2
        and "grid_mapping_name" not in ds[v].attrs
    ]
    print(f"open {t_open:.2f}s  vars={names}")
    for n in names:
        print(f"  {n}: shape={ds[n].shape} dtype={ds[n].dtype}")

    dst = grids.global_latlon(dlon=1.0, dlat=1.0)
    wpath = Path("out/bench_ops_weights.parquet")
    wpath.parent.mkdir(parents=True, exist_ok=True)

    t1 = time.perf_counter()
    if wpath.is_file():
        rg = Regridder(
            ds, dst, method="bilinear", filename=wpath, reuse_weights=True, extrap="undef"
        )
        t_build = time.perf_counter() - t1
        print(f"reuse weights {t_build:.3f}s  ({wpath})")
    else:
        rg = Regridder(
            ds, dst, method="bilinear", filename=wpath, extrap="undef"
        )
        t_build = time.perf_counter() - t1
        print(f"build weights {t_build:.3f}s  nnz={rg.weights.nnz}")

    n_workers = resolve_var_workers(len(names), rg.var_workers)
    print(f"var_workers resolved={n_workers}")

    # serial
    rg.var_workers = 1
    t2 = time.perf_counter()
    out1 = rg(ds, variables=names)
    t_serial = time.perf_counter() - t2

    # parallel
    rg.var_workers = min(4, max(1, len(names)))
    t3 = time.perf_counter()
    out4 = rg(ds, variables=names)
    t_par = time.perf_counter() - t3

    for n in names:
        np.testing.assert_allclose(
            out1[n].values, out4[n].values, equal_nan=True, rtol=0, atol=0
        )

    print(f"apply serial (var_workers=1): {t_serial * 1e3:.1f} ms")
    print(f"apply parallel (var_workers={rg.var_workers}): {t_par * 1e3:.1f} ms")
    if t_par > 0:
        print(f"speedup: {t_serial / t_par:.2f}×")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
