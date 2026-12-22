#!/usr/bin/env python3
"""Smoke: spawn-based gallery pool does not deadlock and caps KD threads."""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor


def _probe(i: int) -> tuple[int, str, int]:
    import numpy as np

    from aether.grids._common import curvilinear_nearest_xy, kd_workers

    lon = np.linspace(-20, 20, 60)
    lat = np.linspace(-10, 10, 40)
    glon, glat = np.meshgrid(lon, lat, indexing="xy")
    q_lon, q_lat = np.meshgrid(
        np.linspace(-15, 15, 120), np.linspace(-8, 8, 80), indexing="xy"
    )
    fx, _ = curvilinear_nearest_xy(glon, glat, q_lon, q_lat)
    return i, os.environ.get("AETHER_KD_WORKERS", "<unset>"), int(np.isfinite(fx).sum())


def main() -> None:
    from aether.gallery import _pool_init

    n = 4
    ctx = mp.get_context("spawn")
    t0 = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=n, mp_context=ctx, initializer=_pool_init
    ) as pool:
        results = list(pool.map(_probe, range(n * 2)))
    dt = time.perf_counter() - t0
    for i, kdw, finite in results:
        print(f"job {i}: AETHER_KD_WORKERS={kdw} finite={finite}")
    assert all(r[1] == "1" for r in results), "children must cap KD threads"
    assert all(r[2] > 0 for r in results), "children must produce results"
    print(f"OK: {len(results)} spawn jobs in {dt:.2f}s (no deadlock)")


if __name__ == "__main__":
    main()
