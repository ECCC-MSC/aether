#!/usr/bin/env python3
"""Microbench: curvilinear KD + U-panel remap (footprint-first)."""

from __future__ import annotations

import time

import numpy as np


def main() -> None:
    from aether.gallery import _regrid_u_panels
    from aether.grid import Grid
    from aether.grids._common import curvilinear_nearest_xy
    from aether import grids

    # Synthetic U: two regional panels (no poles → KD footprint).
    yin = grids.latlon(np.linspace(-120.0, -60.0, 121), np.linspace(20.0, 60.0, 81))
    yang = grids.latlon(np.linspace(60.0, 120.0, 121), np.linspace(-40.0, 0.0, 81))
    src = Grid(
        np.concatenate([yin.lon, yang.lon], axis=0),
        np.concatenate([yin.lat, yang.lat], axis=0),
        grtyp="U",
        attrs={"yin_ny": yin.ny},
    )
    field = np.concatenate(
        [
            np.sin(np.deg2rad(yin.lon)) * np.cos(np.deg2rad(yin.lat)),
            np.sin(np.deg2rad(yang.lon)) * np.cos(np.deg2rad(yang.lat)),
        ],
        axis=0,
    )
    dst = grids.global_latlon(dlon=0.5, dlat=0.5)  # ~360*361 ≈ 130k
    print(f"src={src.shape} dst={dst.shape} n_dst={dst.size}")

    t0 = time.perf_counter()
    fx, fy = curvilinear_nearest_xy(yin.lon, yin.lat, dst.lon, dst.lat)
    t_kd = time.perf_counter() - t0
    print(f"curvilinear_nearest_xy yin→dst: {t_kd:.3f}s  finite={np.isfinite(fx).sum()}")

    t1 = time.perf_counter()
    out = _regrid_u_panels(src, field, dst, method="bilinear")
    t_u = time.perf_counter() - t1
    print(f"_regrid_u_panels bilinear: {t_u:.3f}s  finite={np.isfinite(out).sum()}")


if __name__ == "__main__":
    main()
