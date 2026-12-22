#!/usr/bin/env python3
"""Bench P2.2 Mojo vs NumPy hot ``rpn_grids`` projections.

The default ``pixi run perf`` suite is L→L / apply / conservative and does
**not** exercise these kernels. Use this script to measure gains::

    pixi run -e dev python scripts/bench_rpn_grids_mojo.py
    pixi run -e dev python scripts/bench_rpn_grids_mojo.py --n 2_000_000

Reports best-of-3 wall times for:
  - kernel: geographic_to_rotated_egrid / ps_ll_to_xy / t_ll_to_xy
  - end-to-end: E→L bilinear weight build (ll_to_xy inside stencil path)
"""

from __future__ import annotations

import argparse
import time
from contextlib import contextmanager
from typing import Callable
from unittest.mock import patch

import numpy as np

REPEATS = 3


def _timeit(fn: Callable[[], object], repeats: int = REPEATS) -> float:
    fn()
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


@contextmanager
def _numpy_only():
    from aether import _mojo

    with patch.object(_mojo, "available", return_value=False):
        yield


def _report(name: str, t_np: float, t_mj: float, n: int) -> None:
    speed = t_np / t_mj if t_mj > 0 else float("inf")
    print(
        f"{name:36s}  n={n:>9d}  numpy={t_np*1e3:8.2f} ms  "
        f"mojo={t_mj*1e3:8.2f} ms  {speed:5.2f}×"
    )


def bench_rotated(n: int) -> None:
    from aether import _mojo
    from aether import rpn_grids as rg

    poles = (48.0, -70.0, 0.0, 250.0)
    rng = np.random.default_rng(0)
    lat = rng.uniform(20.0, 70.0, size=n)
    lon = rng.uniform(-120.0, -40.0, size=n)

    def numpy_path():
        with _numpy_only():
            return rg.geographic_to_rotated_egrid(*poles, lat, lon)

    def mojo_path():
        return _mojo.geographic_to_rotated_egrid(*poles, lat, lon)

    _report("geographic_to_rotated_egrid", _timeit(numpy_path), _timeit(mojo_path), n)


def bench_ps(n: int) -> None:
    from aether import _mojo
    from aether import rpn_grids as rg

    rng = np.random.default_rng(1)
    lat = rng.uniform(20.0, 85.0, size=n)
    lon = rng.uniform(-180.0, 180.0, size=n)
    kw = dict(pi=100.5, pj=120.5, d60=5000.0, dlon=0.0, grtyp="N")

    def numpy_path():
        with _numpy_only():
            return rg.ps_ll_to_xy(lat, lon, **kw)

    def mojo_path():
        return _mojo.ps_ll_to_xy(lat, lon, **kw)

    _report("ps_ll_to_xy", _timeit(numpy_path), _timeit(mojo_path), n)


def bench_t(n: int) -> None:
    from aether import _mojo
    from aether import rpn_grids as rg

    rng = np.random.default_rng(2)
    lat = rng.uniform(40.0, 60.0, size=n)
    lon = rng.uniform(-90.0, -60.0, size=n)
    kw = dict(clat=50.0, clon=-75.0, d60=15000.0, ni=200, nj=160)

    def numpy_path():
        with _numpy_only():
            return rg.t_ll_to_xy(lat, lon, **kw)

    def mojo_path():
        return _mojo.t_ll_to_xy(lat, lon, **kw)

    _report("t_ll_to_xy", _timeit(numpy_path), _timeit(mojo_path), n)


def bench_e_to_l_build(ni: int = 400, nj: int = 300) -> None:
    """Full Regridder weight build: E src → L dst (projection + stencil)."""
    from aether import Regridder, _mojo, grids
    from aether.grid import Grid
    from aether.rpn_grids import rotated_egrid_to_lonlat, wrap_longitude

    if not _mojo.available():
        print("E→L build skipped: Mojo unavailable")
        return

    xlat1, xlon1, xlat2, xlon2 = 48.0, -70.0, 0.0, 250.0
    ax = np.linspace(-25.0, 25.0, ni)
    ay = np.linspace(-20.0, 20.0, nj)
    # Force NumPy for mesh construct so both builds share the same Grid object.
    with _numpy_only():
        lat, lon = rotated_egrid_to_lonlat(xlat1, xlon1, xlat2, xlon2, ay, ax)
    src = Grid(
        wrap_longitude(lon),
        lat,
        grtyp="E",
        attrs={
            "xlat1": xlat1,
            "xlon1": xlon1,
            "xlat2": xlat2,
            "xlon2": xlon2,
        },
        x_axis=ax,
        y_axis=ay,
    )
    dst = grids.global_latlon(dlon=1.0, dlat=1.0)
    n_dst = int(dst.nx * dst.ny)

    def build_np():
        with _numpy_only():
            return Regridder(src, dst, method="bilinear", extrap="undef").weights

    def build_mj():
        return Regridder(src, dst, method="bilinear", extrap="undef").weights

    _report("E→L bilinear weight build", _timeit(build_np), _timeit(build_mj), n_dst)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--n",
        type=int,
        default=500_000,
        help="points for kernel microbench (default 500000)",
    )
    args = p.parse_args()

    from aether import _mojo

    _mojo._reload()
    if not _mojo.available():
        raise SystemExit("Mojo kernels unavailable — rebuild with build_mojo_extensions.sh")
    assert hasattr(_mojo._load(), "geographic_to_rotated_egrid")

    print(f"Mojo OK  n={args.n}  repeats={REPEATS} (best-of)\n")
    bench_rotated(args.n)
    bench_ps(args.n)
    bench_t(args.n)
    print()
    bench_e_to_l_build()


if __name__ == "__main__":
    main()
