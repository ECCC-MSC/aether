#!/usr/bin/env python3
"""Bench Mojo stencil build / apply against the NumPy + SciPy production paths.

Usage::

    pixi run python scripts/bench_mojo_stencil.py [--sizes 65536,250000,1000000]
"""

from __future__ import annotations

import argparse
import time
from typing import Callable

import numpy as np

from aether import _mojo
from aether.methods import Extrap, Method
from aether.vectorized import build_stencil_vectorized

NX, NY = 512, 384
REPEATS = 3


def _timeit(fn: Callable[[], object], repeats: int = REPEATS) -> tuple[float, object]:
    best = float("inf")
    out = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


def _points(n: int, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    fx = np.clip(rng.uniform(0, NX - 1, size=n), 1.1, NX - 3.1)
    fy = np.clip(rng.uniform(0, NY - 1, size=n), 1.1, NY - 3.1)
    return np.ascontiguousarray(fx), np.ascontiguousarray(fy)


def bench_build(sizes: list[int], method: Method = Method.BILINEAR) -> None:
    print(f"\n=== stencil build ({method.value}, src {NX}x{NY}) ===")
    print(f"{'n_dst':>10} {'numpy':>10} {'mojo_fast':>10} {'mojo_list':>10} {'fast/numpy':>11}")
    for n in sizes:
        fx, fy = _points(n)
        t_np, np_coo = _timeit(
            lambda: build_stencil_vectorized(
                fx, fy, NX, NY, method, Extrap.VALUE, periodic_lon=False
            )
        )
        t_fast, mj_coo = _timeit(
            lambda: _mojo.build_stencil(
                fx, fy, NX, NY, method.value, "value", periodic_lon=False, fast=True
            )
        )
        # The list kernel is orders of magnitude slower; sample it once and only
        # at moderate sizes.
        if n <= 250_000:
            t_list, _ = _timeit(
                lambda: _mojo.build_stencil(
                    fx, fy, NX, NY, method.value, "value", periodic_lon=False, fast=False
                ),
                repeats=1,
            )
            list_s = f"{t_list:10.3f}"
        else:
            list_s = f"{'skip':>10}"

        assert np_coo[0].size == mj_coo[0].size, (np_coo[0].size, mj_coo[0].size)
        print(
            f"{n:>10} {t_np:10.3f} {t_fast:10.3f} {list_s} {t_fast / t_np:11.2f}x"
        )


def bench_apply(sizes: list[int], n_fields: int = 4) -> None:
    from aether.vectorized import apply_weights_vectorized

    print(f"\n=== apply ({n_fields} fields) ===")
    print(f"{'n_dst':>10} {'scipy':>10} {'mojo':>10} {'mojo/scipy':>11} {'max|Δ|':>10}")
    for n in sizes:
        fx, fy = _points(n)
        row, col, w = build_stencil_vectorized(
            fx, fy, NX, NY, Method.BILINEAR, Extrap.VALUE, periodic_lon=False
        )
        n_src = NX * NY
        flat = np.ascontiguousarray(
            np.random.default_rng(1).standard_normal((n_fields, n_src))
        )
        t_sp, ref = _timeit(
            lambda: apply_weights_vectorized(flat, row, col, w, n, np.nan)
        )
        t_mj, got = _timeit(
            lambda: _mojo.apply_weights(flat, row, col, w, n, float("nan"))
        )
        ref_a = np.asarray(ref, dtype=np.float64).reshape(n_fields, n)
        got_a = np.asarray(got, dtype=np.float64).reshape(n_fields, n)
        finite = np.isfinite(ref_a) & np.isfinite(got_a)
        delta = np.max(np.abs(ref_a[finite] - got_a[finite])) if finite.any() else 0.0
        print(f"{n:>10} {t_sp:10.3f} {t_mj:10.3f} {t_mj / t_sp:11.2f}x {delta:10.2e}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="65536,250000,1000000")
    ap.add_argument("--skip-apply", action="store_true")
    args = ap.parse_args()
    sizes = [int(s) for s in args.sizes.split(",") if s]

    if not _mojo.available():
        print("Mojo kernels unavailable")
        return 1

    for method in (Method.BILINEAR, Method.CUBIC, Method.NEAREST):
        bench_build(sizes, method)
    if not args.skip_apply:
        bench_apply(sizes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
