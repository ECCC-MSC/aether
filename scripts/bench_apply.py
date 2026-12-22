#!/usr/bin/env python3
"""Apply-path scoreboard for docs/performance.md.

Times SciPy CSR (production default), optional Mojo, and the raw matvec floor
so overhead (touched mask, contiguous copy) is visible.

Usage::

    pixi run -e dev python scripts/bench_apply.py
    pixi run -e dev python scripts/bench_apply.py --cases S,L --fields 1,8,64
    AETHER_APPLY_BACKEND=mojo pixi run -e dev python scripts/bench_apply.py --backend mojo
"""

from __future__ import annotations

import argparse
import os
import platform
import time
from typing import Callable, Sequence

import numpy as np

from aether import Regridder, grids
from aether import build as abuild
from aether.vectorized import apply_weights_vectorized

REPEATS = 5


def _timeit(fn: Callable[[], object], repeats: int = REPEATS) -> float:
    fn()
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def _case_grids(name: str):
    if name == "S":
        src = grids.global_latlon(dlon=1.0, dlat=1.0)
        dst = grids.global_latlon(dlon=0.5, dlat=0.5)
    elif name == "L":
        src = grids.global_latlon(dlon=0.5, dlat=0.5)
        dst = grids.global_latlon(dlon=0.25, dlat=0.25)
    else:
        raise ValueError(f"unknown case {name!r}; use S or L")
    return src, dst


def _fmt_ms(s: float) -> str:
    return f"{s * 1e3:8.2f} ms"


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", default="S,L", help="Comma list: S and/or L")
    p.add_argument("--fields", default="1,8,64", help="Leading field counts")
    p.add_argument(
        "--backend",
        default=os.environ.get("AETHER_APPLY_BACKEND", "mojo"),
        choices=("scipy", "mojo"),
        help="Production apply backend (also sets AETHER_APPLY_BACKEND)",
    )
    p.add_argument("--repeats", type=int, default=REPEATS)
    p.add_argument(
        "--dtype",
        default="f64",
        choices=("f64", "f32"),
        help="Raw CSR experiment dtype (production path stays f64)",
    )
    args = p.parse_args(list(argv) if argv is not None else None)
    os.environ["AETHER_APPLY_BACKEND"] = args.backend

    cases = [c.strip().upper() for c in args.cases.split(",") if c.strip()]
    field_counts = [int(x) for x in args.fields.split(",") if x.strip()]

    print(f"host={platform.node()}  backend={args.backend}  repeats={args.repeats}")
    print(f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', '')!r}")
    print()

    rng = np.random.default_rng(0)
    for case in cases:
        src, dst = _case_grids(case)
        print(f"=== case {case}: building weights bilinear …", flush=True)
        t0 = time.perf_counter()
        w = Regridder(src, dst, method="bilinear", extrap="undef").weights
        print(
            f"    n_src={w.n_src} n_dst={w.n_dst} nnz={w.nnz}  "
            f"(build {time.perf_counter() - t0:.2f}s)",
            flush=True,
        )
        csr = w.csr()
        touched = np.zeros(w.n_dst, dtype=np.bool_)
        touched[w.row] = True

        rows: list[tuple[str, int, float]] = []
        for nf in field_counts:
            if nf == 1:
                field = rng.standard_normal((src.ny, src.nx))
            else:
                field = rng.standard_normal((nf, src.ny, src.nx))
            flat = np.ascontiguousarray(field.reshape(nf, -1), dtype=np.float64)

            def prod():
                return abuild.apply_weights(field, w, out_shape=dst.shape)

            def vec():
                return apply_weights_vectorized(
                    flat, w.row, w.col, w.weight, w.n_dst, np.nan, csr=csr
                )

            def raw():
                return (csr @ flat.T).T

            def raw_contig():
                return np.ascontiguousarray((csr @ flat.T).T)

            def raw_cached_mask():
                out = (csr @ flat.T).T
                if not np.all(touched):
                    out = np.array(out, copy=True, order="C")
                    out[:, ~touched] = np.nan
                return out

            rows.append((f"apply_weights[{args.backend}]", nf, _timeit(prod, args.repeats)))
            rows.append(("vectorized+csr", nf, _timeit(vec, args.repeats)))
            rows.append(("raw CSR @ x", nf, _timeit(raw, args.repeats)))
            rows.append(("raw CSR + ascontiguousarray", nf, _timeit(raw_contig, args.repeats)))
            rows.append(("raw CSR + cached mask", nf, _timeit(raw_cached_mask, args.repeats)))

            if args.dtype == "f32":
                from scipy.sparse import csr_matrix

                csr32 = csr_matrix(
                    (w.weight.astype(np.float32), csr.indices, csr.indptr),
                    shape=csr.shape,
                )
                flat32 = flat.astype(np.float32)

                def raw32():
                    return (csr32 @ flat32.T).T

                rows.append(("raw CSR f32", nf, _timeit(raw32, args.repeats)))

        print(f"{'path':40s} {'fields':>6s} {'best':>12s}")
        print("-" * 62)
        for name, nf, dt in rows:
            print(f"{name:40s} {nf:6d} {_fmt_ms(dt)}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
