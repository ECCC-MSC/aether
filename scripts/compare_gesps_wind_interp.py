#!/usr/bin/env python3
"""Compare aether in-memory U→O wind remap to d.cstintrp gold.

Requires fixtures from ``scripts/fetch_gesps_wind_interp_fixtures.sh``.

Default validation path loads ops ``weights_yy25_eorca12`` when present
(set ``AETHER_GESPS_NO_UWGDIR=1`` or ``--no-uwgdir`` for in-process mixt).

Usage::

    pixi run -e dev python scripts/compare_gesps_wind_interp.py --limit 1
    pixi run -e dev python scripts/compare_gesps_wind_interp.py --limit 1 --no-uwgdir
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))


def main(argv: list[str] | None = None) -> int:
    from support.gesps_interp import DEFAULT_TOL, default_uwgdir_for
    from support.gesps_wind_interp import (
        DEFAULT_DATA_DIR,
        fixtures_ready,
        run_compare,
    )

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Fixture directory (default: tests/data/gesps_wind_interp)",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Compare only the first N shared time steps (smoke)",
    )
    p.add_argument(
        "--reuse-weights",
        action="store_true",
        help="Accepted for CLI symmetry (U UV caches panel remappers in-process)",
    )
    p.add_argument(
        "--tol",
        type=float,
        default=None,
        help=f"Fail if aggregate max|Δ| exceeds this (default: {DEFAULT_TOL['wind']})",
    )
    p.add_argument("--halo", type=int, default=2, help="Interior halo for compare_fields")
    p.add_argument("--nsprd", type=int, default=4)
    p.add_argument("--mtrsh", type=float, default=0.5)
    p.add_argument(
        "--no-dst-mask",
        action="store_true",
        help="Do not apply BTMY dest mask / ocean-only compare",
    )
    p.add_argument(
        "--method",
        default="mixt",
        help="Remap method (default: mixt, matching ops intyp)",
    )
    p.add_argument(
        "--uwgdir",
        type=Path,
        default=None,
        help="cstintrp Fortran panel weights dir (default: ops YY uwgdir if present)",
    )
    p.add_argument(
        "--no-uwgdir",
        action="store_true",
        help="Force in-process mixt (ignore ops YY weight dir)",
    )
    args = p.parse_args(argv)

    if args.tol is None:
        args.tol = DEFAULT_TOL["wind"]
    if args.no_uwgdir:
        os.environ["AETHER_GESPS_NO_UWGDIR"] = "1"
        args.uwgdir = None
    elif args.uwgdir is None:
        args.uwgdir = default_uwgdir_for("wind")

    if not fixtures_ready(args.data_dir):
        print(
            f"ERROR: fixtures missing under {args.data_dir}\n"
            "  bash scripts/fetch_gesps_wind_interp_fixtures.sh",
            file=sys.stderr,
        )
        return 2

    # Prefer Mojo CSR apply for validation wall times.
    os.environ.setdefault("AETHER_APPLY_BACKEND", "mojo")

    t0 = time.perf_counter()
    summary = run_compare(
        args.data_dir,
        limit=args.limit,
        reuse_weights=args.reuse_weights,
        halo=args.halo,
        nsprd=args.nsprd,
        mtrsh=args.mtrsh,
        use_dst_mask=not args.no_dst_mask,
        method=args.method,
        uwgdir=args.uwgdir,
    )
    elapsed = time.perf_counter() - t0

    print(summary.summary_line())
    print(
        f"wall={elapsed:.1f}s data_dir={args.data_dir} "
        f"uwgdir={args.uwgdir or '(in-process mixt)'}"
    )
    apply_times = getattr(summary, "apply_times", None)
    for i, key in enumerate(summary.keys):
        ru = summary.reports_uu[i]
        rv = summary.reports_vv[i]
        t_bit = ""
        if apply_times is not None and i < len(apply_times):
            t_bit = f"  apply={apply_times[i]:.2f}s"
        r_bit = ""
        if hasattr(ru, "pearson_r") and np_isfinite(ru.pearson_r):
            r_bit = (
                f"  UU r={ru.pearson_r:.6g} max|Δ|/σ={ru.max_abs_over_std:.6g}"
                f"  VV r={rv.pearson_r:.6g} max|Δ|/σ={rv.max_abs_over_std:.6g}"
            )
        print(
            f"  {key.label()}  "
            f"UU max|Δ|={ru.max_abs:.6g} rmse={ru.rmse:.6g}  "
            f"VV max|Δ|={rv.max_abs:.6g} rmse={rv.rmse:.6g}  "
            f"nan_disagree={ru.n_disagree_nan + rv.n_disagree_nan}{t_bit}{r_bit}"
        )
    if apply_times and len(apply_times) >= 2:
        print(
            f"apply_times: cold={apply_times[0]:.2f}s warm={apply_times[1]:.2f}s "
            f"(ratio warm/cold={apply_times[1] / max(apply_times[0], 1e-9):.4f})"
        )

    if summary.max_abs > args.tol:
        print(
            f"FAIL: max|Δ| {summary.max_abs:.6g} > tol {args.tol}",
            file=sys.stderr,
        )
        return 1
    print(f"PASS: max|Δ| {summary.max_abs:.6g} <= tol {args.tol}")
    return 0


def np_isfinite(x: float) -> bool:
    import math

    return math.isfinite(float(x))


if __name__ == "__main__":
    raise SystemExit(main())
