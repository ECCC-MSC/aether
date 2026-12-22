#!/usr/bin/env python3
"""Compare aether interp to GESPS interp_forcings ops gold.

Requires fixtures from ``scripts/fetch_gesps_interp_fixtures.sh <type>``.

Default validation path loads ops ``uwgdir`` when present (YY for pressure,
ORCA for ice/current/T/S). Force mixt with ``--no-uwgdir``.

Usage::

    pixi run -e dev python scripts/compare_gesps_interp.py --type pressure --limit 1
    pixi run -e dev python scripts/compare_gesps_interp.py --type ice --limit 1
    pixi run -e dev python scripts/compare_gesps_interp.py --type w_temp --limit 1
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
    from support.gesps_interp import (
        DEFAULT_RMSE_TOL,
        DEFAULT_TOL,
        data_dir_for,
        default_uwgdir_for,
        fixtures_ready,
        run_scalar_compare,
        run_ts_compare,
        run_uv_compare,
    )

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--type",
        required=True,
        choices=("pressure", "ice", "current", "i_vel", "w_temp", "salinity"),
    )
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument(
        "--tol",
        type=float,
        default=None,
        help="Abs max|Δ| gate (default: per-type). Pressure validity also uses --rmse-tol.",
    )
    p.add_argument(
        "--rmse-tol",
        type=float,
        default=None,
        help="RMSE gate (default: DEFAULT_RMSE_TOL for type, if any)",
    )
    p.add_argument("--halo", type=int, default=2)
    p.add_argument("--nsprd", type=int, default=4)
    p.add_argument("--mtrsh", type=float, default=0.5)
    p.add_argument("--method", default="mixt")
    p.add_argument(
        "--uwgdir",
        type=Path,
        default=None,
        help="Load cstintrp Fortran weights (default: ops YY/ORCA dir when present)",
    )
    p.add_argument(
        "--no-uwgdir",
        action="store_true",
        help="Force in-process mixt (ignore ops weight dir)",
    )
    p.add_argument("--no-dst-mask", action="store_true")
    p.add_argument(
        "--stage",
        choices=("horiz", "vert"),
        default="horiz",
        help="w_temp/salinity: horiz vs before_vert (default, seconds) or full vert chain",
    )
    args = p.parse_args(argv)
    if args.tol is None:
        args.tol = DEFAULT_TOL[args.type]
    if args.rmse_tol is None:
        args.rmse_tol = DEFAULT_RMSE_TOL.get(args.type)
    if args.no_uwgdir:
        os.environ["AETHER_GESPS_NO_UWGDIR"] = "1"
        args.uwgdir = None
    elif args.uwgdir is None:
        args.uwgdir = default_uwgdir_for(args.type)

    data_dir = args.data_dir or data_dir_for(args.type)
    if not fixtures_ready(args.type, data_dir):
        print(
            f"ERROR: fixtures missing under {data_dir}\n"
            f"  bash scripts/fetch_gesps_interp_fixtures.sh {args.type}",
            file=sys.stderr,
        )
        return 2

    os.environ.setdefault("AETHER_APPLY_BACKEND", "mojo")

    t0 = time.perf_counter()
    kw = dict(
        data_dir=data_dir,
        limit=args.limit,
        halo=args.halo,
        nsprd=args.nsprd,
        mtrsh=args.mtrsh,
        use_dst_mask=not args.no_dst_mask,
        method=args.method,
        uwgdir=args.uwgdir,
    )
    if args.type in {"current", "i_vel"}:
        summary = run_uv_compare(args.type, **kw)
        rmse = max(summary.rmse_u, summary.rmse_v)
    elif args.type in {"w_temp", "salinity"}:
        summary = run_ts_compare(args.type, stage=args.stage, **kw)
        rmse = summary.rmse
    else:
        summary = run_scalar_compare(args.type, **kw)
        rmse = summary.rmse
    elapsed = time.perf_counter() - t0

    print(summary.summary_line())
    print(
        f"type={args.type} wall={elapsed:.1f}s data_dir={data_dir} "
        f"uwgdir={args.uwgdir or '(in-process mixt)'}"
    )
    ok_abs = summary.max_abs <= args.tol
    ok_rmse = True if args.rmse_tol is None else rmse <= float(args.rmse_tol)
    # Pressure: RMSE is the validity gate; abs peaks are gold notches.
    if args.type == "pressure" and args.rmse_tol is not None:
        if not ok_abs:
            print(
                f"note: max|Δ| {summary.max_abs:.6g} > abs_tol {args.tol} "
                f"(sparse gold notches; not validity FAIL)",
                file=sys.stderr,
            )
        if not ok_rmse:
            print(
                f"FAIL: rmse {rmse:.6g} > rmse_tol {args.rmse_tol}",
                file=sys.stderr,
            )
            return 1
        print(
            f"PASS: rmse {rmse:.6g} <= rmse_tol {args.rmse_tol} "
            f"(max|Δ| {summary.max_abs:.6g}, abs_tol {args.tol})"
        )
        return 0
    if not ok_abs:
        print(
            f"FAIL: max|Δ| {summary.max_abs:.6g} > tol {args.tol}",
            file=sys.stderr,
        )
        return 1
    if not ok_rmse:
        print(
            f"FAIL: rmse {rmse:.6g} > rmse_tol {args.rmse_tol}",
            file=sys.stderr,
        )
        return 1
    print(f"PASS: max|Δ| {summary.max_abs:.6g} <= tol {args.tol}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
