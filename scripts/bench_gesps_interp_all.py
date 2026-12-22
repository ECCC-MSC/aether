#!/usr/bin/env python3
"""Timed all-available GESPS interp_forcings validation (ops gold fixtures).

Uses ops ``uwgdir`` by default (YY for wind/pressure, ORCA for O025 types).
Shares one warmed ``YyUvCache`` from wind → pressure so sequential YY types
do not pay weight inject / MaskYY twice.

O UV (current/i_vel) uses Mojo fold locate; warm applies reuse cached src
``di``/``dj`` at dest nodes. T/S default is horiz vs before_vert.

Usage::

    pixi run -e dev python scripts/bench_gesps_interp_all.py --limit 1
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))


@dataclass
class TypeResult:
    kind: str
    ok: bool
    skipped: bool
    reason: str
    wall_s: float
    max_abs: float
    rmse: float
    pearson_r: float
    max_over_std: float
    n_finite: int
    cold_s: float
    warm_s: float
    uwgdir: str
    tol: float


def _report_metrics(summary) -> tuple:
    """Aggregate pearson / relative max from first report (or UV pair)."""
    import math

    import numpy as np

    reports = []
    if hasattr(summary, "reports_uu") and summary.reports_uu:
        reports = [summary.reports_uu[0]]
        if getattr(summary, "reports_vv", None):
            reports.append(summary.reports_vv[0])
    elif hasattr(summary, "reports_u") and summary.reports_u:
        reports = [summary.reports_u[0]]
        if getattr(summary, "reports_v", None):
            reports.append(summary.reports_v[0])
    elif hasattr(summary, "reports") and summary.reports:
        reports = list(summary.reports)
    if not reports:
        return float("nan"), float("nan"), 0
    r_vals = [r.pearson_r for r in reports if math.isfinite(r.pearson_r)]
    over = [
        r.max_abs_over_std for r in reports if math.isfinite(r.max_abs_over_std)
    ]
    n_fin = min(r.n_finite for r in reports)
    pearson = float(np.min(r_vals)) if r_vals else float("nan")
    max_over = float(np.max(over)) if over else float("nan")
    return pearson, max_over, n_fin


def main(argv: Optional[List[str]] = None) -> int:
    from support.gesps_interp import (
        DEFAULT_TOL,
        data_dir_for,
        default_uwgdir_for,
        fixtures_ready,
        run_scalar_compare,
        run_ts_compare,
        run_uv_compare,
    )
    from support.gesps_wind_interp import (
        DEFAULT_DATA_DIR as WIND_DIR,
        fixtures_ready as wind_fixtures_ready,
        run_compare as run_wind_compare,
    )

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit", type=int, default=1)
    p.add_argument("--halo", type=int, default=2)
    p.add_argument("--nsprd", type=int, default=4)
    p.add_argument("--method", default="mixt")
    p.add_argument(
        "--no-uwgdir",
        action="store_true",
        help="Force in-process mixt for all types",
    )
    p.add_argument(
        "--types",
        default="wind,pressure,ice,current,i_vel,w_temp,salinity",
        help="Comma-separated type list",
    )
    args = p.parse_args(argv)

    if args.no_uwgdir:
        os.environ["AETHER_GESPS_NO_UWGDIR"] = "1"
    os.environ.setdefault("AETHER_APPLY_BACKEND", "mojo")

    kinds = [k.strip() for k in args.types.split(",") if k.strip()]
    results: List[TypeResult] = []
    shared_yy_cache = None
    rc = 0

    for kind in kinds:
        tol = DEFAULT_TOL.get(kind, 20.0)
        uwg = None if args.no_uwgdir else default_uwgdir_for(kind)
        uwg_s = str(uwg) if uwg is not None else "(mixt)"

        if kind == "wind":
            if not wind_fixtures_ready(WIND_DIR):
                results.append(
                    TypeResult(
                        kind, False, True, "fixtures missing", 0, 0, 0,
                        float("nan"), float("nan"), 0, 0, 0, uwg_s, tol,
                    )
                )
                continue
            t0 = time.perf_counter()
            summary = run_wind_compare(
                WIND_DIR,
                limit=args.limit,
                halo=args.halo,
                nsprd=args.nsprd,
                method=args.method,
                uwgdir=uwg,
            )
            wall = time.perf_counter() - t0
            times = getattr(summary, "apply_times", []) or []
            cold = times[0] if times else wall
            warm = times[1] if len(times) > 1 else float("nan")
            pearson, max_over, n_fin = _report_metrics(summary)
            # Keep warmed panel remappers for pressure.
            rg = getattr(summary, "regridder", None)
            if rg is not None:
                shared_yy_cache = rg.yy_uv_cache
            ok = summary.max_abs <= tol
            if not ok:
                rc = 1
            results.append(
                TypeResult(
                    kind,
                    ok,
                    False,
                    "",
                    wall,
                    summary.max_abs,
                    max(summary.rmse_uu, summary.rmse_vv),
                    pearson,
                    max_over,
                    n_fin,
                    cold,
                    warm,
                    uwg_s,
                    tol,
                )
            )
            continue

        d = data_dir_for(kind)
        if not fixtures_ready(kind, d):
            results.append(
                TypeResult(
                    kind, False, True, "fixtures missing", 0, 0, 0,
                    float("nan"), float("nan"), 0, 0, 0, uwg_s, tol,
                )
            )
            continue

        kw: dict[str, Any] = dict(
            data_dir=d,
            limit=args.limit,
            halo=args.halo,
            nsprd=args.nsprd,
            method=args.method,
            uwgdir=uwg,
        )
        t0 = time.perf_counter()
        if kind in {"current", "i_vel"}:
            summary = run_uv_compare(kind, **kw)
            rmse = max(summary.rmse_u, summary.rmse_v)
        elif kind in {"w_temp", "salinity"}:
            summary = run_ts_compare(kind, stage="horiz", **kw)
            rmse = summary.rmse
        elif kind == "pressure":
            summary = run_scalar_compare(
                kind, yy_uv_cache=shared_yy_cache, **kw
            )
            rmse = summary.rmse
        else:
            summary = run_scalar_compare(kind, **kw)
            rmse = summary.rmse
        wall = time.perf_counter() - t0
        times = getattr(summary, "apply_times", []) or []
        cold = times[0] if times else wall
        warm = times[1] if len(times) > 1 else float("nan")
        pearson, max_over, n_fin = _report_metrics(summary)
        ok = summary.max_abs <= tol
        if not ok:
            rc = 1
        results.append(
            TypeResult(
                kind,
                ok,
                False,
                "",
                wall,
                summary.max_abs,
                rmse,
                pearson,
                max_over,
                n_fin,
                cold,
                warm,
                uwg_s,
                tol,
            )
        )

    # Summary table
    print()
    print(
        f"{'type':<10} {'status':<8} {'wall_s':>8} {'cold_s':>8} {'warm_s':>8} "
        f"{'max|Δ|':>10} {'rmse':>10} {'r':>8} {'max/σ':>8} {'tol':>6}"
    )
    print("-" * 96)
    for r in results:
        if r.skipped:
            print(f"{r.kind:<10} {'SKIP':<8} {r.reason}")
            continue
        status = "PASS" if r.ok else "FAIL"
        warm_s = f"{r.warm_s:8.2f}" if r.warm_s == r.warm_s else f"{'—':>8}"
        r_s = f"{r.pearson_r:8.5f}" if r.pearson_r == r.pearson_r else f"{'—':>8}"
        o_s = f"{r.max_over_std:8.4f}" if r.max_over_std == r.max_over_std else f"{'—':>8}"
        print(
            f"{r.kind:<10} {status:<8} {r.wall_s:8.2f} {r.cold_s:8.2f} {warm_s} "
            f"{r.max_abs:10.4g} {r.rmse:10.4g} {r_s} {o_s} {r.tol:6.0f}"
        )
        if not r.ok:
            print(f"           FAIL vs tol={r.tol} uwgdir={r.uwgdir}", file=sys.stderr)

    n_run = sum(1 for r in results if not r.skipped)
    n_pass = sum(1 for r in results if not r.skipped and r.ok)
    print()
    print(f"ran={n_run} pass={n_pass} fail={n_run - n_pass} skip={len(results) - n_run}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
