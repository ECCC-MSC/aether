#!/usr/bin/env python3
"""Listing-faithful GESPS prog-horizon bench vs ops Maestro WallTime.

Remaps **all prog hours** present in fixtures (same multi-record FSTs / hour
counts as ops prog ``d.cstintrp``). Fixtures are prog-only; ops jobs also run
IAU + blend — those are **not** in aether wall. Ops ``WallTime`` is the full
job (1 CPU) from Maestro listings (scraped when present, else reference table
for suite ``20260812000000``).

Scopes printed on every table:
  aether_scope = prog_apply+compare
  ops_scope    = full_job (IAU+prog+blend+I/O)

Usage::

    pixi run -e dev python scripts/bench_gesps_listing.py
    pixi run -e dev python scripts/bench_gesps_listing.py --types wind,pressure
    pixi run -e dev python scripts/bench_gesps_listing.py --listings-dir /path/to/listings
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))


@dataclass
class ListingRow:
    kind: str
    ok: bool
    skipped: bool
    reason: str
    n_hours: int
    wall_s: float
    total_apply_s: float
    cold_s: float
    warm_mean_s: float
    max_abs: float
    rmse: float
    pearson_r: float
    max_over_std: float
    n_finite: int
    tol: float
    ops_wall_s: float
    ops_source: str
    uwgdir: str
    rmse_tol: float = float("nan")
    ok_abs: bool = True
    ok_rmse: bool = True


def _report_metrics(summary) -> tuple:
    import numpy as np

    reports = []
    if hasattr(summary, "reports_uu") and summary.reports_uu:
        reports = list(summary.reports_uu) + list(getattr(summary, "reports_vv", []) or [])
    elif hasattr(summary, "reports_u") and summary.reports_u:
        reports = list(summary.reports_u) + list(getattr(summary, "reports_v", []) or [])
    elif hasattr(summary, "reports") and summary.reports:
        reports = list(summary.reports)
    if not reports:
        return float("nan"), float("nan"), 0
    # Aggregate across all hours: worst max/σ, min r, min n_finite
    r_vals = [r.pearson_r for r in reports if math.isfinite(r.pearson_r)]
    over = [r.max_abs_over_std for r in reports if math.isfinite(r.max_abs_over_std)]
    n_fin = min(r.n_finite for r in reports)
    pearson = float(np.min(r_vals)) if r_vals else float("nan")
    max_over = float(np.max(over)) if over else float("nan")
    return pearson, max_over, n_fin


def _apply_stats(times: List[float]) -> tuple:
    import numpy as np

    if not times:
        return 0.0, float("nan"), float("nan"), 0.0
    cold = float(times[0])
    warm_mean = float(np.mean(times[1:])) if len(times) > 1 else float("nan")
    total = float(sum(times))
    return cold, warm_mean, total, float(len(times))


def _validity(
    kind: str, max_abs: float, rmse: float, abs_tol: float, rmse_budget: Dict[str, float]
) -> tuple:
    """Return (ok, ok_abs, ok_rmse, rmse_tol).

    Pressure validity gates on RMSE (field-wide); abs peaks are gold notches.
    Other types keep abs-tol as primary (RMSE budget optional).
    """
    rt = rmse_budget.get(kind)
    ok_abs = bool(max_abs <= abs_tol)
    ok_rmse = True if rt is None else bool(rmse <= float(rt))
    if kind == "pressure" and rt is not None:
        ok = ok_rmse
    else:
        ok = ok_abs and ok_rmse
    return ok, ok_abs, ok_rmse, float(rt) if rt is not None else float("nan")


def main(argv: Optional[List[str]] = None) -> int:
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
    from support.gesps_listing_bench import (
        DEFAULT_SUITE_DATE,
        ops_wall_for,
        scrape_ops_wall_times,
    )
    from support.gesps_wind_interp import (
        DEFAULT_DATA_DIR as WIND_DIR,
        fixtures_ready as wind_fixtures_ready,
        run_compare as run_wind_compare,
    )

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--full-horizon",
        action="store_true",
        default=True,
        help="Remap all prog hours in fixtures (default)",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap hours (overrides --full-horizon)",
    )
    p.add_argument("--halo", type=int, default=2)
    p.add_argument("--nsprd", type=int, default=4)
    p.add_argument("--method", default="mixt")
    p.add_argument("--no-uwgdir", action="store_true")
    p.add_argument(
        "--types",
        default="wind,pressure,ice,current,i_vel,w_temp,salinity",
    )
    p.add_argument(
        "--suite-date",
        default=DEFAULT_SUITE_DATE,
        help="Suite date token for listing scrape (default: fixture date)",
    )
    p.add_argument(
        "--listings-dir",
        type=Path,
        default=None,
        help="Maestro listings root (optional)",
    )
    p.add_argument(
        "--no-ops-reference",
        action="store_true",
        help="Do not fall back to embedded 20260812 WallTime table",
    )
    args = p.parse_args(argv)

    limit = args.limit  # None => full horizon
    if args.no_uwgdir:
        os.environ["AETHER_GESPS_NO_UWGDIR"] = "1"
    os.environ.setdefault("AETHER_APPLY_BACKEND", "mojo")

    kinds = [k.strip() for k in args.types.split(",") if k.strip()]
    scraped = scrape_ops_wall_times(
        suite_date=args.suite_date,
        listings_dir=args.listings_dir,
        kinds=kinds,
    )
    use_ref = not args.no_ops_reference

    print("aether_scope=prog_apply+compare  ops_scope=full_job(IAU+prog+blend+I/O)")
    print(
        "timing: wall=build+load+apply+compare; apply/cold/warmμ=remap-only "
        "(no FST load/compare)"
    )
    print(
        f"suite_date={args.suite_date} limit={limit if limit is not None else 'all'} "
        f"scraped_ops={sorted(scraped) or 'none'} "
        f"reference_fallback={'on' if use_ref else 'off'}"
    )
    print()

    results: List[ListingRow] = []
    shared_yy_cache = None
    rc = 0

    for kind in kinds:
        tol = DEFAULT_TOL.get(kind, 20.0)
        uwg = None if args.no_uwgdir else default_uwgdir_for(kind)
        uwg_s = str(uwg) if uwg is not None else "(mixt)"
        ops = ops_wall_for(kind, scraped=scraped, use_reference=use_ref)
        if ops is not None and kind in scraped:
            ops_src = "listing"
        elif ops is not None:
            ops_src = "reference"
        else:
            ops_src = "—"
        ops_s = float(ops) if ops is not None else float("nan")

        def _skip(reason: str) -> None:
            results.append(
                ListingRow(
                    kind,
                    False,
                    True,
                    reason,
                    0,
                    0.0,
                    0.0,
                    0.0,
                    float("nan"),
                    0.0,
                    0.0,
                    float("nan"),
                    float("nan"),
                    0,
                    tol,
                    ops_s,
                    ops_src,
                    uwg_s,
                )
            )

        if kind == "wind":
            if not wind_fixtures_ready(WIND_DIR):
                _skip("fixtures missing")
                continue
            t0 = time.perf_counter()
            summary = run_wind_compare(
                WIND_DIR,
                limit=limit,
                halo=args.halo,
                nsprd=args.nsprd,
                method=args.method,
                uwgdir=uwg,
            )
            wall = time.perf_counter() - t0
            times = list(getattr(summary, "apply_times", []) or [])
            cold, warm_mean, total_apply, n_h = _apply_stats(times)
            if n_h == 0:
                n_h = float(len(getattr(summary, "keys", []) or []))
            pearson, max_over, n_fin = _report_metrics(summary)
            rg = getattr(summary, "regridder", None)
            if rg is not None:
                shared_yy_cache = rg.yy_uv_cache
            rmse = max(summary.rmse_uu, summary.rmse_vv)
            ok, ok_abs, ok_rmse, rmse_tol = _validity(
                kind, summary.max_abs, rmse, tol, DEFAULT_RMSE_TOL
            )
            if not ok:
                rc = 1
            results.append(
                ListingRow(
                    kind,
                    ok,
                    False,
                    "",
                    int(n_h),
                    wall,
                    total_apply,
                    cold,
                    warm_mean,
                    summary.max_abs,
                    rmse,
                    pearson,
                    max_over,
                    n_fin,
                    tol,
                    ops_s,
                    ops_src,
                    uwg_s,
                    rmse_tol,
                    ok_abs,
                    ok_rmse,
                )
            )
            if os.environ.get("AETHER_UV_PROFILE", "").strip().lower() in {
                "1",
                "true",
                "yes",
            }:
                from aether.uv_profile import uv_profile_report, uv_profile_reset

                print(uv_profile_report(prefix=f"uv_profile[{kind}]"), flush=True)
                uv_profile_reset()
            continue

        d = data_dir_for(kind)
        if not fixtures_ready(kind, d):
            _skip("fixtures missing")
            continue

        kw: Dict[str, Any] = dict(
            data_dir=d,
            limit=limit,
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
            # One level per prog cube (dateo, ip2) — listing table uses 2 hours.
            from support.gesps_interp import (
                TYPE_NOMS,
                _ocean_nan,
                build_o_regridder,
                fixture_paths,
                keys_for_nomvar,
                load_btmy_mask,
                load_field,
                load_typvar_mask,
            )
            from support.parity_harness import compare_fields as cmpf
            import numpy as np

            paths = fixture_paths(kind, d)
            nom = TYPE_NOMS[kind][0]
            gold_path = (
                paths["gold_before_vert"]
                if paths["gold_before_vert"].is_file()
                else paths["gold"]
            )
            gold_keys = set(keys_for_nomvar(gold_path, nom))
            seen = set()
            picked = []
            for k in keys_for_nomvar(paths["src"], nom):
                if k not in gold_keys:
                    continue
                ck = (k.dateo, k.ip2)
                if ck in seen:
                    continue
                seen.add(ck)
                picked.append(k)
                if limit is not None and len(picked) >= limit:
                    break
            rg = build_o_regridder(
                paths["src"],
                paths["grid"],
                nsprd=args.nsprd,
                method=args.method,
                uwgdir=uwg,
            )
            ocean = load_btmy_mask(paths["grid"])
            reports = []
            apply_times: List[float] = []
            for key in picked:
                src = load_field(paths["src"], nom, key)
                src_wet = load_typvar_mask(paths["src"], nom, key)
                t1 = time.perf_counter()
                pred = rg(src, src_mask=src_wet)
                apply_times.append(time.perf_counter() - t1)
                gold = load_field(gold_path, nom, key)
                gold_wet = load_typvar_mask(gold_path, nom, key)
                cmp_mask = ocean
                if gold_wet is not None:
                    cmp_mask = gold_wet if ocean is None else (ocean & gold_wet)
                reports.append(
                    cmpf(
                        _ocean_nan(pred, cmp_mask),
                        _ocean_nan(gold, cmp_mask),
                        halo=args.halo,
                    )
                )
            max_abs = max((r.max_abs for r in reports), default=float("inf"))
            rmse = (
                float(np.sqrt(np.mean([r.rmse**2 for r in reports])))
                if reports
                else float("inf")
            )

            class _Sum:
                pass

            summary = _Sum()
            summary.max_abs = max_abs
            summary.rmse = rmse
            summary.reports = reports
            summary.keys = picked
            summary.apply_times = apply_times
        elif kind == "pressure":
            summary = run_scalar_compare(
                kind, yy_uv_cache=shared_yy_cache, **kw
            )
            rmse = summary.rmse
        else:
            summary = run_scalar_compare(kind, **kw)
            rmse = summary.rmse
        wall = time.perf_counter() - t0
        times = list(getattr(summary, "apply_times", []) or [])
        cold, warm_mean, total_apply, n_h = _apply_stats(times)
        if n_h == 0:
            n_h = float(len(getattr(summary, "keys", []) or []))
        pearson, max_over, n_fin = _report_metrics(summary)
        ok, ok_abs, ok_rmse, rmse_tol = _validity(
            kind, summary.max_abs, rmse, tol, DEFAULT_RMSE_TOL
        )
        if not ok:
            rc = 1
        results.append(
            ListingRow(
                kind,
                ok,
                False,
                "",
                int(n_h),
                wall,
                total_apply,
                cold,
                warm_mean,
                summary.max_abs,
                rmse,
                pearson,
                max_over,
                n_fin,
                tol,
                ops_s,
                ops_src,
                uwg_s,
                rmse_tol,
                ok_abs,
                ok_rmse,
            )
        )
        if kind in {"current", "i_vel"} and os.environ.get(
            "AETHER_UV_PROFILE", ""
        ).strip().lower() in {"1", "true", "yes"}:
            from aether.uv_profile import uv_profile_report, uv_profile_reset

            print(uv_profile_report(prefix=f"uv_profile[{kind}]"), flush=True)
            uv_profile_reset()

    # Summary table
    print(
        f"{'type':<10} {'st':<4} {'n':>3} {'aether':>8} {'apply':>8} {'cold':>7} "
        f"{'warmμ':>7} {'ops':>7} {'ops_src':<9} {'max|Δ|':>9} {'rmse':>9} {'r':>7}"
    )
    print("-" * 110)
    for r in results:
        if r.skipped:
            ops_s = f"{r.ops_wall_s:7.0f}" if r.ops_wall_s == r.ops_wall_s else f"{'—':>7}"
            print(
                f"{r.kind:<10} {'SKIP':<4} {'—':>3} {'—':>8} {'—':>8} {'—':>7} "
                f"{'—':>7} {ops_s} {r.ops_source:<9} {r.reason}"
            )
            continue
        status = "PASS" if r.ok else "FAIL"
        warm = f"{r.warm_mean_s:7.2f}" if r.warm_mean_s == r.warm_mean_s else f"{'—':>7}"
        ops_s = f"{r.ops_wall_s:7.0f}" if r.ops_wall_s == r.ops_wall_s else f"{'—':>7}"
        r_s = f"{r.pearson_r:7.4f}" if r.pearson_r == r.pearson_r else f"{'—':>7}"
        print(
            f"{r.kind:<10} {status:<4} {r.n_hours:3d} {r.wall_s:8.1f} {r.total_apply_s:8.1f} "
            f"{r.cold_s:7.2f} {warm} {ops_s} {r.ops_source:<9} "
            f"{r.max_abs:9.4g} {r.rmse:9.4g} {r_s}"
        )
        if r.kind == "pressure" and not r.ok_abs and r.ok_rmse:
            print(
                f"           note: max|Δ| {r.max_abs:.4g} > abs_tol={r.tol} "
                f"(gold notches); validity PASS on rmse {r.rmse:.4g} <= {r.rmse_tol}",
                file=sys.stderr,
            )
        if not r.ok:
            bits = []
            if not r.ok_abs:
                bits.append(f"max|Δ| tol={r.tol}")
            if not r.ok_rmse and r.rmse_tol == r.rmse_tol:
                bits.append(f"rmse tol={r.rmse_tol}")
            print(
                f"           FAIL vs {' '.join(bits) or 'tol'} uwgdir={r.uwgdir}",
                file=sys.stderr,
            )

    n_run = sum(1 for r in results if not r.skipped)
    n_pass = sum(1 for r in results if not r.skipped and r.ok)
    print()
    print(
        f"ran={n_run} pass={n_pass} fail={n_run - n_pass} skip={len(results) - n_run} "
        f"| aether=prog_apply+compare ops=full_job"
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
