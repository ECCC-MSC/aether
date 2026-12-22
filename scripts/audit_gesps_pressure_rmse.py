#!/usr/bin/env python3
"""Diagnose GESPS pressure (PN) RMSE structure vs ops gold.

Coastal/deep split, peak-excluded RMSE, and knob bisects (uwgdir/mixt/nsprd).

Usage::

    pixi run -e dev python scripts/audit_gesps_pressure_rmse.py
    pixi run -e dev python scripts/audit_gesps_pressure_rmse.py --ip2 3,24,47
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))


def _coastal_mask(ocean: np.ndarray, n: int = 4) -> np.ndarray:
    """True on wet cells within ``n`` 4-neighbor steps of land (BTMY fringe)."""
    from scipy.ndimage import binary_dilation

    wet = np.asarray(ocean, dtype=bool)
    land = ~wet
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    near_land = binary_dilation(land, structure=cross, iterations=max(1, int(n)))
    return wet & near_land


def _rmse(a: np.ndarray, b: np.ndarray, mask: np.ndarray, *, halo: int = 2) -> float:
    m = np.asarray(mask, dtype=bool).copy()
    if halo > 0 and m.shape[0] > 2 * halo:
        m[:halo, :] = False
        m[-halo:, :] = False
    if halo > 0 and m.shape[1] > 2 * halo:
        m[:, :halo] = False
        m[:, -halo:] = False
    fin = m & np.isfinite(a) & np.isfinite(b)
    if not np.any(fin):
        return float("nan")
    d = np.asarray(a, dtype=np.float64)[fin] - np.asarray(b, dtype=np.float64)[fin]
    return float(np.sqrt(np.mean(d * d)))


def _max_abs(a: np.ndarray, b: np.ndarray, mask: np.ndarray, *, halo: int = 2) -> float:
    m = np.asarray(mask, dtype=bool).copy()
    if halo > 0 and m.shape[0] > 2 * halo:
        m[:halo, :] = False
        m[-halo:, :] = False
    if halo > 0 and m.shape[1] > 2 * halo:
        m[:, :halo] = False
        m[:, -halo:] = False
    fin = m & np.isfinite(a) & np.isfinite(b)
    if not np.any(fin):
        return float("nan")
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64)[fin] - np.asarray(b, dtype=np.float64)[fin])))


def _stats(
    pred: np.ndarray,
    gold: np.ndarray,
    ocean: np.ndarray,
    coast: np.ndarray,
    *,
    halo: int = 2,
) -> Dict[str, float]:
    deep = ocean & ~coast
    absd = np.abs(pred.astype(np.float64) - gold.astype(np.float64))
    core = ocean & ~(absd > 40.0)
    return {
        "rmse_all": _rmse(pred, gold, ocean, halo=halo),
        "rmse_core": _rmse(pred, gold, core, halo=halo),
        "rmse_coast": _rmse(pred, gold, coast, halo=halo),
        "rmse_deep": _rmse(pred, gold, deep, halo=halo),
        "max_all": _max_abs(pred, gold, ocean, halo=halo),
        "n_gt40": float(np.nansum((absd > 40.0) & ocean)),
        "n_ocean": float(np.sum(ocean)),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    from support.gesps_interp import (
        TYPE_NOMS,
        build_yy_scalar,
        default_uwgdir_for,
        fixture_paths,
        keys_for_nomvar,
        load_btmy_mask,
        load_field,
        load_typvar_mask,
    )
    from support.parity_harness import compare_fields

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ip2", default="3,24,47", help="Comma-separated ip2 hours")
    p.add_argument("--halo", type=int, default=2)
    p.add_argument("--coast-width", type=int, default=4)
    args = p.parse_args(list(argv) if argv is not None else None)

    os.environ.setdefault("AETHER_APPLY_BACKEND", "mojo")
    paths = fixture_paths("pressure")
    nom = TYPE_NOMS["pressure"][0]
    uwg = default_uwgdir_for("pressure")
    ocean = load_btmy_mask(paths["grid"])
    coast = _coastal_mask(ocean, n=args.coast_width)
    want = {int(x) for x in str(args.ip2).split(",") if x.strip()}
    gk = set(keys_for_nomvar(paths["gold"], nom))
    keys = [k for k in keys_for_nomvar(paths["src"], nom) if k in gk and k.ip2 in want]
    keys = sorted(keys, key=lambda k: k.ip2)
    if not keys:
        print("no keys for requested ip2", sorted(want))
        return 1

    configs: List[Tuple[str, Optional[Path], int]] = [
        ("uwgdir_nsprd4", uwg, 4),
        ("uwgdir_nsprd0", uwg, 0),
        ("mixt_nsprd4", None, 4),
        ("mixt_nsprd0", None, 0),
    ]
    # Build remappers once
    rgs = {
        name: build_yy_scalar(
            paths["src"],
            paths["grid"],
            nsprd=nsprd,
            method="mixt",
            uwgdir=uwgdir,
        )
        for name, uwgdir, nsprd in configs
    }

    print(
        f"{'cfg':<16} {'ip2':>4} {'rmse':>8} {'core':>8} {'coast':>8} {'deep':>8} "
        f"{'max':>8} {'n>40':>6} {'r':>7}"
    )
    print("-" * 90)
    for key in keys:
        src = load_field(paths["src"], nom, key)
        src_wet = load_typvar_mask(paths["src"], nom, key)
        gold = load_field(paths["gold"], nom, key)
        gold_wet = load_typvar_mask(paths["gold"], nom, key)
        cmp_mask = ocean if gold_wet is None else (ocean & gold_wet)
        for name, _, _ in configs:
            pred = rgs[name](src, src_mask=src_wet)
            st = _stats(pred, gold, cmp_mask, coast & cmp_mask, halo=args.halo)
            rep = compare_fields(
                np.where(cmp_mask, pred, np.nan),
                np.where(cmp_mask, gold, np.nan),
                halo=args.halo,
            )
            print(
                f"{name:<16} {key.ip2:4d} {st['rmse_all']:8.4f} {st['rmse_core']:8.4f} "
                f"{st['rmse_coast']:8.4f} {st['rmse_deep']:8.4f} {st['max_all']:8.3f} "
                f"{int(st['n_gt40']):6d} {rep.pearson_r:7.5f}"
            )
        print()

    # Default-path residual percentiles for worst hour
    worst = max(keys, key=lambda k: k.ip2)
    src = load_field(paths["src"], nom, worst)
    gold = load_field(paths["gold"], nom, worst)
    pred = rgs["uwgdir_nsprd4"](src)
    absd = np.abs(pred.astype(np.float64) - gold.astype(np.float64))
    fin = ocean & np.isfinite(absd)
    vals = absd[fin]
    pct = np.percentile(vals, [50, 90, 99, 99.9, 99.99])
    print(f"uwgdir_nsprd4 ip2={worst.ip2} |Δ| percentiles (ocean):")
    print(
        f"  p50={pct[0]:.4f} p90={pct[1]:.4f} p99={pct[2]:.4f} "
        f"p99.9={pct[3]:.4f} p99.99={pct[4]:.4f} max={vals.max():.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
