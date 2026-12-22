#!/usr/bin/env python3
"""Self-contained GEPS ens.pres H→V remapping timer (Tier-1 vertical UX).

Stages timed:
  1. open FST (boreal-io)
  2. load / slice cube
  3. horizontal weight build (Z → 1° L)
  4. horizontal apply (Mojo CSR; optional SciPy compare)
  5. vertical PRES→PRES via ``to_pressure`` (Tier 1)

Requires local-path GEPS data + ``aether`` + ``boreal-io``.

Install (Science network / pixi)::

    . r.load.dot 
    mkdir -p ~/envs/aether-play && cd ~/envs/aether-play
    pixi init -c https://conda.modular.com/max-nightly \\
              -c  \\
              -c fortiers -c conda-forge
    pixi add aether boreal-io xarray numpy pyarrow
    pixi run python /path/to/aether/scripts/geps_hv_stages.py

From this checkout::

    pixi run -e dev python scripts/geps_hv_stages.py
    pixi run -e dev python scripts/geps_hv_stages.py --compare-scipy
    pixi run -e dev python scripts/geps_hv_stages.py --tier2   # Axis + VerticalRemapper
"""

from __future__ import annotations

from aether.site_config import get as site_get, join as site_join
import argparse
import os
import time
from pathlib import Path

import numpy as np

GEPS_PRES = Path(
    (str(site_join('ops_suites_root', 'geps_20260317/e1/gridpt.usr/prog/ens.pres') or ".cmc-no-site-root"))
)
PREFERRED_STAMP = "2026080512"
NOMVARS = ["TT", "GZ", "HU", "UU", "VV", "ES", "WW", "HR"]
DST_PRES_HPA = [1000.0, 850.0, 700.0, 500.0, 250.0, 100.0]


def select_paths(
    root: Path, stamp: str | None, max_leads: int, max_members: int
) -> tuple[str, list[str]]:
    names = sorted(p.name for p in root.glob("*_*_*") if p.is_file())
    stamps = sorted({n.split("_")[0] for n in names if n.split("_")[0].isdigit()})
    if not stamps:
        return "", []
    use = stamp if stamp and stamp in stamps else (
        PREFERRED_STAMP if PREFERRED_STAMP in stamps else stamps[-1]
    )
    parts = [n.split("_") for n in names if n.startswith(f"{use}_")]
    leads = sorted({p[1] for p in parts})[:max_leads]
    members = sorted({p[2] for p in parts})[:max_members]
    paths = [
        str(root / f"{use}_{lead}_{member}")
        for lead in leads
        for member in members
        if (root / f"{use}_{lead}_{member}").is_file()
    ]
    return use, paths


def apply_with_backend(rg, cube, backend: str):
    prev = os.environ.get("AETHER_APPLY_BACKEND")
    os.environ["AETHER_APPLY_BACKEND"] = backend
    try:
        rg(cube)  # warm
        t0 = time.perf_counter()
        out = rg(cube)
        elapsed = time.perf_counter() - t0
    finally:
        if prev is None:
            os.environ.pop("AETHER_APPLY_BACKEND", None)
        else:
            os.environ["AETHER_APPLY_BACKEND"] = prev
    return out, elapsed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--root", type=Path, default=GEPS_PRES)
    p.add_argument("--stamp", default=None)
    p.add_argument("--max-leads", type=int, default=6)
    p.add_argument("--max-members", type=int, default=2)
    p.add_argument("--n-times", type=int, default=4)
    p.add_argument("--var", default="AirTemp")
    p.add_argument("--dlon", type=float, default=1.0)
    p.add_argument("--dlat", type=float, default=1.0)
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--reuse-weights", action="store_true")
    p.add_argument("--compare-scipy", action="store_true")
    p.add_argument("--skip-vertical", action="store_true")
    p.add_argument(
        "--tier2",
        action="store_true",
        help="Use Axis + VerticalRemapper instead of to_pressure",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if not args.root.is_dir():
        print(f"SKIP: {args.root} not available")
        return 1

    from boreal.io import open_fst

    from aether import Regridder, VerticalRemapper, grids, levels, to_pressure
    from aether import _mojo
    from aether.fst_io import pick_open_dataset

    print(f"aether Mojo kernels: {_mojo.available()}")

    stamp, paths = select_paths(args.root, args.stamp, args.max_leads, args.max_members)
    if not paths:
        print(f"SKIP: no GEPS files under {args.root}")
        return 1

    # 1. open
    t0 = time.perf_counter()
    ds = pick_open_dataset(open_fst(paths, prefer_mojo=True, nomvars=NOMVARS))
    t_open = time.perf_counter() - t0
    print(f"\n[1 open ] stamp={stamp}  files={len(paths)}  {t_open:.2f}s  dims={dict(ds.sizes)}")
    print(f"         grtyp={ds.attrs.get('grtyp')}  vctype={ds.attrs.get('vctype')}")

    names = [
        n for n, da in ds.data_vars.items()
        if da.ndim >= 3 and "grid_mapping_name" not in da.attrs
    ]
    var = args.var if args.var in names else names[0]
    n_times = min(args.n_times, int(ds.sizes.get("time", 1)))
    sel = {"time": slice(0, n_times)}
    if "member" in ds.dims:
        sel["member"] = 0

    # 2. load (full pressure column so dest levels sit in range)
    t1 = time.perf_counter()
    cube = ds[[var]].isel(**sel).load()
    t_load = time.perf_counter() - t1
    print(
        f"[2 load ] {var}  shape={cube[var].shape}  "
        f"{cube[var].nbytes / 2**20:.0f} MiB  {t_load:.2f}s"
    )

    dst = grids.global_latlon(dlon=args.dlon, dlat=args.dlat)
    wkwargs: dict = {}
    if args.weights is not None:
        args.weights.parent.mkdir(parents=True, exist_ok=True)
        wkwargs["filename"] = args.weights
        wkwargs["reuse_weights"] = args.reuse_weights and args.weights.is_file()

    # 3. horizontal build
    t2 = time.perf_counter()
    rg = Regridder(cube, dst, method="bilinear", extrap="undef", **wkwargs)
    t_build = time.perf_counter() - t2
    print(
        f"[3 H build] Z→L {args.dlon}°×{args.dlat}°  "
        f"n_src={rg.weights.n_src} n_dst={rg.weights.n_dst} nnz={rg.weights.nnz}  "
        f"{t_build:.3f}s"
    )

    # 4. horizontal apply
    if args.compare_scipy:
        _, t_scipy = apply_with_backend(rg, cube, "scipy")
        print(f"[4 H apply] SciPy CSR  {t_scipy * 1e3:.1f} ms")
    out_h, t_mojo = apply_with_backend(rg, cube, "mojo")
    print(f"[4 H apply] Mojo  CSR  {t_mojo * 1e3:.1f} ms  shape={out_h[var].shape}")
    if args.compare_scipy:
        print(f"         speedup = {t_scipy / max(t_mojo, 1e-12):.2f}×")

    if args.skip_vertical:
        _summary(t_open, t_load, t_build, t_mojo, None)
        return 0

    src_mb = np.asarray(out_h.vertical.values, dtype=np.float64)
    lo, hi = float(np.nanmin(src_mb)), float(np.nanmax(src_mb))
    dst_mb = [p for p in DST_PRES_HPA if lo <= p <= hi]
    if len(dst_mb) < 2:
        print(f"SKIP vertical: no dest levels in [{lo}, {hi}]")
        return 1

    # 5. vertical — Tier 1 (to_pressure) or Tier 2 (Axis + VerticalRemapper)
    _ = out_h[var].values.sum()
    if args.tier2:
        from aether import Axis

        vr = VerticalRemapper(
            Axis.from_dataarray(out_h[var]),
            levels.pressure_hpa(dst_mb),
            method="linear",
            extrap="clamp",
        )
        remap = vr
        label = "VerticalRemapper (Tier 2)"
    else:
        remap = lambda obj: to_pressure(obj, dst_mb, method="linear", extrap="clamp")
        label = "to_pressure (Tier 1)"

    _ = remap(out_h)  # warm
    t3 = time.perf_counter()
    out_hv = remap(out_h)
    t_v = time.perf_counter() - t3
    print(
        f"[5 V apply] {label}  {src_mb.size} → {len(dst_mb)} levels "
        f"{dst_mb}  {t_v * 1e3:.1f} ms  shape={out_hv[var].shape}"
    )

    # knot check where dest coincides with a source level
    for lev in dst_mb:
        if not np.any(np.isclose(src_mb, lev, atol=0.51)):
            continue
        np.testing.assert_allclose(
            out_hv[var].sel(vertical=lev).values,
            out_h[var].sel(vertical=lev, method="nearest").values,
            rtol=1e-5,
            atol=1e-4,
            equal_nan=True,
        )
        print(f"         knot ok @ {lev:.0f} hPa")

    _summary(t_open, t_load, t_build, t_mojo, t_v)
    return 0


def _summary(
    t_open: float, t_load: float, t_build: float, t_h: float, t_v: float | None
) -> None:
    rows = [
        ("open FST", t_open),
        ("load cube", t_load),
        ("H weight build", t_build),
        ("H apply (Mojo)", t_h),
    ]
    if t_v is not None:
        rows.append(("V apply", t_v))
    total = sum(t for _, t in rows)
    print("\n── stage summary ──")
    for name, t in rows:
        ms = f"{t * 1e3:8.1f} ms" if t < 2 else f"{t:8.3f} s"
        print(f"  {name:16s}  {ms}  ({100 * t / total:5.1f}%)")
    print(f"  {'TOTAL':16s}  {total * 1e3:8.1f} ms" if total < 2 else f"  {'TOTAL':16s}  {total:8.3f} s")


if __name__ == "__main__":
    raise SystemExit(main())
