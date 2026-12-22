#!/usr/bin/env python3
"""N320 before_interp.nc → 0.25° lat/lon NetCDF (MIR matrix + Mojo), with timers."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import xarray as xr

from aether import ReducedGGRegridder
from aether.mir_matrix import DEFAULT_MATRIX_SOURCE


def _compare(aether_ds: xr.Dataset, ref_path: Path, *, max_vars: int | None) -> None:
    t0 = time.perf_counter()
    ref = xr.open_dataset(ref_path)
    print(
        f"[timer] open_ref          {time.perf_counter() - t0:8.2f}s  "
        f"{dict(ref.sizes)}  n_vars={len(ref.data_vars)}"
    )

    common = [v for v in aether_ds.data_vars if v in ref.data_vars]
    if max_vars is not None:
        common = common[: max(0, int(max_vars))]
    if not common:
        print("[compare] no common variables")
        return

    # Poles should be finite on the MIR path; still report full-field stats.
    print(f"[compare] vars={len(common)}  (full field including poles)")
    print(
        f"{'var':12s}  {'rmse':>12s}  {'max|Δ|':>12s}  {'mean|Δ|':>12s}  "
        f"{'finite%':>8s}  {'max|ref|':>12s}"
    )

    t0 = time.perf_counter()
    worst = None
    for name in common:
        a = np.asarray(aether_ds[name].values, dtype=np.float64)
        b = np.asarray(ref[name].values, dtype=np.float64)
        mask = np.isfinite(a) & np.isfinite(b)
        fin = float(mask.mean()) if mask.size else 0.0
        if not mask.any():
            print(f"{name:12s}  {'n/a':>12s}  {'n/a':>12s}  {'n/a':>12s}  {100*fin:7.2f}%")
            continue
        d = a[mask] - b[mask]
        rmse = float(np.sqrt(np.mean(d * d)))
        max_abs = float(np.max(np.abs(d)))
        mean_abs = float(np.mean(np.abs(d)))
        ref_max = float(np.max(np.abs(b[mask])))
        print(
            f"{name:12s}  {rmse:12.6g}  {max_abs:12.6g}  {mean_abs:12.6g}  "
            f"{100 * fin:7.2f}%  {ref_max:12.6g}"
        )
        if worst is None or max_abs > worst[1]:
            worst = (name, max_abs, rmse)

    print(f"[timer] compare           {time.perf_counter() - t0:8.2f}s")
    if worst is not None:
        print(f"[compare] worst max|Δ|: {worst[0]} = {worst[1]:.6g}  (rmse {worst[2]:.6g})")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default="out/before_interp.nc")
    p.add_argument("--output", default="out/before_interp_latlon025_mir.nc")
    p.add_argument(
        "--reference",
        default="out/AIFS_2025033112.nc",
        help="Earthkit/MIR latlon NetCDF to compare against",
    )
    p.add_argument(
        "--matrix-source",
        default=DEFAULT_MATRIX_SOURCE,
        help=(
            "earthkit-regrid inventory directory (index.json + mir_*_linear/); "
            "default from AETHER_MIR_MATRIX_SOURCE"
        ),
    )
    p.add_argument(
        "--weights",
        default="out/n320_to_025_mir.parquet",
        help="Optional Parquet cache of MIR COO weights",
    )
    p.add_argument("--dlon", type=float, default=0.25)
    p.add_argument("--dlat", type=float, default=0.25)
    p.add_argument("--method", default="linear")
    p.add_argument(
        "--native",
        action="store_true",
        help="Use native RG bilinear instead of MIR .npz",
    )
    p.add_argument(
        "--reuse-weights",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Load Parquet weights if present (default: true)",
    )
    p.add_argument(
        "--compare",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Compare output to --reference (default: true; use --no-compare to skip)",
    )
    p.add_argument(
        "--compare-only",
        action="store_true",
        help="Skip remap; compare existing --output NetCDF to --reference",
    )
    p.add_argument(
        "--compare-max-vars",
        type=int,
        default=-1,
        help="Limit number of vars compared (-1 = all)",
    )
    p.add_argument(
        "--skip-write",
        action="store_true",
        help="Remap + compare only; do not write NetCDF",
    )
    args = p.parse_args()

    inp = Path(args.input)
    out = Path(args.output)
    wpath = Path(args.weights)
    ref = Path(args.reference)
    out.parent.mkdir(parents=True, exist_ok=True)
    wpath.parent.mkdir(parents=True, exist_ok=True)

    max_vars = None if args.compare_max_vars < 0 else args.compare_max_vars
    t_all = time.perf_counter()

    if args.compare_only:
        if not out.is_file():
            raise SystemExit(f"--compare-only requires existing output: {out}")
        if not ref.is_file():
            raise SystemExit(f"reference missing: {ref}")
        t0 = time.perf_counter()
        remapped = xr.open_dataset(out)
        print(
            f"[timer] open_output      {time.perf_counter() - t0:8.2f}s  "
            f"{dict(remapped.sizes)}  n_vars={len(remapped.data_vars)}"
        )
        _compare(remapped, ref, max_vars=max_vars)
        print(f"[timer] TOTAL            {time.perf_counter() - t_all:8.2f}s")
        return 0

    reuse = bool(args.reuse_weights) and wpath.is_file()

    t0 = time.perf_counter()
    ds = xr.open_dataset(inp)
    n_vars = len(ds.data_vars)
    sizes = dict(ds.sizes)
    print(f"[timer] open_dataset     {time.perf_counter() - t0:8.2f}s  {sizes}  n_vars={n_vars}")

    t0 = time.perf_counter()
    if args.native:
        rg = ReducedGGRegridder.from_inventory(
            "N320",
            dlon=args.dlon,
            dlat=args.dlat,
            method="bilinear",
            extrap="value",
            filename=wpath,
            reuse_weights=reuse,
        )
        path_kind = "native"
    else:
        rg = ReducedGGRegridder.from_mir_matrix(
            args.matrix_source,
            in_grid="N320",
            out_grid=(args.dlon, args.dlat),
            method=args.method,
            filename=wpath,
            reuse_weights=reuse,
        )
        path_kind = "mir"
    print(
        f"[timer] weights           {time.perf_counter() - t0:8.2f}s  "
        f"path={path_kind}  nnz={rg.weights.nnz}  reuse={reuse}  "
        f"backend={rg.weights.meta.get('backend')}"
    )

    t0 = time.perf_counter()
    remapped = rg(ds)
    print(f"[timer] remap/apply      {time.perf_counter() - t0:8.2f}s  out={dict(remapped.sizes)}")

    if not args.skip_write:
        t0 = time.perf_counter()
        remapped_f64 = remapped.astype(np.float64)
        remapped_f64.to_netcdf(out)
        print(
            f"[timer] to_netcdf        {time.perf_counter() - t0:8.2f}s  "
            f"path={out}  size={out.stat().st_size / 1e9:.2f} GB"
        )
        remapped = remapped_f64

    if args.compare:
        if not ref.is_file():
            print(f"[compare] reference missing: {ref}")
        else:
            _compare(remapped, ref, max_vars=max_vars)

    print(f"[timer] TOTAL            {time.perf_counter() - t_all:8.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
