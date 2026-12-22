#!/usr/bin/env python3
"""Temporary GEPS before/after regrid gallery (native | remapped | dest mesh).

Opens the same GEPS ``ens.pres`` stamp used by ``tests/test_geps_ens_pres.py``,
remaps with Mojo CSR, and writes one gallery-style triptych PNG per
(variable, time, member, vertical level).

Destinations: global lat/lon (``--dst L``) or polar stereo (``--dst N`` / ``S``).

Full product for the trimmed open (~8 vars × 41 times × 2 members × 36 levels)
is on the order of **~23 000** panels — expect hours of wall / tens of GB.
Start with ``--preview``.

Examples::

    # Quick subset (~128 panels → L)
    pixi run -e dev python scripts/geps_regrid_gallery.py --preview

    # 1000/500/250 hPa → north polar stereo
    pixi run -e dev python scripts/geps_regrid_gallery.py --preview \\
        --dst N --levels 1000,500,250 --force

    # Everything in the trimmed stamp open
    pixi run -e dev python scripts/geps_regrid_gallery.py --yes --force

    # Custom slice
    pixi run -e dev python scripts/geps_regrid_gallery.py --yes \\
        --vars AirTemp,WindU --max-times 8 --levels 1000,500,250 --members 000
"""

from __future__ import annotations

from aether.site_config import get as site_get, join as site_join
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np

GEPS_PRES = Path(
    (str(site_join('ops_suites_root', 'geps_20260317/e1/gridpt.usr/prog/ens.pres') or ".cmc-no-site-root"))
)
PREFERRED_STAMP = "2026080512"
NOMVARS = ["TT", "GZ", "HU", "UU", "VV", "ES", "WW", "HR"]
DEFAULT_OUT = Path("out/geps_regrid_gallery")


def _select_paths(
    stamp: Optional[str],
    *,
    max_leads: int,
    max_members: int,
) -> tuple[str, list[str]]:
    names = sorted(p.name for p in GEPS_PRES.glob("*_*_*") if p.is_file())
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
        str(GEPS_PRES / f"{use}_{lead}_{member}")
        for lead in leads
        for member in members
        if (GEPS_PRES / f"{use}_{lead}_{member}").is_file()
    ]
    return use, paths


def _cube_vars(ds) -> list[str]:
    return [
        name
        for name, da in ds.data_vars.items()
        if da.ndim >= 3 and "grid_mapping_name" not in da.attrs
    ]


def _slug(parts: Iterable[Any]) -> str:
    raw = "_".join(str(p).replace(" ", "").replace(":", "") for p in parts)
    return "".join(c if c.isalnum() or c in "-_." else "-" for c in raw)


def _fmt_time(val) -> str:
    import pandas as pd

    try:
        return pd.Timestamp(val).isoformat(timespec="minutes")
    except Exception:
        return str(val)


def _fmt_level(lev) -> str:
    try:
        v = float(lev)
        if abs(v - round(v)) < 1e-6:
            return f"{int(round(v))}hPa"
        return f"{v:g}hPa"
    except Exception:
        return str(lev)


def _resolve_level_indices(vertical, levels: Sequence[float], *, atol: float = 0.51):
    """Map requested hPa values → unique vertical indices (nearest within ``atol``)."""
    lev = np.asarray(vertical, dtype=np.float64).reshape(-1)
    idxs: list[int] = []
    for want in levels:
        diffs = np.abs(lev - float(want))
        j = int(np.argmin(diffs))
        if float(diffs[j]) > atol:
            raise ValueError(
                f"no vertical level near {want:g} hPa "
                f"(nearest={float(lev[j]):g}, Δ={float(diffs[j]):g})"
            )
        if j not in idxs:
            idxs.append(j)
    return idxs, [float(lev[j]) for j in idxs]


def _make_dst(dst_kind: str, *, dlon: float, dlat: float, ps_ni: int, ps_nj: int):
    """Build destination Grid: ``L`` global latlon, or ``N``/``S`` polar stereo."""
    from aether import grids
    from aether.grid import Grid

    kind = str(dst_kind).strip().upper()
    if kind == "L":
        g = grids.global_latlon(dlon=dlon, dlat=dlat)
        label = f"global_latlon(dlon={dlon}, dlat={dlat})"
        return g, label
    if kind in {"N", "S"}:
        # Old-style ig packing: pole near domain centre, ~50 km at 60°N.
        # pi=pj ≈ ni/2 → ig1=ig2 = round(10 * (ni+1)/2); d60=50_000 → ig4=500.
        pi = (ps_ni + 1) * 0.5
        pj = (ps_nj + 1) * 0.5
        ig1 = int(round(pj * 10.0))
        ig2 = int(round(pi * 10.0))
        ig3 = 0  # dgrw = 0°
        ig4 = 500  # d60 = 50 km
        g = Grid.from_rpn(kind, ps_ni, ps_nj, ig1=ig1, ig2=ig2, ig3=ig3, ig4=ig4)
        label = (
            f"Grid.from_rpn({kind!r}, {ps_ni}, {ps_nj}, "
            f"ig1={ig1}, ig2={ig2}, ig3={ig3}, ig4={ig4})"
        )
        return g, label
    raise ValueError(f"unknown --dst {dst_kind!r}; use L, N, or S")


# Per-process grids (set by pool initializer). Reconstructing Grid from lon/lat
# alone drops x_axis/y_axis and breaks cartopy mesh drawing (empty Point GEOS).
_WORKER: dict[str, Any] = {}


def _pool_init(src_grid, dst_grid, src_label: str, dst_label: str) -> None:
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ["AETHER_KD_WORKERS"] = "1"
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[var] = "1"
    import matplotlib

    matplotlib.use("Agg")
    _WORKER["src_grid"] = src_grid
    _WORKER["dst_grid"] = dst_grid
    _WORKER["src_label"] = src_label
    _WORKER["dst_label"] = dst_label


def _plot_worker(payload: dict) -> dict:
    """Plot one level panel; grids come from ``_pool_init``."""
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from aether.viz import plot_regrid_triptych

    png = Path(payload["png"])
    if png.is_file() and not payload.get("force"):
        return {"png": str(png), "status": "skip", "key": payload["key"]}

    try:
        plot_regrid_triptych(
            np.asarray(payload["native"], dtype=np.float32),
            np.asarray(payload["regrid"], dtype=np.float32),
            src_grid=_WORKER["src_grid"],
            dst_grid=_WORKER["dst_grid"],
            out=png,
            sources={
                "src": _WORKER["src_label"],
                "dst": _WORKER["dst_label"],
            },
            extra=payload.get("extra") or {},
            mesh_stride_src=payload.get("mesh_src", 48),
            mesh_stride_dst=payload.get("mesh_dst", 24),
            info_table=True,
        )
        plt.close("all")
        return {"png": str(png), "status": "ok", "key": payload["key"]}
    except Exception as exc:  # noqa: BLE001
        plt.close("all")
        return {
            "png": str(png),
            "status": "error",
            "key": payload["key"],
            "error": f"{type(exc).__name__}: {exc}",
        }


def _write_index(out_dir: Path, keys: list[str], latest: dict[str, dict]) -> Path:
    from aether.gallery import write_gallery_html

    return write_gallery_html(
        out_dir / "index.html",
        keys=keys,
        latest=latest,
        ncols=3,
        title="GEPS ens.pres regrid gallery (temporary)",
    )


def _drain(
    futures: list,
    pending_meta: dict,
    latest: dict,
    manifest: Path,
    counters: dict,
    n_panels: int,
    t_plot0: float,
) -> None:
    done = next(as_completed(futures))
    futures.remove(done)
    meta = pending_meta.pop(done)
    rec = done.result()
    status = rec.get("status", "error")
    meta["status"] = status
    if status == "error":
        meta["error"] = rec.get("error", "")
        counters["failed"] += 1
    elif status == "skip":
        counters["skipped"] += 1
    else:
        counters["plotted"] += 1
    latest[meta["key"]] = meta
    with manifest.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(meta) + "\n")
    done_n = counters["plotted"] + counters["skipped"] + counters["failed"]
    if done_n % 25 == 0 or done_n == n_panels:
        elapsed = time.perf_counter() - t_plot0
        rate = done_n / max(elapsed, 1e-6)
        eta = (n_panels - done_n) / max(rate, 1e-6)
        print(
            f"[geps-gallery] {done_n}/{n_panels} "
            f"ok={counters['plotted']} skip={counters['skipped']} "
            f"err={counters['failed']} rate={rate:.2f}/s eta={eta/60:.1f}m",
            flush=True,
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stamp", default=PREFERRED_STAMP)
    p.add_argument("--out", type=Path, default=None, help="Default: out/geps_regrid_gallery[_ps]")
    p.add_argument("--dlon", type=float, default=1.0)
    p.add_argument("--dlat", type=float, default=1.0)
    p.add_argument(
        "--dst",
        default="L",
        help="Destination grid: L (global latlon), N or S (polar stereo)",
    )
    p.add_argument("--ps-ni", type=int, default=180, help="Polar stereo ni")
    p.add_argument("--ps-nj", type=int, default=180, help="Polar stereo nj")
    p.add_argument("--max-leads", type=int, default=6)
    p.add_argument("--max-members-files", type=int, default=2)
    p.add_argument("--vars", default="", help="Comma CF names (default: all 3-D)")
    p.add_argument("--members", default="", help="Comma member ids (default: all)")
    p.add_argument("--max-times", type=int, default=0, help="0 = all times")
    p.add_argument(
        "--levels",
        default="",
        help="Comma hPa levels (e.g. 1000,500,250). Default: first --max-levels",
    )
    p.add_argument("--max-levels", type=int, default=0, help="0 = all levels (if no --levels)")
    p.add_argument(
        "--preview",
        action="store_true",
        help="4 vars × 4 times × member000; levels from --levels or first 8",
    )
    p.add_argument("--workers", type=int, default=4, help="Plot process workers")
    p.add_argument("--force", action="store_true")
    p.add_argument("--yes", action="store_true", help="Allow >500 panels")
    args = p.parse_args(list(argv) if argv is not None else None)

    if not GEPS_PRES.is_dir():
        print(f"ERROR: {GEPS_PRES} not available")
        return 1

    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("AETHER_APPLY_BACKEND", "mojo")

    from boreal.io import open_fst

    from aether import Regridder
    from aether.fst_io import pick_open_dataset

    stamp, paths = _select_paths(
        args.stamp, max_leads=args.max_leads, max_members=args.max_members_files
    )
    if not paths:
        print("ERROR: no ens.pres files found")
        return 1

    print(f"[geps-gallery] stamp={stamp} files={len(paths)}")
    t0 = time.perf_counter()
    ds = pick_open_dataset(open_fst(paths, prefer_mojo=True, nomvars=NOMVARS))
    t_open = time.perf_counter() - t0
    print(f"[geps-gallery] open {t_open:.2f}s  dims={dict(ds.sizes)}")

    names = _cube_vars(ds)
    level_hpa: Optional[list[float]] = None
    if args.levels.strip():
        level_hpa = [float(x) for x in args.levels.split(",") if x.strip()]

    if args.preview:
        names = names[:4]
        member_ids = [str(ds.member.values[0])]
        n_times = min(4, int(ds.sizes["time"]))
        if level_hpa is None:
            level_hpa = [
                float(ds.vertical.values[k])
                for k in range(min(8, int(ds.sizes["vertical"])))
            ]
    else:
        if args.vars.strip():
            want = {v.strip() for v in args.vars.split(",") if v.strip()}
            names = [n for n in names if n in want]
        member_ids = (
            [m.strip() for m in args.members.split(",") if m.strip()]
            if args.members.strip()
            else [str(m) for m in ds.member.values]
        )
        n_times = (
            int(ds.sizes["time"])
            if args.max_times <= 0
            else min(args.max_times, int(ds.sizes["time"]))
        )
        if level_hpa is None:
            n_lev = (
                int(ds.sizes["vertical"])
                if args.max_levels <= 0
                else min(args.max_levels, int(ds.sizes["vertical"]))
            )
            level_hpa = [float(ds.vertical.values[k]) for k in range(n_lev)]

    member_ids = [m for m in member_ids if m in set(map(str, ds.member.values))]
    if not names or not member_ids or not level_hpa:
        print("ERROR: empty var/member/level selection")
        return 1

    try:
        level_idxs, level_vals = _resolve_level_indices(ds.vertical.values, level_hpa)
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 1
    n_levels = len(level_idxs)

    n_panels = len(names) * n_times * len(member_ids) * n_levels
    print(
        f"[geps-gallery] plan: vars={names}\n"
        f"  members={member_ids}  times={n_times}  "
        f"levels={[ _fmt_level(v) for v in level_vals ]}\n"
        f"  panels={n_panels}"
    )
    if n_panels > 500 and not args.yes and not args.preview:
        print(
            "[geps-gallery] large job — re-run with --yes, "
            "or shrink with --preview / --max-times / --levels."
        )
        return 2

    try:
        dst, dst_label = _make_dst(
            args.dst,
            dlon=args.dlon,
            dlat=args.dlat,
            ps_ni=args.ps_ni,
            ps_nj=args.ps_nj,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 1

    out_dir = args.out
    if out_dir is None:
        suffix = "" if str(args.dst).upper() == "L" else f"_{str(args.dst).lower()}"
        out_dir = Path(f"out/geps_regrid_gallery{suffix}")
    panels_dir = out_dir / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "manifest.jsonl"
    if args.force and manifest.is_file():
        manifest.unlink()

    probe = ds[[names[0]]].isel(time=0, member=0, vertical=level_idxs[0]).load()
    t1 = time.perf_counter()
    rg = Regridder(probe, dst, method="bilinear", extrap="undef")
    t_build = time.perf_counter() - t1
    print(
        f"[geps-gallery] dst={dst.grtyp} {dst.nx}×{dst.ny}  {dst_label}\n"
        f"[geps-gallery] weights nnz={rg.weights.nnz}  "
        f"n_src={rg.weights.n_src} n_dst={rg.weights.n_dst}  build={t_build:.3f}s"
    )

    src_label = f"GEPS ens.pres {stamp}"
    mesh_src = 48
    mesh_dst = 12 if str(dst.grtyp).upper() in {"N", "S"} else 24

    keys: list[str] = []
    latest: dict[str, dict] = {}
    counters = {"plotted": 0, "skipped": 0, "failed": 0}
    t_plot0 = time.perf_counter()
    workers = max(1, int(args.workers))

    import multiprocessing as mp

    # spawn: avoid cartopy/GEOS state inherited from a parent that already plotted
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_pool_init,
        initargs=(rg.grid_in, dst, src_label, dst_label),
    ) as pool:
        futures: list = []
        pending_meta: dict = {}

        for var in names:
            for member in member_ids:
                mem_idx = list(map(str, ds.member.values)).index(member)
                for ti in range(n_times):
                    t_load0 = time.perf_counter()
                    cube = (
                        ds[[var]]
                        .isel(time=ti, member=mem_idx, vertical=level_idxs)
                        .load()
                    )
                    t_load = time.perf_counter() - t_load0
                    t_app0 = time.perf_counter()
                    out = rg(cube)
                    t_apply = time.perf_counter() - t_app0
                    time_str = _fmt_time(cube.time.values)
                    print(
                        f"[geps-gallery] remap {var} member={member} "
                        f"time[{ti}]={time_str} levels={n_levels}  "
                        f"load={t_load:.2f}s apply={t_apply*1e3:.1f}ms",
                        flush=True,
                    )

                    lev_coords = [cube.vertical.values[k] for k in range(n_levels)]
                    native_all = np.asarray(cube[var].values, dtype=np.float32)
                    regrid_all = np.asarray(out[var].values, dtype=np.float32)
                    while native_all.ndim > 3:
                        native_all = np.squeeze(native_all)
                        regrid_all = np.squeeze(regrid_all)
                    if native_all.ndim == 2:
                        native_all = native_all[np.newaxis, ...]
                        regrid_all = regrid_all[np.newaxis, ...]

                    for ki, lev in enumerate(lev_coords):
                        key = f"{var}/m{member}/t{time_str}/lev{_fmt_level(lev)}"
                        slug = _slug(
                            [var, f"m{member}", f"t{ti}", f"k{ki}", _fmt_level(lev)]
                        )
                        png = panels_dir / f"{slug}.png"
                        keys.append(key)
                        payload = {
                            "key": key,
                            "png": str(png),
                            "force": bool(args.force),
                            "native": np.ascontiguousarray(native_all[ki]),
                            "regrid": np.ascontiguousarray(regrid_all[ki]),
                            "extra": {
                                "var": var,
                                "member": member,
                                "time": time_str,
                                "level": _fmt_level(lev),
                                "method": "bilinear",
                                "dst": str(dst.grtyp),
                            },
                            "mesh_src": mesh_src,
                            "mesh_dst": mesh_dst,
                        }
                        fut = pool.submit(_plot_worker, payload)
                        futures.append(fut)
                        pending_meta[fut] = {
                            "key": key,
                            "slug": slug,
                            "png": f"panels/{slug}.png",
                            "var": var,
                            "member": member,
                            "time": time_str,
                            "level": _fmt_level(lev),
                            "method": "bilinear",
                            "dst": str(dst.grtyp),
                        }
                        while len(futures) >= workers * 3:
                            _drain(
                                futures,
                                pending_meta,
                                latest,
                                manifest,
                                counters,
                                n_panels,
                                t_plot0,
                            )

        while futures:
            _drain(
                futures,
                pending_meta,
                latest,
                manifest,
                counters,
                n_panels,
                t_plot0,
            )

    html = _write_index(out_dir, keys, latest)
    elapsed = time.perf_counter() - t_plot0
    print(
        f"[geps-gallery] done in {elapsed:.1f}s  "
        f"ok={counters['plotted']} skip={counters['skipped']} "
        f"err={counters['failed']}  → {html}"
    )
    return 0 if counters["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
