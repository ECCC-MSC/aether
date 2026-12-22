#!/usr/bin/env python3
"""Stage-timer + cProfile for GitLab #40 (Interp* / Coriolis aether setup).

Reproduces boreal-postproc SPEEDUPS fixture shapes without importing postproc::

    pixi run -e dev python scripts/profile_issue40_setup.py
"""

from __future__ import annotations

from aether.site_config import get as site_get, join as site_join
import cProfile
import io
import os
import pstats
import time
from pathlib import Path

import numpy as np

SPOOKI = Path(os.environ.get("SPOOKI_DIR", (site_get('spooki_dir') or ".cmc-no-site-root")))
STUFF = SPOOKI / "pluginsRelatedStuff"


def _timer():
    return time.perf_counter()


def _pct(part: float, total: float) -> str:
    if total <= 0:
        return "n/a"
    return f"{100.0 * part / total:5.1f}%"


def _open_cube(path: Path):
    from boreal.io import open_fst

    obj = open_fst(path)
    if isinstance(obj, list):
        if not obj:
            raise RuntimeError(f"open_fst returned empty list for {path}")
        return obj[0]
    return obj


def profile_coriolis(repeats: int = 5) -> dict[str, float]:
    from aether import Grid

    fst = STUFF / "CoriolisParameter" / "testsFiles" / "UUVVTT_fileSrc.std"
    ds = _open_cube(fst)
    # Warm import paths.
    _ = Grid.from_dataset(ds)

    times = {
        "from_dataset": 0.0,
        "lat_access": 0.0,
        "sin_formula": 0.0,
    }
    for _ in range(repeats):
        t0 = _timer()
        g = Grid.from_dataset(ds)
        times["from_dataset"] += _timer() - t0
        t1 = _timer()
        lat = np.asarray(g.lat, dtype=np.float64)
        times["lat_access"] += _timer() - t1
        t2 = _timer()
        _ = 2.0 * 7.292115e-5 * np.sin(np.deg2rad(lat))
        times["sin_formula"] += _timer() - t2

    for k in times:
        times[k] /= repeats
    times["total"] = sum(times.values())
    times["shape"] = g.lat.shape  # type: ignore[assignment]
    times["grtyp"] = g.grtyp  # type: ignore[assignment]
    return times


def profile_interp_grid(repeats: int = 3) -> dict[str, float]:
    from aether import Grid, Regridder
    from aether.rpn_grids import encode_ps_ig_params

    fst = (
        STUFF
        / "InterpolationHorizontalGrid"
        / "testsFiles"
        / "4panneaux_input4_fileSrc.std"
    )
    ds = _open_cube(fst)
    # Bench uses TYPE_N 191×141, p=79,117,57150,21
    ni, nj = 191, 141
    ig1, ig2, ig3, ig4 = encode_ps_ig_params("N", 79.0, 117.0, 57150.0, 21.0)
    dst = Grid.from_rpn("N", ni, nj, ig1=ig1, ig2=ig2, ig3=ig3, ig4=ig4)

    # Resolve first field cube-like Dataset (open_fst may return Dataset or dict).
    if hasattr(ds, "data_vars"):
        cube = ds
    else:
        cube = next(iter(ds.values())) if isinstance(ds, dict) else ds

    # Warm.
    _ = Regridder(cube, dst, method="bilinear", extrap="nearest")

    times = {
        "from_dataset_src": 0.0,
        "regridder_ctor": 0.0,
        "first_apply": 0.0,
    }
    field = None
    for name in ("TT", "AirTemp", "UU", "WindU", "VV", "GZ"):
        if name in cube:
            field = cube[name]
            break
    if field is None:
        # First numeric data_var.
        for name, da in cube.data_vars.items():
            if np.issubdtype(da.dtype, np.floating):
                field = da
                break
    assert field is not None

    for _ in range(repeats):
        t0 = _timer()
        src_g = Grid.from_dataset(cube)
        times["from_dataset_src"] += _timer() - t0
        t1 = _timer()
        rg = Regridder(src_g, dst, method="bilinear", extrap="nearest")
        times["regridder_ctor"] += _timer() - t1
        t2 = _timer()
        _ = rg(field)
        times["first_apply"] += _timer() - t2

    for k in ("from_dataset_src", "regridder_ctor", "first_apply"):
        times[k] /= repeats
    times["total"] = (
        times["from_dataset_src"] + times["regridder_ctor"] + times["first_apply"]
    )
    times["n_src"] = int(src_g.size)  # type: ignore[assignment]
    times["n_dst"] = int(dst.size)  # type: ignore[assignment]
    times["src_grtyp"] = src_g.grtyp  # type: ignore[assignment]
    times["backend"] = getattr(rg.weights, "meta", {}).get("backend", "?")  # type: ignore[assignment]
    return times


def profile_interp_point(repeats: int = 5) -> dict[str, float]:
    from aether import Grid, Regridder

    fst = (
        STUFF
        / "InterpolationHorizontalPoint"
        / "testsFiles"
        / "4panneaux_input4_fileSrc.std"
    )
    ds = _open_cube(fst)
    if hasattr(ds, "data_vars"):
        cube = ds
    else:
        cube = next(iter(ds.values())) if isinstance(ds, dict) else ds

    lon = np.array([-75.0, -70.0], dtype=np.float64)
    lat = np.array([45.0, 50.0], dtype=np.float64)
    dst = Grid.from_lonlat(lon[None, :], lat[None, :], grtyp="Y")

    field = None
    for name in ("TT", "AirTemp", "UU", "WindU", "VV", "GZ"):
        if name in cube:
            field = cube[name]
            break
    if field is None:
        for name, da in cube.data_vars.items():
            if np.issubdtype(da.dtype, np.floating):
                field = da
                break
    assert field is not None

    _ = Regridder(cube, dst, method="bilinear", extrap="nearest")

    times = {
        "from_dataset_src": 0.0,
        "from_lonlat_dst": 0.0,
        "regridder_ctor": 0.0,
        "first_apply": 0.0,
    }
    for _ in range(repeats):
        t0 = _timer()
        src_g = Grid.from_dataset(cube)
        times["from_dataset_src"] += _timer() - t0
        t1 = _timer()
        dst2 = Grid.from_lonlat(lon[None, :], lat[None, :], grtyp="Y")
        times["from_lonlat_dst"] += _timer() - t1
        t2 = _timer()
        rg = Regridder(src_g, dst2, method="bilinear", extrap="nearest")
        times["regridder_ctor"] += _timer() - t2
        t3 = _timer()
        _ = rg(field)
        times["first_apply"] += _timer() - t3

    for k in (
        "from_dataset_src",
        "from_lonlat_dst",
        "regridder_ctor",
        "first_apply",
    ):
        times[k] /= repeats
    times["total"] = sum(
        times[k]
        for k in (
            "from_dataset_src",
            "from_lonlat_dst",
            "regridder_ctor",
            "first_apply",
        )
    )
    times["n_src"] = int(src_g.size)  # type: ignore[assignment]
    times["n_dst"] = int(dst.size)  # type: ignore[assignment]
    times["backend"] = getattr(rg.weights, "meta", {}).get("backend", "?")  # type: ignore[assignment]
    return times


def _print_stage_table(title: str, times: dict) -> None:
    print(f"\n=== {title} ===")
    meta_keys = {
        "total",
        "shape",
        "grtyp",
        "n_src",
        "n_dst",
        "src_grtyp",
        "backend",
    }
    total = float(times.get("total", 0.0))
    print(f"meta: {{{', '.join(f'{k}={times[k]!r}' for k in sorted(times) if k in meta_keys and k != 'total')}}}")
    print(f"{'stage':28s} {'ms':>10s} {'%wall':>8s}")
    stages = [(k, v) for k, v in times.items() if k not in meta_keys and isinstance(v, float)]
    stages.sort(key=lambda kv: -kv[1])
    for k, v in stages:
        print(f"{k:28s} {1000.0 * v:10.3f} {_pct(v, total):>8s}")
    print(f"{'TOTAL':28s} {1000.0 * total:10.3f} {'100.0%':>8s}")


def _cprofile_top(label: str, fn, n: int = 20) -> None:
    pr = cProfile.Profile()
    pr.enable()
    fn()
    pr.disable()
    buf = io.StringIO()
    stats = pstats.Stats(pr, stream=buf).sort_stats("cumulative")
    stats.print_stats(n)
    print(f"\n--- cProfile top {n}: {label} ---")
    print(buf.getvalue())


def main() -> None:
    print(f"SPOOKI_DIR={SPOOKI}")
    print(f"host={os.uname().nodename}")

    cor = profile_coriolis()
    _print_stage_table("Coriolis (Grid.from_dataset → lat)", cor)

    ihg = profile_interp_grid()
    _print_stage_table("InterpHorizontalGrid (Regridder N 191×141)", ihg)

    ihp = profile_interp_point()
    _print_stage_table("InterpHorizontalPoint (2 stations)", ihp)

    # One cProfile each on cold-ish path (single call after imports warm).
    from aether import Grid, Regridder
    from aether.rpn_grids import encode_ps_ig_params

    ds_c = _open_cube(STUFF / "CoriolisParameter" / "testsFiles" / "UUVVTT_fileSrc.std")

    def _cor_once():
        g = Grid.from_dataset(ds_c)
        _ = np.asarray(g.lat)

    _cprofile_top("Coriolis from_dataset", _cor_once)

    ds_i = _open_cube(
        STUFF
        / "InterpolationHorizontalGrid"
        / "testsFiles"
        / "4panneaux_input4_fileSrc.std"
    )
    cube = ds_i if hasattr(ds_i, "data_vars") else next(iter(ds_i.values()))
    ig = encode_ps_ig_params("N", 79.0, 117.0, 57150.0, 21.0)
    dst = Grid.from_rpn("N", 191, 141, ig1=ig[0], ig2=ig[1], ig3=ig[2], ig4=ig[3])
    field = None
    for name in ("TT", "AirTemp", "UU", "WindU", "GZ"):
        if name in cube:
            field = cube[name]
            break
    if field is None:
        field = next(iter(cube.data_vars.values()))

    def _ihg_once():
        rg = Regridder(cube, dst, method="bilinear", extrap="nearest")
        _ = rg(field)

    _cprofile_top("IHG Regridder+apply", _ihg_once)

    lon = np.array([-75.0, -70.0])
    lat = np.array([45.0, 50.0])
    dst_y = Grid.from_lonlat(lon[None, :], lat[None, :], grtyp="Y")

    def _ihp_once():
        rg = Regridder(cube, dst_y, method="bilinear", extrap="nearest")
        _ = rg(field)

    _cprofile_top("IHP Regridder+apply", _ihp_once)


if __name__ == "__main__":
    main()
