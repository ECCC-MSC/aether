"""GEPS e1 ens.pres live remapping (requires local-path).

Opens one forecast stamp of the ops ensemble pressure cube, then remaps a
multi-time / multi-level / multi-variable float32 slice with both apply
backends so SciPy CSR and Mojo CSR can be compared.

Optional chain: horizontal ``Regridder`` (Z→L) then vertical
``VerticalRemapper`` / ``to_pressure`` (pressure→pressure) from the Dataset.

Run with ``-s`` to see the printed dimensions and timings::

    pixi run -e dev pytest tests/test_geps_ens_pres.py -m site7 -s

Skip the H→V chain (keeps the SciPy↔Mojo apply tests only)::

    pixi run -e dev pytest tests/test_geps_ens_pres.py -m site7 -s \\
        -k 'not horizontal_then_vertical'
"""

from __future__ import annotations

from aether.site_config import get as site_get, join as site_join
import os
import time
from pathlib import Path
import numpy as np
import pytest

pytest.importorskip("boreal.io")

GEPS_PRES = Path(
    (str(site_join('ops_suites_root', 'geps_20260317/e1/gridpt.usr/prog/ens.pres') or ".cmc-no-site-root"))
)
# Prefer the stamp from the ops example; fall back to the newest available.
PREFERRED_STAMP = "2026080512"
# FST nomvars → AirTemp, GeopotentialHeight, SpecificHumidity, WindU, WindV,
# DewPointDepression, VerticalVelocity, RelativeHumidity.
NOMVARS = ["TT", "GZ", "HU", "UU", "VV", "ES", "WW", "HR"]
# Opening all 357 files of a stamp costs ~45s; a lead/member subset keeps the
# same dim structure (time × member × vertical) for ~10s.
MAX_LEADS = 6
MAX_MEMBERS = 2
# Remapped slice: keep the cube big enough to exercise multi-RHS CSR.
N_TIMES = 4
N_LEVELS = 8
N_VARS = 4
# Standard pressure targets for the optional H→V chain (hPa / mb).
DST_PRES_HPA = np.array([1000.0, 850.0, 700.0, 500.0, 250.0, 100.0], dtype=np.float64)

def _select_paths() -> tuple[str, list[str]]:
    names = sorted(
        p.name for p in GEPS_PRES.glob("*_*_*") if p.is_file()
    )
    stamps = sorted({n.split("_")[0] for n in names if n.split("_")[0].isdigit()})
    if not stamps:
        return "", []
    stamp = PREFERRED_STAMP if PREFERRED_STAMP in stamps else stamps[-1]
    parts = [n.split("_") for n in names if n.startswith(f"{stamp}_")]
    leads = sorted({p[1] for p in parts})[:MAX_LEADS]
    members = sorted({p[2] for p in parts})[:MAX_MEMBERS]
    paths = [
        str(GEPS_PRES / f"{stamp}_{lead}_{member}")
        for lead in leads
        for member in members
    ]
    return stamp, [p for p in paths if Path(p).is_file()]


@pytest.fixture(scope="module")
def geps_pres_dataset():
    if not GEPS_PRES.is_dir():
        pytest.skip(f"{GEPS_PRES} not available")
    stamp, paths = _select_paths()
    if not paths:
        pytest.skip("no GEPS ens.pres files found")

    from boreal.io import open_fst

    from aether.fst_io import pick_open_dataset

    t0 = time.perf_counter()
    datasets = open_fst(paths, prefer_mojo=True, nomvars=NOMVARS)
    t_open = time.perf_counter() - t0
    assert datasets
    ds = pick_open_dataset(datasets)

    print(f"\n[geps] stamp={stamp}  files={len(paths)}  open={t_open:.2f}s")
    print(f"[geps] dataset dims: {dict(ds.sizes)}")
    print(f"[geps] grtyp={ds.attrs.get('grtyp')} vctype={ds.attrs.get('vctype')}")
    for name, da in ds.data_vars.items():
        if da.ndim >= 3:
            print(f"[geps]   {name}: dims={da.dims} shape={da.shape} {da.dtype}")
    return ds


def _cube_vars(ds) -> list[str]:
    return [
        name
        for name, da in ds.data_vars.items()
        if da.ndim >= 3 and "grid_mapping_name" not in da.attrs
    ]


def _apply_with_backend(rg, cube, backend: str):
    prev = os.environ.get("AETHER_APPLY_BACKEND")
    os.environ["AETHER_APPLY_BACKEND"] = backend
    try:
        rg(cube)  # warm caches (CSR conversion, touched mask)
        t0 = time.perf_counter()
        out = rg(cube)
        elapsed = time.perf_counter() - t0
    finally:
        if prev is None:
            os.environ.pop("AETHER_APPLY_BACKEND", None)
        else:
            os.environ["AETHER_APPLY_BACKEND"] = prev
    return out, elapsed


@pytest.mark.site7
def test_geps_ens_pres_multi_var_scipy_vs_mojo(geps_pres_dataset):
    from aether import Regridder, grids

    ds = geps_pres_dataset
    for dim in ("vertical", "time", "member"):
        assert dim in ds.dims, f"missing dim {dim} in {dict(ds.sizes)}"
    assert ds.attrs.get("grtyp") == "Z"

    names = _cube_vars(ds)
    assert len(names) >= 2, f"expected several 3-D variables, got {names}"
    names = names[:N_VARS]

    n_times = min(N_TIMES, int(ds.sizes["time"]))
    n_levels = min(N_LEVELS, int(ds.sizes["vertical"]))
    cube = ds[names].isel(
        time=slice(0, n_times), member=0, vertical=slice(0, n_levels)
    )

    t0 = time.perf_counter()
    cube = cube.load()
    t_load = time.perf_counter() - t0

    n_fields_per_var = n_times * n_levels
    mb = sum(cube[n].nbytes for n in names) / 2**20
    print(f"\n[geps] slice dims: {dict((k, int(v)) for k, v in cube.sizes.items())}")
    print(
        f"[geps] vars={names}\n"
        f"[geps] fields/var={n_fields_per_var} "
        f"total_fields={n_fields_per_var * len(names)} "
        f"in-memory={mb:.0f} MiB  load={t_load:.2f}s"
    )

    dst = grids.global_latlon(dlon=1.0, dlat=1.0)
    t1 = time.perf_counter()
    rg = Regridder(cube, dst, method="bilinear", extrap="undef")
    t_build = time.perf_counter() - t1
    print(
        f"[geps] weights: n_src={rg.weights.n_src} n_dst={rg.weights.n_dst} "
        f"nnz={rg.weights.nnz}  build={t_build:.3f}s"
    )

    out_scipy, t_scipy = _apply_with_backend(rg, cube, "scipy")
    out_mojo, t_mojo = _apply_with_backend(rg, cube, "mojo")

    speedup = t_scipy / t_mojo if t_mojo > 0 else float("inf")
    print(
        f"[geps] apply scipy CSR : {t_scipy * 1e3:8.1f} ms\n"
        f"[geps] apply mojo  CSR : {t_mojo * 1e3:8.1f} ms\n"
        f"[geps] speedup         : {speedup:6.2f}x"
    )

    for name in names:
        assert out_mojo[name].shape == (n_times, n_levels, *dst.shape)
        assert out_mojo[name].dtype == np.float32
        np.testing.assert_allclose(
            out_mojo[name].values,
            out_scipy[name].values,
            rtol=1e-5,
            atol=1e-5,
            equal_nan=True,
        )
        finite = np.isfinite(out_mojo[name].values)
        assert finite.mean() > 0.5


@pytest.mark.site7
def test_geps_ens_pres_full_column_mojo(geps_pres_dataset):
    """Single variable, every pressure level — deepest multi-RHS cube."""
    from aether import Regridder, grids

    ds = geps_pres_dataset
    names = _cube_vars(ds)
    var = "AirTemp" if "AirTemp" in names else names[0]
    n_levels = int(ds.sizes["vertical"])
    cube = ds[[var]].isel(time=0, member=0).load()

    print(f"\n[geps] full column: var={var} levels={n_levels} shape={cube[var].shape}")

    dst = grids.global_latlon(dlon=1.0, dlat=1.0)
    rg = Regridder(cube, dst, method="bilinear", extrap="undef")
    out_scipy, t_scipy = _apply_with_backend(rg, cube, "scipy")
    out_mojo, t_mojo = _apply_with_backend(rg, cube, "mojo")
    print(
        f"[geps] apply scipy CSR : {t_scipy * 1e3:8.1f} ms\n"
        f"[geps] apply mojo  CSR : {t_mojo * 1e3:8.1f} ms\n"
        f"[geps] speedup         : {t_scipy / max(t_mojo, 1e-12):6.2f}x"
    )

    assert out_mojo[var].shape == (n_levels, *dst.shape)
    np.testing.assert_allclose(
        out_mojo[var].values,
        out_scipy[var].values,
        rtol=1e-5,
        atol=1e-5,
        equal_nan=True,
    )


@pytest.mark.site7
@pytest.mark.parametrize(
    "do_vertical",
    [False, True],
    ids=["horizontal-only", "horizontal-then-vertical"],
)
def test_geps_ens_pres_chain_from_dataset(geps_pres_dataset, do_vertical):
    """Dataset → horizontal Regridder → optional VerticalRemapper pressure remap.

    Demonstrates Dataset-native glue: leading dims through ``Regridder``, then
    (when enabled) Tier-1 ``to_pressure``.
    """
    from aether import Regridder, grids, to_pressure

    ds = geps_pres_dataset
    assert str(ds.attrs.get("vctype", "")).upper() == "PRESSURE"

    names = _cube_vars(ds)
    var = "AirTemp" if "AirTemp" in names else names[0]
    n_times = min(N_TIMES, int(ds.sizes["time"]))
    # Use the full pressure column so dest levels sit inside the source range.
    cube = ds[[var]].isel(time=slice(0, n_times), member=0).load()

    dst = grids.global_latlon(dlon=1.0, dlat=1.0)
    print(
        f"\n[geps-chain] start ds: {var} dims={dict(cube.sizes)} "
        f"vctype={ds.attrs.get('vctype')} "
        f"vertical[0..2]={[float(v) for v in cube.vertical.values[:3]]}..."
    )

    t0 = time.perf_counter()
    rg = Regridder(cube, dst, method="bilinear", extrap="undef")
    out_h, t_h = _apply_with_backend(rg, cube, "mojo")
    t_build = time.perf_counter() - t0 - t_h
    print(
        f"[geps-chain] horizontal Z→L: build+warm≈{t_build:.3f}s  "
        f"apply={t_h * 1e3:.1f} ms  shape={out_h[var].shape}"
    )
    assert "vertical" in out_h.dims
    assert out_h[var].shape[-2:] == dst.shape

    if not do_vertical:
        finite = np.isfinite(out_h[var].values)
        assert finite.mean() > 0.5
        return

    src_mb = np.asarray(out_h.vertical.values, dtype=np.float64)
    # Keep dest levels that fall inside the opened source range.
    lo, hi = float(np.nanmin(src_mb)), float(np.nanmax(src_mb))
    dst_mb = DST_PRES_HPA[(DST_PRES_HPA >= lo) & (DST_PRES_HPA <= hi)]
    assert dst_mb.size >= 2, f"no DST_PRES_HPA in [{lo}, {hi}]"

    # Warm Mojo planar path + page in the remapped cube (same pattern as H apply).
    _ = out_h[var].values.sum()
    _ = to_pressure(out_h, dst_mb, method="linear", extrap="clamp")
    t1 = time.perf_counter()
    out_hv = to_pressure(out_h, dst_mb, method="linear", extrap="clamp")
    t_v = time.perf_counter() - t1
    print(
        f"[geps-chain] vertical PRES→PRES: {src_mb.size} → {dst_mb.size} levels "
        f"({[float(x) for x in dst_mb]})  apply={t_v * 1e3:.1f} ms  "
        f"shape={out_hv[var].shape}"
    )

    np.testing.assert_allclose(out_hv.vertical.values, dst_mb, atol=0.0)
    assert out_hv[var].shape == (n_times, dst_mb.size, *dst.shape)
    finite = np.isfinite(out_hv[var].values)
    assert finite.mean() > 0.5

    # Knot check: dest levels that match a source level recover that slab.
    for lev in dst_mb:
        if not np.any(np.isclose(src_mb, lev, atol=0.51)):
            continue
        src_slab = out_h[var].sel(vertical=lev, method="nearest").values
        dst_slab = out_hv[var].sel(vertical=lev).values
        np.testing.assert_allclose(
            dst_slab, src_slab, rtol=1e-5, atol=1e-4, equal_nan=True
        )
