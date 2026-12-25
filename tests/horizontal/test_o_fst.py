"""Live / CI O-grid (ORCA) remapping tests.

* CI ``O.fstd`` under libgeoref grids (always-on when path exists).
* Optional site7 CIOPS east ocean FST (``-m site7``).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from aether import Regridder, grids
from aether.fst_io import attach_o_lonlat, grid_from_o_fst, load_o_axes_from_fst
from aether.site_config import get as site_get
from aether.site_config import join as site_join

pytestmark = pytest.mark.h0


CI_O = Path(str(site_join("georef_ci_grids", "O.fstd") or ".cmc-no-site-root"))
CIOPS_DIR = Path(
    str(site_join("ops_suites_root", "ciops_east_20260317/forecast/gridpt/prog/ciops") or ".cmc-no-site-root")
)


def _require_ci_o() -> Path:
    if not CI_O.is_file():
        pytest.skip(f"CI O.fstd missing: {CI_O}")
    return CI_O


def test_ci_o_kd_subsample_matches_full():
    """Stride-2 seed KD must not drop cells vs a full-mesh tree on regional L."""
    pytest.importorskip("boreal.io")
    from aether.grids._o_math import build_o_kdtree, nearest_seeds, o_ll_to_xy_from_seeds

    path = _require_ci_o()
    g = grid_from_o_fst(path)
    dst = grids.global_latlon(
        lon_min=-100.0,
        lon_max=20.0,
        lat_min=30.0,
        lat_max=80.0,
        dlon=1.0,
        dlat=1.0,
    )
    t0 = time.perf_counter()
    tree_fast = build_o_kdtree(g.lon, g.lat)  # auto step=2 on this mesh
    t_fast = time.perf_counter() - t0
    assert tree_fast.step == 2
    assert tree_fast.flat_idx is not None
    assert tree_fast.flat_idx.size < g.lon.size

    t0 = time.perf_counter()
    tree_full = build_o_kdtree(g.lon, g.lat, step=1)
    t_full = time.perf_counter() - t0
    assert tree_full.step == 1
    assert tree_full.flat_idx is None

    seeds_f = nearest_seeds(g.lon, g.lat, dst.lon, dst.lat, tree=tree_fast)
    seeds_1 = nearest_seeds(g.lon, g.lat, dst.lon, dst.lat, tree=tree_full)
    fx_f, fy_f = o_ll_to_xy_from_seeds(g.lon, g.lat, dst.lon, dst.lat, seeds_f)
    fx_1, fy_1 = o_ll_to_xy_from_seeds(g.lon, g.lat, dst.lon, dst.lat, seeds_1)
    both = np.isfinite(fx_f) & np.isfinite(fx_1)
    assert both.mean() > 0.99
    assert np.isfinite(fx_f).mean() >= np.isfinite(fx_1).mean() - 1e-6
    np.testing.assert_allclose(fx_f[both], fx_1[both], atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(fy_f[both], fy_1[both], atol=1e-12, rtol=0.0)
    print(f"\n[ci-O kd] step2={t_fast:.3f}s step1={t_full:.3f}s n_tree={tree_fast.flat_idx.size}")


def test_ci_o_fst_axes_and_regrid():
    """Real ORCA mesh from CI ``O.fstd`` → regional L (Mojo ll_to_xy + apply)."""
    pytest.importorskip("boreal.io")
    path = _require_ci_o()
    lon, lat, ni, nj = load_o_axes_from_fst(path)
    assert lon.shape == (nj, ni) == (1021, 1442)
    assert -180.0 <= float(np.nanmin(lon)) <= float(np.nanmax(lon)) <= 180.0
    assert -90.0 <= float(np.nanmin(lat)) <= float(np.nanmax(lat)) <= 90.0

    g = grid_from_o_fst(path)
    assert g.grtyp == "O"
    assert g.shape == (nj, ni)

    # Cover a mid-latitude Atlantic/Europe band of the global ORCA mesh.
    dst = grids.global_latlon(
        lon_min=-100.0,
        lon_max=20.0,
        lat_min=30.0,
        lat_max=80.0,
        dlon=1.0,
        dlat=1.0,
    )
    field = np.cos(np.deg2rad(g.lat)) * np.sin(np.deg2rad(g.lon))

    t0 = time.perf_counter()
    _ = g.ll_to_xy(dst.lon, dst.lat)  # warm KD cache + Mojo
    t_warm = time.perf_counter() - t0

    t0 = time.perf_counter()
    fx, fy = g.ll_to_xy(dst.lon, dst.lat)
    t_ll = time.perf_counter() - t0
    assert np.isfinite(fx).mean() > 0.9
    tree = getattr(g, "_o_kdtree", None)
    assert tree is not None and getattr(tree, "step", 1) == 2

    t0 = time.perf_counter()
    rg = Regridder(g, dst, method="bilinear", extrap="undef")
    t_build = time.perf_counter() - t0
    t0 = time.perf_counter()
    out = rg(field)
    t_apply = time.perf_counter() - t0

    assert out.shape == dst.shape
    assert np.isfinite(out).sum() > 0.5 * out.size
    # Cached KD + Mojo cell map should be competitive with other curvilinear paths.
    assert t_ll < 1.0, f"cached ll_to_xy too slow: {t_ll:.3f}s (warm={t_warm:.3f}s)"
    assert t_warm < 2.0, f"warm (KD+first map) too slow: {t_warm:.3f}s"
    assert t_apply < 0.5, f"apply too slow: {t_apply:.3f}s"
    assert t_build < 5.0, f"build too slow: {t_build:.3f}s"
    print(
        f"\n[ci-O] warm={t_warm:.3f}s ll={t_ll:.3f}s "
        f"build={t_build:.3f}s apply={t_apply:.3f}s "
        f"finite={np.isfinite(out).mean():.3f}"
    )


@pytest.mark.site7
def test_ciops_east_o_to_l_live():
    """Live CIOPS-East ocean FST (grtyp O) → regional L."""
    pytest.importorskip("boreal.io")
    if not CIOPS_DIR.is_dir():
        pytest.skip(f"{CIOPS_DIR} not available")
    files = sorted(p for p in CIOPS_DIR.iterdir() if p.is_file() and not p.name.startswith("."))
    if not files:
        pytest.skip("no CIOPS FST files")
    path = files[0]

    from boreal.io import open_fst

    from aether.fst_io import pick_open_dataset
    from aether.grid import Grid

    t0 = time.perf_counter()
    datasets = open_fst(str(path), prefer_mojo=True, nomvars=["TM", "SSH"], chunks=False)
    t_open = time.perf_counter() - t0
    assert datasets
    ds = pick_open_dataset(datasets)
    assert str(ds.attrs.get("grtyp", "")).strip().upper() == "O"
    ds = attach_o_lonlat(ds, path=path)
    g = Grid.from_dataset(ds)
    assert g.grtyp == "O"

    var = None
    da = None
    for name, candidate in ds.data_vars.items():
        if candidate.ndim >= 2 and "grid_mapping_name" not in candidate.attrs:
            var = name
            da = candidate
            break
    assert var is not None and da is not None
    # Drop leading singleton / select first level of extra dims.
    while da.ndim > 2:
        dim0 = da.dims[0]
        da = da.isel({dim0: 0})
    field = np.asarray(da.values, dtype=np.float64)
    if field.shape != g.shape:
        if field.T.shape == g.shape:
            field = field.T
        else:
            raise AssertionError(f"field {field.shape} vs grid {g.shape}")

    dst = grids.global_latlon(
        lon_min=float(np.nanmin(g.lon)) - 1.0,
        lon_max=float(np.nanmax(g.lon)) + 1.0,
        lat_min=float(np.nanmin(g.lat)) - 1.0,
        lat_max=float(np.nanmax(g.lat)) + 1.0,
        dlon=0.25,
        dlat=0.25,
    )
    # Cap dest size for CI time budget.
    if dst.size > 80_000:
        dst = grids.global_latlon(
            lon_min=float(np.nanmin(g.lon)),
            lon_max=float(np.nanmax(g.lon)),
            lat_min=float(np.nanmin(g.lat)),
            lat_max=float(np.nanmax(g.lat)),
            dlon=0.5,
            dlat=0.5,
        )

    t0 = time.perf_counter()
    rg = Regridder(g, dst, method="bilinear", extrap="undef")
    t_build = time.perf_counter() - t0
    t0 = time.perf_counter()
    out = rg(field)
    t_apply = time.perf_counter() - t0

    assert out.shape == dst.shape
    assert np.isfinite(out).sum() > 100
    assert t_apply < 1.0, f"apply too slow: {t_apply:.3f}s"
    print(
        f"\n[ciops-O] file={path.name} open={t_open:.2f}s "
        f"src={g.shape} dst={dst.shape} build={t_build:.3f}s "
        f"apply={t_apply:.3f}s finite={np.isfinite(out).mean():.3f}"
    )
