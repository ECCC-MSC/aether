"""H0: Dataset UU/VV via apply_uv and extrap=nearest."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from aether import Regridder, grids
from aether.grid import Grid
from aether.methods import Extrap, Method, normalize_extrap
from aether.uv import apply_uv

pytestmark = pytest.mark.h0


def test_extrap_nearest_enum_distinct_from_method_maximum():
    assert normalize_extrap("nearest") is Extrap.NEAREST
    assert normalize_extrap("NEAREST") is Extrap.NEAREST
    assert normalize_extrap("nearestneighbour") is Extrap.NEAREST
    assert Extrap.NEAREST is not Method.NEAREST
    assert Extrap.MAXIMUM is not Method.MAXIMUM
    assert Extrap.MAXIMUM.value == "maximum"
    assert Extrap.NEAREST.value == "nearest"


def _l_pair():
    src = grids.global_latlon(
        lon_min=-30.0, lon_max=30.0, lat_min=20.0, lat_max=60.0, dlon=3.0, dlat=3.0
    )
    dst = grids.global_latlon(
        lon_min=-28.0, lon_max=28.0, lat_min=22.0, lat_max=58.0, dlon=3.0, dlat=3.0
    )
    return src, dst


def test_dataset_uu_vv_l_to_l_matches_apply_uv():
    src, dst = _l_pair()
    rg = Regridder(src, dst, method="bilinear", extrap="undef")
    uu = np.cos(np.deg2rad(src.lat)) * np.sin(np.deg2rad(src.lon))
    vv = np.sin(np.deg2rad(src.lat))
    ds = xr.Dataset(
        {
            "UU": (("y", "x"), uu),
            "VV": (("y", "x"), vv),
            "TT": (("y", "x"), np.ones(src.shape)),
        },
        coords={"lon": (("y", "x"), src.lon), "lat": (("y", "x"), src.lat)},
    )
    out = rg(ds)
    u_uv, v_uv = apply_uv(rg.weights, src, dst, uu, vv, mode="interpuv")
    both = np.isfinite(out["UU"].values) & np.isfinite(u_uv)
    assert both.mean() > 0.8
    np.testing.assert_allclose(out["UU"].values[both], u_uv[both], atol=1e-8, rtol=0.0)
    np.testing.assert_allclose(out["VV"].values[both], v_uv[both], atol=1e-8, rtol=0.0)
    assert "TT" in out
    # L→L geographic: apply_uv ≈ identity rotation vs scalar components
    u_s = rg(uu)
    v_s = rg(vv)
    both_s = np.isfinite(out["UU"].values) & np.isfinite(u_s)
    np.testing.assert_allclose(out["UU"].values[both_s], u_s[both_s], atol=1e-8)
    np.testing.assert_allclose(out["VV"].values[both_s], v_s[both_s], atol=1e-8)


def test_extrap_nearest_all_finite_vs_undef_nan():
    src = grids.global_latlon(
        lon_min=-10.0, lon_max=10.0, lat_min=40.0, lat_max=50.0, dlon=1.0, dlat=1.0
    )
    dst = grids.global_latlon(
        lon_min=-20.0, lon_max=20.0, lat_min=30.0, lat_max=60.0, dlon=2.0, dlat=2.0
    )
    field = np.ones(src.shape)
    out_n = Regridder(src, dst, method="bilinear", extrap="nearest")(field)
    out_u = Regridder(src, dst, method="bilinear", extrap="undef")(field)
    assert np.isfinite(out_n).all()
    assert np.isnan(out_u).any()


def test_dataset_fst_nomvar_uv_and_wd_skipped():
    src, dst = _l_pair()
    rg = Regridder(src, dst, method="bilinear", extrap="undef")
    uu = np.ones(src.shape)
    vv = np.zeros(src.shape)
    ds = xr.Dataset(
        {
            "u_wind": (("y", "x"), uu, {"fst_nomvar": "UU"}),
            "v_wind": (("y", "x"), vv, {"fst_nomvar": "VV"}),
            "WD": (("y", "x"), np.full(src.shape, 90.0), {"fst_nomvar": "WD"}),
        }
    )
    out = rg(ds)
    assert "u_wind" in out and "v_wind" in out
    assert "WD" not in out
    u_uv, v_uv = rg.apply_uv(uu, vv)
    both = np.isfinite(out["u_wind"].values) & np.isfinite(u_uv)
    np.testing.assert_allclose(out["u_wind"].values[both], u_uv[both], atol=1e-10)


def test_y_dest_point_row_uv():
    src = grids.global_latlon(
        lon_min=-5.0, lon_max=5.0, lat_min=44.0, lat_max=46.0, dlon=1.0, dlat=1.0
    )
    lon = np.array([[0.0, 1.0, 2.0]])
    lat = np.array([[45.0, 45.0, 45.0]])
    dst = Grid.from_lonlat(lon, lat, grtyp="Y")
    rg = Regridder(src, dst, method="bilinear", extrap="nearest")
    uu = np.ones(src.shape)
    vv = np.zeros(src.shape)
    ds = xr.Dataset({"UU": (("y", "x"), uu), "VV": (("y", "x"), vv)})
    out = rg(ds)
    assert out["UU"].shape == (1, 3)
    assert np.isfinite(out["UU"].values).all()
    u_uv, v_uv = rg.apply_uv(uu, vv)
    np.testing.assert_allclose(out["UU"].values, u_uv, atol=1e-10)
    np.testing.assert_allclose(out["VV"].values, v_uv, atol=1e-10)
