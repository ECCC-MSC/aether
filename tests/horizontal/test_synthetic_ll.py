"""Synthetic L→L regrid tests."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from aether import Regridder, grids
from aether.grid import Grid

pytestmark = pytest.mark.h0

def _ll_field(ny=36, nx=72, dlon=5.0, dlat=5.0):
    lon = -180.0 + dlon * np.arange(nx)
    lat = -90.0 + dlat * np.arange(ny)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    # Smooth field: cos(lat)*sin(lon)
    data = np.cos(np.deg2rad(lat2d)) * np.sin(np.deg2rad(lon2d))
    ds = xr.Dataset(
        {"TT": (("y", "x"), data)},
        coords={"lon": (("y", "x"), lon2d), "lat": (("y", "x"), lat2d)},
        attrs={"grtyp": "L"},
    )
    return ds


def test_lon_axis_0_360_to_minus180_query():
    """CMC rlon 0…360 must map correctly when dest lon is [-180, 180)."""
    from aether.grid import _rectilinear_ll_to_xy
    import numpy as np

    # Source axis like GDPS rlon
    x_axis = np.linspace(0.0, 360.0, 37)  # 10°
    y_axis = np.linspace(-90.0, 90.0, 19)
    lon_q = np.array([-180.0, -90.0, 0.0, 90.0, 179.0])
    lat_q = np.zeros(5)
    fx, fy = _rectilinear_ll_to_xy(lon_q, lat_q, x_axis, y_axis, periodic=True)
    # -180° ≡ 180° ≡ index of 180 on 0…360 axis → 18
    np.testing.assert_allclose(fx[0], 18.0, atol=1e-6)
    np.testing.assert_allclose(fx[2], 0.0, atol=1e-6)  # 0°
    np.testing.assert_allclose(fx[3], 9.0, atol=1e-6)  # 90°
    assert np.all(np.isfinite(fx))


def test_lon_axis_minus180_178_seam_query():
    """Global L axes (-180…178) must map queries in the 178…180 gap."""
    from aether.grid import _rectilinear_ll_to_xy

    x_axis = -180.0 + 2.0 * np.arange(180)
    y_axis = -90.0 + 2.0 * np.arange(91)
    lon_q = np.array([179.5, -179.5, 178.0])
    lat_q = np.array([45.0, 45.0, 45.0])
    fx, fy = _rectilinear_ll_to_xy(lon_q, lat_q, x_axis, y_axis, periodic=True)
    assert np.all(np.isfinite(fx))
    # 179.5 sits between last (178→idx 179) and first (-180≡180→idx 0)
    assert 179.0 < fx[0] < 180.0
    np.testing.assert_allclose(fx[2], 179.0, atol=1e-6)


def test_wrapped_ab_lon_axis_ll_to_xy():
    """A/B-style axes 0.5…179.5/−179.5…−0.5 must not collapse west lons to fx=0."""
    from aether.grid import _rectilinear_ll_to_xy

    # 360-point axis matching CMC B storage after wrap_longitude
    x_axis = np.concatenate(
        [np.arange(0.5, 180.0, 1.0), np.arange(-179.5, 0.0, 1.0)]
    )
    y_axis = np.linspace(-90.0, 90.0, 19)
    assert x_axis.size == 360
    lons = np.array([-90.0, 0.0, 90.0, 179.0, -179.0])
    lats = np.zeros(5)
    fx, fy = _rectilinear_ll_to_xy(lons, lats, x_axis, y_axis, periodic=True)
    assert np.all(np.isfinite(fx))
    # lon -90 → near storage index 269 (x=-90.5)
    np.testing.assert_allclose(fx[0], 269.5, atol=0.6)
    # lon 0° sits on the seam between x[-1]=-0.5 and x[0]=0.5 → idx ≈ 359.5
    assert fx[1] > 358.0 or fx[1] < 1.0
    np.testing.assert_allclose(fx[2], 89.5, atol=0.6)
    np.testing.assert_allclose(fx[4], 180.5, atol=0.6)  # -179 ~ -179.5


def test_l_to_n_dateline_no_undef():
    """L→N bilinear must fill dateline columns (periodic lon wrap)."""
    src = grids.global_latlon(dlon=2.0, dlat=2.0)
    # Small polar-ish dest spanning the dateline
    lon = np.linspace(170.0, 190.0, 21)
    lon = np.where(lon > 180.0, lon - 360.0, lon)
    lat = np.linspace(60.0, 85.0, 11)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    dst = Grid(lon2d, lat2d, grtyp="Y")
    field = np.cos(np.deg2rad(src.lat)) * np.sin(np.deg2rad(src.lon))
    out = Regridder(src, dst, method="bilinear", extrap="undef")(field)
    assert np.isfinite(out).all()
    truth = np.cos(np.deg2rad(dst.lat)) * np.sin(np.deg2rad(dst.lon))
    assert float(np.max(np.abs(out - truth))) < 5e-3

def test_identity_regrid():
    ds = _ll_field()
    src = Grid.from_dataset(ds)
    dst = Grid.from_dataset(ds)
    rg = Regridder(src, dst, method="bilinear", extrap="value")
    out = rg(ds["TT"])
    assert out.shape == ds["TT"].shape
    err = np.nanmax(np.abs(out.values - ds["TT"].values))
    assert err < 1e-10


def test_downsample_bilinear():
    ds = _ll_field(ny=37, nx=73, dlon=5.0, dlat=5.0)
    dst = grids.global_latlon(dlon=10.0, dlat=10.0)
    rg = Regridder(ds, dst, method="bilinear", extrap="value")
    out = rg(ds)
    assert "TT" in out
    assert out["TT"].shape[-2:] == dst.shape
    assert float(np.nanmax(out.lon)) <= 180.0
    assert float(np.nanmin(out.lon)) >= -180.0


def test_parquet_roundtrip(tmp_path):
    ds = _ll_field()
    dst = grids.global_latlon(dlon=10.0, dlat=10.0)
    path = tmp_path / "w.parquet"
    rg = Regridder(ds, dst, method="bilinear", filename=path, extrap="value")
    assert path.is_file()
    rg2 = Regridder(ds, dst, method="bilinear", filename=path, reuse_weights=True)
    a = rg(ds["TT"]).values
    b = rg2(ds["TT"]).values
    np.testing.assert_allclose(a, b, equal_nan=True)


def test_reuse_weights_rejects_different_dest_bbox(tmp_path):
    """Same nx/ny dest, different geographic window → WeightError, not silent remap."""
    from aether.errors import WeightError

    ds = _ll_field(ny=37, nx=73, dlon=5.0, dlat=5.0)
    dst_a = grids.global_latlon(lon_min=-180, lon_max=180, dlon=10.0, dlat=10.0)
    dst_b = grids.global_latlon(lon_min=-90, lon_max=90, lat_min=0, lat_max=90, dlon=10.0, dlat=10.0)
    path = tmp_path / "w.parquet"
    Regridder(ds, dst_a, method="nearest", filename=path, extrap="value")
    with pytest.raises(WeightError, match="fingerprint|geometry|mismatch"):
        Regridder(ds, dst_b, method="nearest", filename=path, reuse_weights=True)


def test_reuse_weights_accepts_matching_fingerprint(tmp_path):
    ds = _ll_field()
    dst = grids.global_latlon(dlon=10.0, dlat=10.0)
    path = tmp_path / "w.parquet"
    rg = Regridder(ds, dst, method="bilinear", filename=path, extrap="value")
    rg2 = Regridder(ds, dst, method="bilinear", filename=path, reuse_weights=True)
    np.testing.assert_allclose(rg(ds["TT"]).values, rg2(ds["TT"]).values, equal_nan=True)


def test_reuse_weights_rejects_shifted_wms_mesh(tmp_path):
    from aether.errors import WeightError
    from aether.grid import Grid

    ds = _ll_field(ny=37, nx=73, dlon=5.0, dlat=5.0)
    west, east, south, north = -100.0, -60.0, 40.0, 60.0
    w, h = 32, 32
    xs_edge = np.linspace(west, east, w)
    ys_edge = np.linspace(north, south, h)  # image row 0 = north
    xx_e, yy_e = np.meshgrid(xs_edge, ys_edge)
    dx = (east - west) / w
    dy = (north - south) / h
    xs_c = west + dx * (np.arange(w) + 0.5)
    ys_c = north + dy * (np.arange(h) + 0.5)
    xx_c, yy_c = np.meshgrid(xs_c, ys_c)
    dst_edge = Grid(lon=xx_e, lat=yy_e, grtyp="L")
    dst_centre = Grid(lon=xx_c, lat=yy_c, grtyp="L")
    path = tmp_path / "w.parquet"
    Regridder(ds, dst_edge, method="nearest", filename=path, extrap="undef")
    with pytest.raises(WeightError, match="fingerprint|geometry|mismatch"):
        Regridder(ds, dst_centre, method="nearest", filename=path, reuse_weights=True)


def test_nearest_and_cubic():
    ds = _ll_field()
    dst = grids.global_latlon(dlon=10.0, dlat=10.0)
    for method in ("nearest", "cubic", "linear"):
        rg = Regridder(ds, dst, method=method, extrap="value")
        out = rg(ds["TT"])
        assert np.isfinite(out.values).any()


def test_numpy_apply_path():
    ds = _ll_field()
    dst = grids.global_latlon(dlon=20.0, dlat=20.0)
    rg = Regridder(ds, dst, method="bilinear", extrap="value")
    arr = rg(ds["TT"].values)
    assert arr.shape == dst.shape
