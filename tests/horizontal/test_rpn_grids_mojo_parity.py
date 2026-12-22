"""H0: Mojo ↔ NumPy rpn_grids projection parity (atol 1e-12)."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from aether import _mojo
from aether import rpn_grids as rg

pytestmark = [
    pytest.mark.h0,
    pytest.mark.skipif(not _mojo.available(), reason="Mojo kernels unavailable"),
]

_ATOL = 1e-12


def _numpy_only():
    return patch.object(_mojo, "available", return_value=False)


@pytest.fixture(autouse=True)
def _reload_mojo():
    _mojo._reload()
    assert hasattr(_mojo._load(), "geographic_to_rotated_egrid")


def test_geographic_to_rotated_egrid_parity():
    poles = (48.0, -70.0, 0.0, 250.0)
    rng = np.random.default_rng(1)
    lat = rng.uniform(20.0, 70.0, size=(40, 50))
    lon = rng.uniform(-120.0, -40.0, size=(40, 50))
    with _numpy_only():
        rlat_np, rlon_np = rg.geographic_to_rotated_egrid(*poles, lat, lon)
    rlat_mj, rlon_mj = _mojo.geographic_to_rotated_egrid(*poles, lat, lon)
    np.testing.assert_allclose(rlat_mj, rlat_np, atol=_ATOL, rtol=0.0)
    np.testing.assert_allclose(rlon_mj, rlon_np, atol=_ATOL, rtol=0.0)


def test_geographic_to_rotated_identity_short_circuit():
    lat = np.linspace(10.0, 50.0, 20)
    lon = np.linspace(-30.0, 30.0, 20)
    rlat, rlon = rg.geographic_to_rotated_egrid(0.0, 180.0, 0.0, 270.0, lat, lon)
    np.testing.assert_allclose(rlat, lat, atol=_ATOL, rtol=0.0)
    np.testing.assert_allclose(rlon, rg.wrap_longitude(lon), atol=_ATOL, rtol=0.0)


def test_rotated_egrid_to_lonlat_mesh_parity():
    poles = (48.0, -70.0, 0.0, 250.0)
    rlat = np.linspace(-10.0, 10.0, 25)
    rlon = np.linspace(-20.0, 20.0, 30)
    with _numpy_only():
        lat_np, lon_np = rg.rotated_egrid_to_lonlat(*poles, rlat, rlon)
    lat_mj, lon_mj = _mojo.rotated_egrid_to_lonlat(*poles, rlat, rlon)
    np.testing.assert_allclose(lat_mj, lat_np, atol=_ATOL, rtol=0.0)
    np.testing.assert_allclose(lon_mj, lon_np, atol=_ATOL, rtol=0.0)


def test_rotated_egrid_to_lonlat_pointwise_parity():
    poles = (48.0, -70.0, 0.0, 250.0)
    rng = np.random.default_rng(2)
    rlat = rng.uniform(-15.0, 15.0, size=200)
    rlon = rng.uniform(-25.0, 25.0, size=200)
    with _numpy_only():
        lat_np, lon_np = rg.rotated_egrid_to_lonlat(*poles, rlat, rlon)
    lat_mj, lon_mj = _mojo.rotated_egrid_to_lonlat(*poles, rlat, rlon)
    np.testing.assert_allclose(lat_mj, lat_np, atol=_ATOL, rtol=0.0)
    np.testing.assert_allclose(lon_mj, lon_np, atol=_ATOL, rtol=0.0)


@pytest.mark.parametrize("grtyp", ["N", "S"])
def test_ps_ll_to_xy_parity(grtyp):
    rng = np.random.default_rng(3)
    if grtyp == "N":
        lat = rng.uniform(20.0, 85.0, size=300)
    else:
        lat = rng.uniform(-85.0, -20.0, size=300)
    lon = rng.uniform(-180.0, 180.0, size=300)
    kw = dict(pi=50.5, pj=60.5, d60=5000.0, dlon=0.0, grtyp=grtyp)
    with _numpy_only():
        fx_np, fy_np = rg.ps_ll_to_xy(lat, lon, **kw)
    fx_mj, fy_mj = _mojo.ps_ll_to_xy(lat, lon, **kw)
    both = np.isfinite(fx_np) & np.isfinite(fx_mj)
    assert both.mean() > 0.95
    np.testing.assert_allclose(fx_mj[both], fx_np[both], atol=_ATOL, rtol=0.0)
    np.testing.assert_allclose(fy_mj[both], fy_np[both], atol=_ATOL, rtol=0.0)


def test_ps_ll_to_xy_opposite_pole_inf():
    # N-hemisphere grid, south pole → non-finite (inf and/or nan from inf*0).
    with _numpy_only():
        fx_np, fy_np = rg.ps_ll_to_xy(
            np.array([-90.0]),
            np.array([0.0]),
            pi=10.0,
            pj=10.0,
            d60=5000.0,
            dlon=0.0,
            grtyp="N",
        )
    fx_mj, fy_mj = _mojo.ps_ll_to_xy(
        np.array([-90.0]),
        np.array([0.0]),
        pi=10.0,
        pj=10.0,
        d60=5000.0,
        dlon=0.0,
        grtyp="N",
    )
    assert not np.isfinite(fx_np[0]) and not np.isfinite(fy_np[0])
    assert not np.isfinite(fx_mj[0]) and not np.isfinite(fy_mj[0])
    np.testing.assert_equal(fx_mj, fx_np)
    np.testing.assert_equal(fy_mj, fy_np)


def test_t_ll_to_xy_parity():
    rng = np.random.default_rng(4)
    lat = rng.uniform(40.0, 60.0, size=250)
    lon = rng.uniform(-90.0, -60.0, size=250)
    kw = dict(clat=50.0, clon=-75.0, d60=15000.0, ni=100, nj=80)
    with _numpy_only():
        x_np, y_np = rg.t_ll_to_xy(lat, lon, **kw)
    x_mj, y_mj = _mojo.t_ll_to_xy(lat, lon, **kw)
    np.testing.assert_allclose(x_mj, x_np, atol=_ATOL, rtol=0.0)
    np.testing.assert_allclose(y_mj, y_np, atol=_ATOL, rtol=0.0)


def test_lambert_ll_xy_roundtrip_parity():
    rng = np.random.default_rng(5)
    lat = rng.uniform(40.0, 65.0, size=180)
    lon = rng.uniform(-100.0, -60.0, size=180)
    kw = dict(latin1=49.0, latin2=77.0, yaxislat=53.0, yaxislon=-90.0)
    with _numpy_only():
        x_np, y_np = rg.lambert_ll_to_xy_m(lat, lon, **kw)
        lat_np, lon_np = rg.lambert_xy_m_to_ll(x_np, y_np, **kw)
    x_mj, y_mj = _mojo.lambert_ll_to_xy_m(lat, lon, **kw)
    lat_mj, lon_mj = _mojo.lambert_xy_m_to_ll(x_mj, y_mj, **kw)
    # Metre coords: ~1 ULP at 1e6 m (~1e-9); atol 1e-8 keeps H0 tight vs degrees.
    np.testing.assert_allclose(x_mj, x_np, atol=1e-8, rtol=0.0)
    np.testing.assert_allclose(y_mj, y_np, atol=1e-8, rtol=0.0)
    np.testing.assert_allclose(lat_mj, lat_np, atol=_ATOL, rtol=0.0)
    np.testing.assert_allclose(lon_mj, lon_np, atol=_ATOL, rtol=0.0)
