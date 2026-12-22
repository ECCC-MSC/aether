"""Parity / smoke for U-panel footprint-first + parallel KD / analytic Y."""

from __future__ import annotations

import numpy as np
import pytest

from aether import Regridder, grids
from aether.gallery import _panel_footprint_mask, _regrid_u_panels, _y_panel_from_u
from aether.grid import Grid
from aether.grids._common import curvilinear_nearest_xy
from aether.rpn_grids import rotated_egrid_to_lonlat, wrap_longitude

pytestmark = pytest.mark.h0

def _smooth(lon, lat):
    return np.sin(np.deg2rad(lon)) * np.cos(np.deg2rad(lat))


def _yin_yang_panels():
    yin = grids.latlon(np.linspace(-120.0, -60.0, 31), np.linspace(20.0, 60.0, 21))
    yang = grids.latlon(np.linspace(60.0, 120.0, 31), np.linspace(-40.0, 0.0, 21))
    return yin, yang


def _rotated_panel():
    xlat1, xlon1, xlat2, xlon2 = 0.0, -100.0, 0.0, -10.0
    ax = np.linspace(-25.0, 25.0, 41)
    ay = np.linspace(-15.0, 15.0, 21)
    lat, lon = rotated_egrid_to_lonlat(xlat1, xlon1, xlat2, xlon2, ay, ax)
    lon = wrap_longitude(np.asarray(lon, dtype=np.float64))
    lat = np.asarray(lat, dtype=np.float64)
    pole = (xlat1, xlon1, xlat2, xlon2)
    return lon, lat, pole, ax, ay


def test_curvilinear_nearest_workers_matches_serial():
    from scipy.spatial import cKDTree

    lon = np.linspace(-10, 10, 21)
    lat = np.linspace(-5, 5, 11)
    glon, glat = np.meshgrid(lon, lat, indexing="xy")
    qlon = np.linspace(-8, 8, 40)
    qlat = np.linspace(-4, 4, 20)
    qlo, qla = np.meshgrid(qlon, qlat, indexing="xy")

    def xyz(lo, la):
        lo_r = np.deg2rad(lo.ravel())
        la_r = np.deg2rad(la.ravel())
        cl = np.cos(la_r)
        return np.column_stack([cl * np.cos(lo_r), cl * np.sin(lo_r), np.sin(la_r)])

    tree = cKDTree(xyz(glon, glat))
    d1, i1 = tree.query(xyz(qlo, qla), k=1, workers=1)
    d2, i2 = tree.query(xyz(qlo, qla), k=1, workers=-1)
    np.testing.assert_array_equal(i1, i2)
    np.testing.assert_allclose(d1, d2)

    a, b = curvilinear_nearest_xy(glon, glat, qlo, qla)
    assert a.shape == qlo.shape
    assert np.isfinite(a).sum() > 0


def test_y_panel_analytic_axes_when_pole():
    lon, lat, pole, ax, ay = _rotated_panel()
    g = _y_panel_from_u(lon, lat, {}, pole)
    assert g.x_axis is not None and g.y_axis is not None
    assert "xlat1" in g.attrs
    fx, fy = g.ll_to_xy(lon, lat)
    # Recover near-identity fractional indices on the native panel.
    ii, jj = np.meshgrid(np.arange(lon.shape[1]), np.arange(lon.shape[0]), indexing="xy")
    assert float(np.nanmax(np.abs(fx - ii))) < 0.05
    assert float(np.nanmax(np.abs(fy - jj))) < 0.05


def test_regrid_u_panels_footprint_covers_both():
    yin, yang = _yin_yang_panels()
    field_u = np.concatenate(
        [_smooth(yin.lon, yin.lat), _smooth(yang.lon, yang.lat)], axis=0
    )
    src = Grid(
        np.concatenate([yin.lon, yang.lon], axis=0),
        np.concatenate([yin.lat, yang.lat], axis=0),
        grtyp="U",
        attrs={"yin_ny": yin.ny},
    )
    dst = grids.global_latlon(dlon=10.0, dlat=10.0)
    out = _regrid_u_panels(src, field_u, dst, method="bilinear")
    assert out.shape == dst.shape
    yin_hit = np.isfinite(out) & (dst.lon < 0) & (dst.lat > 10)
    yang_hit = np.isfinite(out) & (dst.lon > 0) & (dst.lat < 10)
    assert yin_hit.sum() > 0 and yang_hit.sum() > 0


def test_panel_footprint_mask_kd_fallback():
    yin, _ = _yin_yang_panels()
    dst = grids.global_latlon(dlon=15.0, dlat=15.0)
    m = _panel_footprint_mask(yin.lon, yin.lat, dst.lon, dst.lat, None)
    assert m.dtype == bool
    assert m.shape == dst.shape
    assert m.any() and not m.all()


@pytest.mark.parametrize("method", ["nearest", "bilinear"])
def test_u_panel_regrid_matches_remap_all_then_mask(method):
    """Footprint-first agrees with remap-all-then-mask on exclusive cells."""
    yin, yang = _yin_yang_panels()
    field_u = np.concatenate(
        [_smooth(yin.lon, yin.lat), _smooth(yang.lon, yang.lat)], axis=0
    )
    src = Grid(
        np.concatenate([yin.lon, yang.lon], axis=0),
        np.concatenate([yin.lat, yang.lat], axis=0),
        grtyp="U",
        attrs={"yin_ny": yin.ny},
    )
    dst = grids.global_latlon(
        lon_min=-150.0, lon_max=150.0, lat_min=-50.0, lat_max=70.0, dlon=5.0, dlat=5.0
    )
    got = _regrid_u_panels(src, field_u, dst, method=method)
    yin_g = _y_panel_from_u(yin.lon, yin.lat, src.attrs, None)
    yang_g = _y_panel_from_u(yang.lon, yang.lat, src.attrs, None)
    my = _panel_footprint_mask(yin.lon, yin.lat, dst.lon, dst.lat, None)
    ma = _panel_footprint_mask(yang.lon, yang.lat, dst.lon, dst.lat, None)
    ref_y = np.asarray(
        Regridder(yin_g, dst, method=method, extrap="undef")(field_u[: yin.ny]),
        dtype=np.float64,
    )
    ref_a = np.asarray(
        Regridder(yang_g, dst, method=method, extrap="undef")(field_u[yin.ny :]),
        dtype=np.float64,
    )
    ref_y = np.where(my, ref_y, np.nan)
    ref_a = np.where(ma, ref_a, np.nan)
    only_y = np.isfinite(ref_y) & ~np.isfinite(ref_a)
    only_a = np.isfinite(ref_a) & ~np.isfinite(ref_y)
    assert only_y.sum() > 5 and only_a.sum() > 5
    np.testing.assert_allclose(got[only_y], ref_y[only_y], equal_nan=True)
    np.testing.assert_allclose(got[only_a], ref_a[only_a], equal_nan=True)
