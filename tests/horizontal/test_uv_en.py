"""H0: grid UU/VV → geographic east/north (UV2UV / gdlluvfuv)."""

from __future__ import annotations

import numpy as np
import pytest

from aether import MethodError, grids
from aether.grid import Grid
from aether.rpn_grids import rotated_egrid_to_lonlat, wrap_longitude
from aether.uv import grid_uv_to_en, uv2wd, wd2uv

pytestmark = pytest.mark.h0


def _rotated_e_grid(
    *,
    ni: int = 21,
    nj: int = 11,
    xlat1: float = 60.0,
    xlon1: float = -100.0,
    xlat2: float = 0.0,
    xlon2: float = -10.0,
) -> Grid:
    ax = np.linspace(-20.0, 20.0, ni)
    ay = np.linspace(-10.0, 10.0, nj)
    lat, lon = rotated_egrid_to_lonlat(xlat1, xlon1, xlat2, xlon2, ay, ax)
    lon = wrap_longitude(np.asarray(lon, dtype=np.float64))
    lat = np.asarray(lat, dtype=np.float64)
    return Grid(
        lon,
        lat,
        grtyp="Z",
        attrs={
            "xlat1": xlat1,
            "xlon1": xlon1,
            "xlat2": xlat2,
            "xlon2": xlon2,
            "ni": ni,
            "nj": nj,
        },
        x_axis=ax,
        y_axis=ay,
    )


def _en_on(grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    u_en = np.cos(np.deg2rad(grid.lat))
    v_en = np.sin(np.deg2rad(grid.lon)) * np.cos(np.deg2rad(grid.lat))
    return u_en, v_en


def test_e_grid_uv_to_en_preserves_hypot():
    g = _rotated_e_grid()
    uu = np.ones(g.shape)
    vv = np.zeros(g.shape)
    uun, vvn = grid_uv_to_en(g, uu, vv)
    assert uun.shape == uu.shape
    assert vvn.shape == vv.shape
    np.testing.assert_allclose(np.hypot(uun, vvn), np.hypot(uu, vv), rtol=1e-5, atol=1e-5)
    interior = (slice(1, -1), slice(1, -1))
    np.testing.assert_allclose(
        np.hypot(uun[interior], vvn[interior]),
        np.hypot(uu[interior], vv[interior]),
        rtol=1e-5,
        atol=1e-5,
    )


def test_e_grid_uv_to_en_recovers_geographic_en():
    g = _rotated_e_grid()
    u_en, v_en = _en_on(g)
    g_l = Grid(g.lon, g.lat, grtyp="L")
    spd, direction = uv2wd(g_l, u_en, v_en, g.lat, g.lon)
    uu, vv = wd2uv(g, spd, direction, g.lat, g.lon)
    uun, vvn = grid_uv_to_en(g, uu, vv)
    np.testing.assert_allclose(uun, u_en, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(vvn, v_en, rtol=1e-5, atol=1e-5)


def test_l_grid_uv_to_en_identity():
    g = grids.global_latlon(dlon=10.0, dlat=10.0)
    uu = np.cos(np.deg2rad(g.lat))
    vv = np.sin(np.deg2rad(g.lon))
    uun, vvn = grid_uv_to_en(g, uu, vv)
    np.testing.assert_array_equal(uun, uu)
    np.testing.assert_array_equal(vvn, vv)


def test_n_grid_uv_to_en_hypot_and_last_ring_finite():
    g = Grid.from_rpn("N", 21, 21, ig1=10, ig2=10, ig3=50000, ig4=0)
    uu = np.cos(np.deg2rad(g.lat))
    vv = np.sin(np.deg2rad(g.lon))
    uun, vvn = grid_uv_to_en(g, uu, vv)
    np.testing.assert_allclose(np.hypot(uun, vvn), np.hypot(uu, vv), rtol=1e-5, atol=1e-5)
    assert np.isfinite(uun[-1, :]).all()
    assert np.isfinite(vvn[-1, :]).all()
    u_en, v_en = _en_on(g)
    g_l = Grid(g.lon, g.lat, grtyp="L")
    spd, direction = uv2wd(g_l, u_en, v_en, g.lat, g.lon)
    uu_g, vv_g = wd2uv(g, spd, direction, g.lat, g.lon)
    uun2, vvn2 = grid_uv_to_en(g, uu_g, vv_g)
    np.testing.assert_allclose(uun2, u_en, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(vvn2, v_en, rtol=1e-5, atol=1e-5)


def test_u_grid_uv_to_en_raises():
    g = Grid(
        np.zeros((8, 5)),
        np.zeros((8, 5)),
        grtyp="U",
        attrs={"yin_ny": 4, "subgrids": 2},
    )
    with pytest.raises(MethodError, match="not supported"):
        grid_uv_to_en(g, np.ones(g.shape), np.zeros(g.shape))
