"""H0: Grid.spacing neighbour metres (haversine, difference types, wrap)."""

from __future__ import annotations

import numpy as np
import pytest

from aether.errors import GridError
from aether.grid import Grid, grids

pytestmark = pytest.mark.h0


def test_l_equator_forward_20_35_km():
    g = grids.global_latlon(
        lon_min=-10.0, lon_max=10.0, lat_min=-5.0, lat_max=5.0, dlon=0.25, dlat=0.25
    )
    dx = g.spacing(axis="x", difference_type="forward")
    j_eq = int(np.argmin(np.abs(g.lat[:, 0])))
    d_eq = float(dx[j_eq, g.nx // 2])
    assert 20_000.0 < d_eq < 35_000.0


def test_interior_centered_matches_forward():
    g = Grid.from_rpn("L", 9, 7, lon0=-8.0, lat0=40.0, dlon=0.5, dlat=0.5)
    dx_c, dy_c = g.spacing(difference_type="centered")
    dx_f, dy_f = g.spacing(difference_type="FORWARD")
    sl = np.s_[1:-1, 1:-1]
    np.testing.assert_allclose(dx_c[sl], dx_f[sl], rtol=1e-5, atol=1e-2)
    np.testing.assert_allclose(dy_c[sl], dy_f[sl], rtol=1e-5, atol=1e-2)


def test_a_wrap_finite_at_x0_and_xm1():
    g = Grid.from_rpn("A", 36, 18)
    dx = g.spacing(axis="X", difference_type="centered")
    assert np.isfinite(dx[:, 0]).all()
    assert np.isfinite(dx[:, -1]).all()
    assert np.all(dx[:, 0] > 0.0)
    assert np.all(dx[:, -1] > 0.0)


def test_n_spacing_finite_positive():
    g = Grid.from_rpn("N", 10, 8, ig1=50, ig2=50, ig3=2100, ig4=50)
    dx, dy = g.spacing(difference_type="backward")
    assert dx.shape == g.shape and dy.shape == g.shape
    assert np.isfinite(dx).all() and np.isfinite(dy).all()
    assert np.all(dx > 0.0) and np.all(dy > 0.0)


def test_unknown_axis_and_type_raise():
    g = grids.latlon([-1.0, 0.0, 1.0], [44.0, 45.0])
    with pytest.raises(GridError, match="axis"):
        g.spacing(axis="z")
    with pytest.raises(GridError, match="difference_type"):
        g.spacing(difference_type="leapfrog")


def test_type_u_spacing_uses_stored_y_panel_lonlat():
    """TYPE_U panels must haversine on stored geographic lon/lat (#37 / G8).

    Analytic ``E`` rebuild from poles alone ignores regional axes and diverges
    by O(10 km). Bare ``Y`` panels over stored lon/lat match concatenated
    panel spacing.
    """
    from aether.rpn_grids import rotated_egrid_to_lonlat, wrap_longitude

    yin_pole = (0.0, 0.0, 0.0, -90.0)
    yang_pole = (0.0, -90.0, 0.0, 0.0)
    ax = np.linspace(-20.0, 20.0, 9)
    ay = np.linspace(-10.0, 10.0, 7)

    def _panel(pole):
        xlat1, xlon1, xlat2, xlon2 = pole
        lat, lon = rotated_egrid_to_lonlat(xlat1, xlon1, xlat2, xlon2, ay, ax)
        return wrap_longitude(np.asarray(lon, dtype=np.float64)), np.asarray(
            lat, dtype=np.float64
        )

    lon_y, lat_y = _panel(yin_pole)
    lon_a, lat_a = _panel(yang_pole)
    u = Grid(
        np.concatenate([lon_y, lon_a], axis=0),
        np.concatenate([lat_y, lat_a], axis=0),
        grtyp="U",
        attrs={
            "subgrids": 2,
            "yin_ny": lon_y.shape[0],
            "yin_pole": yin_pole,
            "yang_pole": yang_pole,
        },
    )
    yin = Grid(lon_y, lat_y, grtyp="Y", attrs={})
    yang = Grid(lon_a, lat_a, grtyp="Y", attrs={})
    dx_u, dy_u = u.spacing(difference_type="centered")
    dx_y, dy_y = yin.spacing(difference_type="centered")
    dx_a, dy_a = yang.spacing(difference_type="centered")
    np.testing.assert_allclose(
        dx_u, np.concatenate([dx_y, dx_a], axis=0), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        dy_u, np.concatenate([dy_y, dy_a], axis=0), rtol=0.0, atol=0.0
    )

    # Analytic E rebuild (previous bug) must disagree on this regional mesh.
    yin_e = Grid(
        lon_y,
        lat_y,
        grtyp="E",
        attrs={
            "xlat1": yin_pole[0],
            "xlon1": yin_pole[1],
            "xlat2": yin_pole[2],
            "xlon2": yin_pole[3],
        },
    )
    dx_e, dy_e = yin_e.spacing(difference_type="centered")
    assert float(np.nanmax(np.abs(dx_e - dx_y))) > 1.0
    assert float(np.nanmax(np.abs(dy_e - dy_y))) > 1.0
