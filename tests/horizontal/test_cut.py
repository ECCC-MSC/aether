"""GridCut: index-space crop with rewritten FST descriptors."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from aether import Grid, cut
from aether.errors import GridError
from aether.rpn_grids import decode_ps_ig_params, encode_ps_ig_params

pytestmark = pytest.mark.h0


def test_encode_ps_roundtrip_old_pack():
    pi, pj, d60, dgrw = decode_ps_ig_params("N", 50, 50, 2100, 50)
    assert abs(pi - 5.0) < 1e-9
    assert abs(pj - 5.0) < 1e-9
    ig1, ig2, ig3, ig4 = encode_ps_ig_params("N", pi, pj, d60, dgrw)
    pi2, pj2, d602, dgrw2 = decode_ps_ig_params("N", ig1, ig2, ig3, ig4)
    np.testing.assert_allclose([pi2, pj2, d602, dgrw2], [pi, pj, d60, dgrw], atol=1e-6)


def test_cut_identity_l():
    g = Grid.from_rpn("L", 5, 5, lon0=0.0, lat0=45.0, dlon=0.1, dlat=0.1)
    g2 = g.cut((0, 0), (4, 4))
    np.testing.assert_allclose(g2.lon, g.lon)
    np.testing.assert_allclose(g2.lat, g.lat)
    assert g2.nx == 5 and g2.ny == 5


def test_cut_window_l_sw():
    g = Grid.from_rpn("L", 5, 5, lon0=0.0, lat0=45.0, dlon=0.1, dlat=0.1)
    g2 = g.cut((0, 0), (2, 3))
    assert g2.nx == 3 and g2.ny == 4
    np.testing.assert_allclose(g2.lon, g.lon[:4, :3])
    np.testing.assert_allclose(g2.lat, g.lat[:4, :3])


def test_cut_interior():
    g = Grid.from_rpn("L", 5, 5, lon0=0.0, lat0=45.0, dlon=0.1, dlat=0.1)
    g2 = g.cut((2, 1), (4, 4))
    assert g2.nx == 3 and g2.ny == 4
    np.testing.assert_allclose(g2.lon, g.lon[1:5, 2:5])


def test_cut_oob():
    g = Grid.from_rpn("L", 5, 5, lon0=0.0, lat0=45.0, dlon=0.1, dlat=0.1)
    with pytest.raises(GridError, match="nx=5 ny=5"):
        g.cut((0, 0), (4, 5))


def test_cut_dataset_slices_field_and_p0():
    g = Grid.from_rpn("L", 5, 4, lon0=-80.0, lat0=40.0, dlon=0.25, dlat=0.25)
    ds = xr.Dataset(
        {
            "TT": (("vertical", "y", "x"), np.arange(2 * 4 * 5, dtype=np.float32).reshape(2, 4, 5)),
            "P0": (("y", "x"), np.ones((4, 5), dtype=np.float32)),
        },
        coords={
            "vertical": [850.0, 500.0],
            "lon": (("y", "x"), g.lon),
            "lat": (("y", "x"), g.lat),
        },
        attrs={"grtyp": "L", "ni": 5, "nj": 4},
    )
    out = cut(ds, start=(1, 0), end=(3, 2))
    assert out["TT"].shape == (2, 3, 3)
    assert out["P0"].shape == (3, 3)
    assert out.attrs["ni"] == 3 and out.attrs["nj"] == 3
    g2 = Grid.from_dataset(out)
    assert g2.nx == 3 and g2.ny == 3


def test_cut_n_shifts_ps_pi_pj():
    g = Grid.from_rpn("N", 10, 8, ig1=50, ig2=50, ig3=2100, ig4=50)
    g2 = g.cut((2, 1), (6, 5))
    assert g2.grtyp == "N"
    assert abs(g2.attrs["ps_pi"] - (g.attrs["ps_pi"] - 2)) < 1e-4
    assert abs(g2.attrs["ps_pj"] - (g.attrs["ps_pj"] - 1)) < 1e-4
    desc = g2.fst_descriptors()
    assert desc["ni"] == 5 and desc["nj"] == 5
    ii = np.arange(g2.nx, dtype=np.float64)
    jj = np.arange(g2.ny, dtype=np.float64)
    i2d, j2d = np.meshgrid(ii, jj, indexing="xy")
    lon, lat = g2.xy_to_ll(i2d, j2d)
    np.testing.assert_allclose(lon, g2.lon, atol=1e-6)
    np.testing.assert_allclose(lat, g2.lat, atol=1e-6)


def test_cut_z_slices_axes_keeps_ig():
    ax = np.linspace(-10.0, 10.0, 11)
    ay = np.linspace(-5.0, 5.0, 9)
    g = Grid.from_rpn("Z", 11, 9, ax=ax, ay=ay, ig1=0, ig2=0, ig3=0, ig4=0)
    g2 = g.cut((2, 1), (6, 5))
    assert g2.grtyp == "Z"
    np.testing.assert_allclose(g2.x_axis, ax[2:7])
    np.testing.assert_allclose(g2.y_axis, ay[1:6])
    assert g2.attrs["ig1"] == 0


def test_cut_a_partial_becomes_y():
    g = Grid.from_rpn("A", 72, 36)
    g2 = g.cut((1, 1), (10, 10))
    assert g2.grtyp == "Y"
    assert not g2.lon_periodic()
    np.testing.assert_allclose(g2.lon, g.lon[1:11, 1:11])


def test_cut_u_keeps_grtyp_and_yin_ny():
    lon = np.zeros((6, 5))
    lat = np.zeros((6, 5))
    g = Grid.from_lonlat(lon, lat, grtyp="U", yin_ny=3)
    g2 = g.cut((0, 0), (2, 2))
    assert g2.grtyp == "U"
    assert g2.ny == 3 and g2.nx == 3
    assert g2.attrs["yin_ny"] == 3
    g3 = g.cut((0, 3), (2, 5))
    assert g3.grtyp == "U"
    assert g3.attrs["yin_ny"] == 0
