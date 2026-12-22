"""Wind barbs — matplotlib geometry parity and native-grid encoding."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from aether import GridError, barbs, grids
from aether.barbs import _find_tails, _make_barbs, barbs_batch_numpy
from aether.grid import Grid
from aether.rpn_grids import rotated_egrid_to_lonlat, wrap_longitude
from aether.uv import uv2wd, wd2uv

pytestmark = pytest.mark.h0
mpl = pytest.importorskip("matplotlib")
from matplotlib.quiver import Barbs  # noqa: E402


def _l_wind(uu: np.ndarray, vv: np.ndarray, *, units: str = "kt") -> tuple[xr.DataArray, xr.DataArray]:
    ny, nx = uu.shape
    lon = -80.0 + 0.5 * np.arange(nx)
    lat = 40.0 + 0.5 * np.arange(ny)
    coords = {
        "y": np.arange(ny),
        "x": np.arange(nx),
        "lat": ("y", lat),
        "lon": ("x", lon),
    }
    ua = xr.DataArray(
        uu.astype(np.float64),
        dims=("y", "x"),
        coords=coords,
        attrs={"grtyp": "L", "units": units},
        name="UU",
    )
    va = xr.DataArray(
        vv.astype(np.float64),
        dims=("y", "x"),
        coords=coords,
        attrs={"grtyp": "L", "units": units},
        name="VV",
    )
    return ua, va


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


def test_find_tails_matches_matplotlib():
    mag = np.array([0.0, 2.5, 5.0, 7.5, 10.0, 25.0, 50.0, 65.0, 120.0])
    for rounding in (True, False):
        a = _find_tails(mag, rounding=rounding)
        b = Barbs._find_tails(None, mag.copy(), rounding)
        for xa, xb in zip(a, b):
            np.testing.assert_array_equal(np.asarray(xa), np.asarray(xb))


@pytest.mark.parametrize(
    "u,v,flip",
    [
        (-10.0, 0.0, False),
        (0.0, 0.0, False),
        (65.0, 0.0, False),
        (65.0, 0.0, True),
    ],
)
def test_make_barbs_verts_match_matplotlib(u, v, flip):
    ua = np.array([u], dtype=np.float64)
    va = np.array([v], dtype=np.float64)
    fl = np.array([flip])
    nflags, nbarbs, half, empty = Barbs._find_tails(None, np.hypot(ua, va), True)
    mpl_verts = Barbs._make_barbs(
        None, ua, va, nflags, nbarbs, half, empty, 7.0, "tip", {}, False, fl
    )
    ae_verts = _make_barbs(
        ua, va, nflags, nbarbs, half, empty, length=7.0, pivot="tip", fill_empty=False, flip=fl
    )
    assert len(mpl_verts) == 1 and len(ae_verts) == 1
    np.testing.assert_allclose(ae_verts[0], np.asarray(mpl_verts[0]), atol=1e-12, rtol=0.0)

    unit = _make_barbs(
        ua, va, nflags, nbarbs, half, empty, length=1.0, pivot="tip", fill_empty=False, flip=fl
    )
    np.testing.assert_allclose(unit[0] * 7.0, np.asarray(mpl_verts[0]), atol=1e-12, rtol=0.0)


def test_e_grid_staff_matches_meteorological_from():
    src = _rotated_e_grid()
    uu = np.full(src.shape, 15.0, dtype=np.float64)
    vv = np.zeros(src.shape, dtype=np.float64)
    ua = xr.DataArray(
        uu,
        dims=("y", "x"),
        coords={
            "y": np.arange(src.ny),
            "x": np.arange(src.nx),
            "lat": (("y", "x"), src.lat),
            "lon": (("y", "x"), src.lon),
        },
        attrs={
            "grtyp": "Z",
            "units": "kt",
            "xlat1": src.attrs["xlat1"],
            "xlon1": src.attrs["xlon1"],
            "xlat2": src.attrs["xlat2"],
            "xlon2": src.attrs["xlon2"],
        },
        name="UU",
    )
    va = ua.copy(data=vv)
    va.name = "VV"
    out = barbs(uu=ua, vv=va, stride=5, flip=False)
    assert out.sizes["n"] >= 1
    k = int(np.argmax(np.asarray(out.empty.values) == 0))
    assert int(out.empty.values[k]) == 0
    u_k = float(out.u.values[k])
    v_k = float(out.v.values[k])
    i_k = int(out.i.values[k])
    j_k = int(out.j.values[k])
    g_l = grids.latlon(
        np.asarray(src.lon).reshape(-1)[:1],
        np.asarray(src.lat).reshape(-1)[:1],
    )
    spd, direction = uv2wd(src, uu, vv, src.lat, src.lon)
    u_en, v_en = wd2uv(g_l, spd, direction, src.lat, src.lon)
    np.testing.assert_allclose(u_k, u_en[j_k, i_k], atol=1e-10)
    np.testing.assert_allclose(v_k, v_en[j_k, i_k], atol=1e-10)
    np.testing.assert_allclose(float(out.speed.values[k]), np.hypot(u_k, v_k), atol=1e-12)

    ua1 = np.array([u_k])
    va1 = np.array([v_k])
    nflags, nbarbs, half, empty = Barbs._find_tails(None, np.hypot(ua1, va1), True)
    mpl_verts = Barbs._make_barbs(
        None, ua1, va1, nflags, nbarbs, half, empty, 1.0, "tip", {}, False, np.array([False])
    )
    sl = slice(int(out.offsets[k]), int(out.offsets[k + 1]))
    got = np.column_stack((out.x.values[sl], out.y.values[sl]))
    np.testing.assert_allclose(got, np.asarray(mpl_verts[0]), atol=1e-10, rtol=0.0)


def test_barbs_l_grid_csr_and_stride():
    ny, nx = 16, 20
    uu = np.full((ny, nx), -10.0)
    vv = np.zeros((ny, nx))
    ua, va = _l_wind(uu, vv)
    out = barbs(uu=ua, vv=va, stride=4, flip=False)
    n_expect = ((ny + 3) // 4) * ((nx + 3) // 4)
    assert int(out.sizes["n"]) == n_expect
    assert int(out.offsets.size) == n_expect + 1
    assert int(out.offsets[-1]) == int(out.x.size)
    assert out.y.size == out.x.size
    assert np.all(out.n_barbs.values >= 1)


def test_barbs_fst_fill_and_empty():
    ny, nx = 8, 10
    uu = np.full((ny, nx), 1.0e30)
    vv = np.zeros((ny, nx))
    ua, va = _l_wind(uu, vv)
    out = barbs(uu=ua, vv=va, stride=1)
    assert int(out.sizes["n"]) == 0
    assert int(out.offsets.size) == 1 and int(out.offsets[0]) == 0

    nan_uu = np.full((ny, nx), np.nan)
    ua2, va2 = _l_wind(nan_uu, vv)
    empty = barbs(uu=ua2, vv=va2, stride=1)
    assert int(empty.sizes["n"]) == 0


def test_barbs_speed_direction_skips_uv2wd():
    ny, nx = 6, 8
    spd = np.full((ny, nx), 10.0)
    direction = np.full((ny, nx), 270.0)
    lon = -80.0 + 0.5 * np.arange(nx)
    lat = 40.0 + 0.5 * np.arange(ny)
    coords = {
        "y": np.arange(ny),
        "x": np.arange(nx),
        "lat": ("y", lat),
        "lon": ("x", lon),
    }
    sa = xr.DataArray(
        spd,
        dims=("y", "x"),
        coords=coords,
        attrs={"grtyp": "L", "units": "kt"},
        name="UV",
    )
    da = xr.DataArray(
        direction,
        dims=("y", "x"),
        coords=coords,
        attrs={"grtyp": "L"},
        name="WD",
    )
    out = barbs(speed=sa, direction=da, stride=2, flip=False)
    assert int(out.sizes["n"]) >= 1
    np.testing.assert_allclose(out.u.values, 10.0, atol=1e-10)
    np.testing.assert_allclose(out.v.values, 0.0, atol=1e-10)


def test_barbs_units_knots_and_ms():
    uu = np.full((4, 5), 10.0)
    vv = np.zeros((4, 5))
    ua, va = _l_wind(uu, vv, units="m/s")
    out = barbs(uu=ua, vv=va, stride=1, flip=False)
    # d_p3_knot: exact 3600/1852, not 1/0.514444.
    scale = 3600.0 / 1852.0
    np.testing.assert_allclose(out.speed.values, 10.0 * scale, atol=1e-8)

    bad_u, bad_v = _l_wind(uu, vv, units="furlongs")
    with pytest.raises(GridError, match="unsupported wind units"):
        barbs(uu=bad_u, vv=bad_v, stride=1)
    none_u, none_v = _l_wind(uu, vv, units="kt")
    none_u.attrs.pop("units")
    with pytest.raises(GridError, match="needs units"):
        barbs(uu=none_u, vv=none_v, stride=1)


def test_barbs_rejects_both_or_neither_pair():
    ua, va = _l_wind(np.ones((3, 3)), np.zeros((3, 3)))
    with pytest.raises(GridError, match="exactly one pair"):
        barbs(uu=ua, vv=va, speed=ua, direction=va)
    with pytest.raises(GridError, match="exactly one pair"):
        barbs()


def test_barbs_batch_mojo_numpy_parity():
    from aether import _mojo

    _mojo._reload()
    if not _mojo.available() or not hasattr(_mojo._load() or object(), "barbs_batch"):
        pytest.skip("Mojo barbs_batch unavailable")
    rng = np.random.default_rng(3)
    n = 40
    u = rng.normal(scale=20.0, size=n)
    v = rng.normal(scale=15.0, size=n)
    u[0] = 0.0
    v[0] = 0.0
    u[1] = 65.0
    v[1] = 0.0
    flip = rng.integers(0, 2, size=n).astype(np.uint8)
    np_out = barbs_batch_numpy(u, v, flip)
    mj_out = _mojo.barbs_batch(u, v, flip)
    for a, b in zip(np_out[:5], mj_out[:5]):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    np.testing.assert_allclose(np_out[5], mj_out[5], atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(np_out[6], mj_out[6], atol=1e-12, rtol=0.0)


def test_barbs_mojo_numpy_pipeline_parity(monkeypatch):
    from aether import _mojo

    _mojo._reload()
    if not _mojo.available() or not hasattr(_mojo._load() or object(), "barbs_batch"):
        pytest.skip("Mojo barbs_batch unavailable")
    rng = np.random.default_rng(9)
    uu = rng.normal(scale=12.0, size=(18, 22))
    vv = rng.normal(scale=8.0, size=(18, 22))
    ua, va = _l_wind(uu, vv)
    monkeypatch.setenv("AETHER_BARBS_BACKEND", "numpy")
    np_out = barbs(uu=ua, vv=va, stride=2, flip="auto")
    monkeypatch.setenv("AETHER_BARBS_BACKEND", "mojo")
    mj_out = barbs(uu=ua, vv=va, stride=2, flip="auto")
    assert int(np_out.sizes["n"]) == int(mj_out.sizes["n"])
    np.testing.assert_array_equal(np_out.i.values, mj_out.i.values)
    np.testing.assert_array_equal(np_out.n_flags.values, mj_out.n_flags.values)
    np.testing.assert_array_equal(np_out.n_barbs.values, mj_out.n_barbs.values)
    np.testing.assert_array_equal(np_out.half.values, mj_out.half.values)
    np.testing.assert_array_equal(np_out.empty.values, mj_out.empty.values)
    np.testing.assert_array_equal(np_out.offsets.values, mj_out.offsets.values)
    np.testing.assert_allclose(np_out.x.values, mj_out.x.values, atol=1e-12)
    np.testing.assert_allclose(np_out.y.values, mj_out.y.values, atol=1e-12)
