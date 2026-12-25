"""Transect — geodesic bilinear default, optional Bresenham cell walk."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from aether import GridError, bresenham_line, transect

pytestmark = pytest.mark.h0


def test_bresenham_horizontal_vertical_diagonal():
    i, j = bresenham_line(1, 2, 4, 2)
    np.testing.assert_array_equal(i, [1, 2, 3, 4])
    np.testing.assert_array_equal(j, [2, 2, 2, 2])

    i, j = bresenham_line(3, 0, 3, 3)
    np.testing.assert_array_equal(i, [3, 3, 3, 3])
    np.testing.assert_array_equal(j, [0, 1, 2, 3])

    i, j = bresenham_line(0, 0, 2, 2)
    np.testing.assert_array_equal(i, [0, 1, 2])
    np.testing.assert_array_equal(j, [0, 1, 2])


def test_bresenham_same_cell_and_clip():
    i, j = bresenham_line(5, 7, 5, 7)
    np.testing.assert_array_equal(i, [5])
    np.testing.assert_array_equal(j, [7])

    i, j = bresenham_line(-1, 0, 2, 0, shape=(4, 4))
    np.testing.assert_array_equal(i, [0, 1, 2])
    np.testing.assert_array_equal(j, [0, 0, 0])

    with pytest.raises(GridError):
        bresenham_line(-5, -5, -3, -3, shape=(4, 4))


def _level_field(*, ny: int = 8, nx: int = 10, nz: int = 5, grtyp: str = "L") -> xr.DataArray:
    y = np.arange(ny, dtype=np.float64)
    x = np.arange(nx, dtype=np.float64)
    z = np.linspace(1000.0, 500.0, nz)
    data = np.arange(nz * ny * nx, dtype=np.float32).reshape(nz, ny, nx)
    lat = 40.0 + 0.5 * np.arange(ny)
    lon = -80.0 + 0.5 * np.arange(nx)
    return xr.DataArray(
        data,
        dims=("vertical", "y", "x"),
        coords={
            "vertical": ("vertical", z),
            "y": ("y", y),
            "x": ("x", x),
            "lat": ("y", lat),
            "lon": ("x", lon),
        },
        attrs={"grtyp": grtyp, "units": "K"},
        name="TT",
    )


def _bilinear_ref(field: np.ndarray, fx: float, fy: float) -> float:
    i0 = int(np.floor(fx))
    j0 = int(np.floor(fy))
    tx = fx - i0
    ty = fy - j0
    v00 = field[j0, i0]
    v10 = field[j0, i0 + 1]
    v01 = field[j0 + 1, i0]
    v11 = field[j0 + 1, i0 + 1]
    return (1.0 - tx) * (1.0 - ty) * v00 + tx * (1.0 - ty) * v10 + (1.0 - tx) * ty * v01 + tx * ty * v11


def test_transect_bresenham_isel_values():
    da = _level_field()
    out = transect(da, i0=1, j0=2, i1=4, j1=2, method="bresenham")
    assert out.dims == ("vertical", "along")
    assert out.sizes["vertical"] == 5
    assert out.sizes["along"] == 4
    np.testing.assert_array_equal(out.i.values, [1, 2, 3, 4])
    np.testing.assert_array_equal(out.j.values, [2, 2, 2, 2])
    np.testing.assert_allclose(out.values, da.values[:, 2, 1:5])
    assert "lon" in out.coords and "lat" in out.coords
    assert np.all(np.diff(out.distance_m.values) >= -1e-9)


def test_geodesic_bilinear_matches_four_corners():
    da = _level_field()
    fx, fy = 1.25, 2.4
    from aether import Grid

    ds = da.to_dataset()
    ds.attrs = {**dict(da.attrs), **dict(ds.attrs)}
    grid = Grid.from_dataset(ds)
    lon, lat = grid.xy_to_ll(np.array([fx]), np.array([fy]))
    lon_p = float(np.ravel(lon)[0])
    lat_p = float(np.ravel(lat)[0])
    out = transect(da, lon0=lon_p, lat0=lat_p, lon1=lon_p, lat1=lat_p, n=2)
    assert out.sizes["along"] == 2
    for k in range(da.sizes["vertical"]):
        want = _bilinear_ref(da.values[k], fx, fy)
        np.testing.assert_allclose(out.values[k], want, rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(out.distance_m.values, 0.0, atol=1.0)


def test_geodesic_n_and_distance_monotonic():
    da = _level_field()
    out = transect(da, i0=1, j0=2, i1=7, j1=5, n=12)
    assert out.sizes["along"] == 12
    dist = out.distance_m.values
    assert dist[0] == pytest.approx(0.0, abs=1e-6)
    assert np.all(np.diff(dist) > 0.0)
    assert "lon" in out.coords and "lat" in out.coords
    assert out.i.dtype.kind == "f"


def test_geodesic_allows_o():
    da = _level_field(grtyp="O")
    out = transect(da, i0=1, j0=1, i1=4, j1=3, n=6)
    assert out.sizes["along"] == 6
    assert "along" in out.dims


def test_transect_surface_raises():
    da = _level_field().isel(vertical=0)
    with pytest.raises(GridError, match="vertical"):
        transect(da, i0=0, j0=0, i1=2, j1=1)


def test_transect_off_grid_and_mixed_kwargs():
    da = _level_field()
    with pytest.raises(GridError, match="off-grid"):
        transect(da, i0=0, j0=0, i1=99, j1=0)
    with pytest.raises(GridError, match=r"off-grid|lon/lat"):
        transect(da, lon0=-180.0, lat0=-80.0, lon1=-179.0, lat1=-80.0)
    with pytest.raises(GridError, match="i0,j0,i1,j1"):
        transect(da, i0=0, j0=0, i1=1, j1=1, lon0=-80.0, lat0=40.0, lon1=-79.0, lat1=41.0)
    with pytest.raises(GridError, match="i0,j0,i1,j1"):
        transect(da)


def test_transect_refuses_stacked_u_m_rg_point_y_bresenham_o():
    da = _level_field()
    stacked = da.assign_coords(
        rotated_pole_yin=0,
        rotated_pole_yang=0,
    )
    with pytest.raises(GridError, match="Yin-Yang"):
        transect(stacked, i0=0, j0=0, i1=2, j1=1)

    for gtyp in ("U", "M", "RG"):
        bad = da.copy()
        bad.attrs["grtyp"] = gtyp
        with pytest.raises(GridError):
            transect(bad, i0=0, j0=0, i1=2, j1=1)

    o = da.copy()
    o.attrs["grtyp"] = "O"
    with pytest.raises(GridError, match="Bresenham"):
        transect(o, i0=0, j0=0, i1=2, j1=1, method="bresenham")

    y_pts = _level_field(ny=1, nx=6, grtyp="Y")
    with pytest.raises(GridError, match="1-D Y"):
        transect(y_pts, i0=0, j0=0, i1=3, j1=0)
