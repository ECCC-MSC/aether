"""Dataset remapping: 1-D dest coords (#36) and skip non-grid vars (#35)."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from aether import Regridder, grids
from aether.cli import main
from aether.grid import Grid

pytestmark = pytest.mark.h0


def _l_pair():
    src = grids.global_latlon(
        lon_min=-30.0, lon_max=30.0, lat_min=20.0, lat_max=60.0, dlon=3.0, dlat=3.0
    )
    dst = grids.global_latlon(
        lon_min=-28.0, lon_max=28.0, lat_min=22.0, lat_max=58.0, dlon=3.0, dlat=3.0
    )
    return src, dst


def test_rectilinear_dest_keeps_1d_lon_lat():
    """#36: rectilinear dest with x_axis/y_axis → 1-D lon/lat on output."""
    src, dst = _l_pair()
    assert dst.x_axis is not None and dst.y_axis is not None
    field = np.cos(np.deg2rad(src.lat))
    ds = xr.Dataset(
        {"Bathymetry": (("y", "x"), field)},
        coords={"lon": (("y", "x"), src.lon), "lat": (("y", "x"), src.lat)},
    )
    out = Regridder(src, dst, method="bilinear", extrap="undef")(ds)
    assert out["lon"].ndim == 1
    assert out["lat"].ndim == 1
    assert out["lon"].dims == ("x",)
    assert out["lat"].dims == ("y",)
    assert out["lon"].sizes["x"] == dst.nx
    assert out["lat"].sizes["y"] == dst.ny
    np.testing.assert_allclose(out["lon"].values, dst.x_axis)
    np.testing.assert_allclose(out["lat"].values, dst.y_axis)


def test_rectilinear_dest_from_1d_dataset_coords():
    """#36: dest Dataset with 1-D longitude/latitude keeps 1-D output coords."""
    src = grids.global_latlon(
        lon_min=-10.0, lon_max=10.0, lat_min=40.0, lat_max=50.0, dlon=2.0, dlat=2.0
    )
    lon1d = np.linspace(-8.0, 8.0, 9)
    lat1d = np.linspace(41.0, 49.0, 5)
    ds_dst = xr.Dataset(
        coords={
            "longitude": ("longitude", lon1d),
            "latitude": ("latitude", lat1d),
        }
    )
    ds_src = xr.Dataset(
        {"Bathymetry": (("y", "x"), np.ones(src.shape))},
        coords={"lon": (("y", "x"), src.lon), "lat": (("y", "x"), src.lat)},
    )
    out = Regridder(ds_src, ds_dst, method="nearest", extrap="undef")(ds_src)
    assert out["lon"].ndim == 1 and out["lat"].ndim == 1
    assert out["lon"].sizes["x"] == lon1d.size
    assert out["lat"].sizes["y"] == lat1d.size


def test_curvilinear_dest_keeps_2d_lon_lat():
    """Non-rectilinear dest still emits 2-D lon/lat."""
    src = grids.global_latlon(
        lon_min=-5.0, lon_max=5.0, lat_min=45.0, lat_max=50.0, dlon=1.0, dlat=1.0
    )
    lon = src.lon + 0.1 * np.sin(np.deg2rad(src.lat))
    lat = src.lat + 0.1 * np.cos(np.deg2rad(src.lon))
    dst = Grid(lon, lat, grtyp="Y")
    assert dst.x_axis is None
    ds = xr.Dataset({"f": (("y", "x"), np.ones(src.shape))})
    out = Regridder(src, dst, method="nearest", extrap="undef")(ds)
    assert out["lon"].ndim == 2
    assert out["lat"].ndim == 2
    assert out["lon"].dims == ("y", "x")


def test_time_bounds_skipped_by_default():
    """#35: CF time_*_bounds (t, 2) are not remapped and do not abort."""
    src, dst = _l_pair()
    n_time = 4
    ds = xr.Dataset(
        {
            "ssh": (("time", "y", "x"), np.ones((n_time, *src.shape))),
            "time_instant_bounds": (("time", "axis_nbounds"), np.zeros((n_time, 2))),
            "time_counter_bounds": (("time", "axis_nbounds"), np.ones((n_time, 2))),
        },
        coords={
            "time": np.arange(n_time),
            "lon": (("y", "x"), src.lon),
            "lat": (("y", "x"), src.lat),
        },
    )
    out = Regridder(src, dst, method="bilinear", extrap="undef")(ds)
    assert "ssh" in out
    assert "time_instant_bounds" not in out
    assert "time_counter_bounds" not in out
    assert out["ssh"].shape == (n_time, dst.ny, dst.nx)


def test_exclude_and_variables_kwargs():
    src, dst = _l_pair()
    ds = xr.Dataset(
        {
            "a": (("y", "x"), np.ones(src.shape)),
            "b": (("y", "x"), np.full(src.shape, 2.0)),
            "c": (("y", "x"), np.full(src.shape, 3.0)),
        }
    )
    rg = Regridder(src, dst, method="nearest", extrap="undef")
    out_ex = rg(ds, exclude=["b"])
    assert set(out_ex.data_vars) == {"a", "c"}
    out_inc = rg(ds, variables=["a", "b"], exclude=["b"])
    assert list(out_inc.data_vars) == ["a"]


def test_cli_exclude_and_variables(tmp_path):
    """#35: aether-regrid --exclude / --variables."""
    lon = np.linspace(-5.0, 5.0, 6)
    lat = np.linspace(45.0, 50.0, 5)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    n_time = 3
    ds = xr.Dataset(
        {
            "ssh": (("time", "y", "x"), np.ones((n_time, 5, 6))),
            "temp": (("time", "y", "x"), np.full((n_time, 5, 6), 2.0)),
            "time_counter_bounds": (("time", "axis_nbounds"), np.zeros((n_time, 2))),
        },
        coords={
            "time": np.arange(n_time),
            "nav_lon": (("y", "x"), lon2d),
            "nav_lat": (("y", "x"), lat2d),
        },
    )
    inp = tmp_path / "in.nc"
    out_auto = tmp_path / "out_auto.nc"
    out_ex = tmp_path / "out_ex.nc"
    ds.to_netcdf(inp)

    assert (
        main(
            [
                str(inp),
                "-o",
                str(out_auto),
                "-m",
                "nearest",
                "--dlon",
                "2",
                "--dlat",
                "2",
                "--lon",
                "nav_lon",
                "--lat",
                "nav_lat",
            ]
        )
        == 0
    )
    got = xr.open_dataset(out_auto)
    assert "ssh" in got and "temp" in got
    assert "time_counter_bounds" not in got
    assert got["lon"].ndim == 1
    got.close()

    assert (
        main(
            [
                str(inp),
                "-o",
                str(out_ex),
                "-m",
                "nearest",
                "--dlon",
                "2",
                "--dlat",
                "2",
                "--lon",
                "nav_lon",
                "--lat",
                "nav_lat",
                "--variables",
                "ssh,temp",
                "--exclude",
                "temp",
            ]
        )
        == 0
    )
    got2 = xr.open_dataset(out_ex)
    assert list(got2.data_vars) == ["ssh"]
    got2.close()
