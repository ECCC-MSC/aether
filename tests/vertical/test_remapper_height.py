"""V0: VerticalRemapper height ASL/AGL + FIXED/ABORT."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from aether import VerticalRemapper, levels, vinterp
from aether.errors import ExtrapAbort, MethodError

pytestmark = pytest.mark.v0


def _height_cube(
    *,
    levels_m: np.ndarray,
    ny: int = 3,
    nx: int = 4,
    n_time: int = 1,
    kind: str = "height_asl",
) -> xr.DataArray:
    n_lev = int(levels_m.size)
    base = np.arange(n_lev, dtype=np.float64).reshape(n_lev, 1, 1)
    data = np.broadcast_to(base, (n_time, n_lev, ny, nx)).copy()
    std = "height" if kind == "height_asl" else "height_above_ground"
    return xr.DataArray(
        data,
        dims=("time", "vertical", "y", "x"),
        coords={
            "time": np.arange(n_time),
            "vertical": ("vertical", levels_m, {"units": "m", "standard_name": std}),
            "y": np.arange(ny),
            "x": np.arange(nx),
        },
        name="TT",
        attrs={"vctype": "height_asl" if kind == "height_asl" else "height_agl"},
    )


def test_height_identity_subset():
    src_m = np.array([0.0, 500.0, 1000.0])
    da = _height_cube(levels_m=src_m)
    dst = levels.height_asl_m([0.0, 1000.0])
    out = vinterp(da, to=dst, method="linear", extrap="clamp")
    assert out.shape == (1, 2, 3, 4)
    np.testing.assert_allclose(out.sel(vertical=0).values, 0.0, atol=1e-12)
    np.testing.assert_allclose(out.sel(vertical=1000).values, 2.0, atol=1e-12)
    assert out.vertical.attrs["units"] == "m"
    assert out.vertical.attrs["positive"] == "up"
    assert out.vertical.attrs["standard_name"] == "height"


def test_height_midpoint_500m():
    src_m = np.array([0.0, 1000.0])
    da = _height_cube(levels_m=src_m, n_time=1)
    out = vinterp(da, to=levels.height_asl_m([500.0]), method="linear")
    np.testing.assert_allclose(out.values, 0.5, atol=1e-12)


def test_height_fixed_above_fills():
    src_m = np.array([0.0, 500.0, 1000.0])
    da = _height_cube(levels_m=src_m)
    out = VerticalRemapper(
        levels.height_asl_m([500.0, 1500.0]),
        method="linear",
        extrap="fixed",
        extrap_value_above=-300,
        extrap_value_below=-300,
    )(da)
    np.testing.assert_allclose(out.sel(vertical=500).values, 1.0, atol=1e-12)
    np.testing.assert_allclose(out.sel(vertical=1500).values, -300.0, atol=1e-12)


def test_height_abort_above_raises():
    src_m = np.array([0.0, 500.0, 1000.0])
    da = _height_cube(levels_m=src_m)
    vr = VerticalRemapper(
        levels.height_asl_m([1500.0]),
        method="linear",
        extrap="abort",
    )
    with pytest.raises(ExtrapAbort):
        vr(da)


def test_height_agl_nearest_and_gz_pressure():
    src_m = np.array([0.0, 1000.0])
    da = _height_cube(levels_m=src_m, kind="height_agl")
    out = vinterp(
        da, to=levels.height_agl_m([0.0, 1000.0]), method="nearest", extrap="clamp"
    )
    np.testing.assert_allclose(out.sel(vertical=0).values, 0.0, atol=1e-12)
    np.testing.assert_allclose(out.sel(vertical=1000).values, 1.0, atol=1e-12)
    assert out.vertical.attrs["standard_name"] == "height_above_ground"

    # pressure → ASL via 3-D GZ (no hydrostatic invention)
    ny, nx = 2, 3
    lev = np.array([1000.0, 850.0, 500.0])
    tt = np.arange(3, dtype=np.float64).reshape(3, 1, 1) + np.zeros((3, ny, nx))
    gz = np.array([0.0, 1500.0, 5000.0]).reshape(3, 1, 1) + np.zeros((3, ny, nx))
    ds = xr.Dataset(
        {
            "TT": (("vertical", "y", "x"), tt, {"vctype": "pressure"}),
            "GZ": (("vertical", "y", "x"), gz, {"fst_nomvar": "GZ", "units": "m"}),
        },
        coords={"vertical": lev, "y": np.arange(ny), "x": np.arange(nx)},
    )
    out_p = VerticalRemapper(
        levels.height_asl_m([0.0, 1500.0]),
        method="linear",
        extrap="clamp",
        surface="GZ",
    )(ds, variables=["TT"])
    np.testing.assert_allclose(out_p["TT"].sel(vertical=0).values, 0.0, atol=1e-12)
    np.testing.assert_allclose(out_p["TT"].sel(vertical=1500).values, 1.0, atol=1e-12)


def test_missing_gz_raises():
    lev = np.array([1000.0, 850.0])
    tt = xr.DataArray(
        np.ones((2, 2, 2)),
        dims=("vertical", "y", "x"),
        coords={"vertical": lev},
        attrs={"vctype": "pressure"},
        name="TT",
    )
    with pytest.raises(MethodError, match="GZ"):
        VerticalRemapper(levels.height_asl_m([100.0]))(tt)


def test_unstamped_gz_defaults_to_dam():
    """open_fst often omits GZ units; RPN/Spooki GZ is dam (IV/24)."""
    ny, nx = 2, 3
    lev = np.array([1000.0, 850.0, 500.0])
    tt = np.arange(3, dtype=np.float64).reshape(3, 1, 1) + np.zeros((3, ny, nx))
    # Heights in dam: 0, 150, 500 → 0, 1500, 5000 m
    gz = np.array([0.0, 150.0, 500.0]).reshape(3, 1, 1) + np.zeros((3, ny, nx))
    ds = xr.Dataset(
        {
            "TT": (("vertical", "y", "x"), tt, {"vctype": "pressure"}),
            "GZ": (("vertical", "y", "x"), gz, {"fst_nomvar": "GZ"}),
        },
        coords={"vertical": lev, "y": np.arange(ny), "x": np.arange(nx)},
    )
    out = VerticalRemapper(
        levels.height_asl_m([0.0, 1500.0, 5000.0]),
        method="linear",
        extrap="clamp",
    )(ds, variables=["TT"])
    np.testing.assert_allclose(out["TT"].sel(vertical=0).values, 0.0, atol=1e-12)
    np.testing.assert_allclose(out["TT"].sel(vertical=1500).values, 1.0, atol=1e-12)
    np.testing.assert_allclose(out["TT"].sel(vertical=5000).values, 2.0, atol=1e-12)


def test_to_metres_median_dam_heuristic():
    """Upper-air GZ in dam exceeds 5000; nanmax heuristic must not win."""
    from aether.vertical._remapper import _to_metres

    # Column tops ~6500 dam (~65 km); median mid-trop ~1300 dam.
    gz = np.array([0.0, 150.0, 500.0, 1300.0, 6500.0], dtype=np.float64)
    dest = np.array([1000.0, 2000.0, 6000.0], dtype=np.float64)
    got = _to_metres(gz, None, dest)
    np.testing.assert_allclose(got, gz * 10.0, atol=1e-12)


def test_height_lapserate_guides_are_per_dam():
    """Spooki --valueAbove/--valueBelow are K/dam; height path is metres (IV/46)."""
    src_m = np.array([0.0, 1000.0])
    da = _height_cube(levels_m=src_m)
    # Above top: T_edge=1 (level index 1), guide_up=3.0 → +3 K per dam = +0.3 K/m.
    # At 1100 m: 1 + 0.3 * 100 = 31.
    out = VerticalRemapper(
        levels.height_asl_m([1100.0]),
        method="linear",
        extrap="lapserate",
        extrap_value_above=3.0,
        extrap_value_below=2.0,
    )(da)
    np.testing.assert_allclose(out.values, 31.0, atol=1e-9)
