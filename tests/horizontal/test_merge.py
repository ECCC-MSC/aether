"""GridMerge: adjacent same-projection tiles into one rectangle."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from aether import Grid, cut, merge_grids
from aether.errors import GridError

pytestmark = pytest.mark.h0


def _cube(ni: int = 20, nj: int = 16) -> xr.Dataset:
    g = Grid.from_rpn("L", ni, nj, lon0=-80.0, lat0=40.0, dlon=0.1, dlat=0.1)
    tt = np.arange(nj * ni, dtype=np.float32).reshape(nj, ni)
    return xr.Dataset(
        {"TT": (("y", "x"), tt)},
        coords={"lon": (("y", "x"), g.lon), "lat": (("y", "x"), g.lat)},
        attrs={"grtyp": "L", "ni": ni, "nj": nj},
    )


def test_merge_horizontal_abut():
    ds = _cube()
    a = cut(ds, (0, 0), (9, 7))
    b = cut(ds, (10, 0), (19, 7))
    out = merge_grids(a, b)
    assert out["TT"].shape == (8, 20)
    np.testing.assert_array_equal(out["TT"].values, ds["TT"].values[:8, :])


def test_merge_vertical_abut():
    ds = _cube()
    a = cut(ds, (0, 0), (9, 7))
    b = cut(ds, (0, 8), (9, 15))
    out = merge_grids(a, b)
    np.testing.assert_array_equal(out["TT"].values, ds["TT"].values[:, :10])


def test_merge_l_shape_errors():
    ds = _cube()
    a = cut(ds, (0, 0), (9, 7))
    b = cut(ds, (10, 0), (19, 7))
    c = cut(ds, (0, 8), (9, 15))
    with pytest.raises(GridError, match="rectangle"):
        merge_grids(a, b, c)


def test_merge_overlap_errors():
    ds = _cube()
    a = cut(ds, (0, 0), (10, 15))
    b = cut(ds, (8, 0), (19, 15))
    with pytest.raises(GridError, match="overlap"):
        merge_grids(a, b)


def test_merge_full_identity():
    ds = _cube()
    a = cut(ds, (0, 0), (9, 15))
    b = cut(ds, (10, 0), (19, 15))
    out = merge_grids(a, b)
    np.testing.assert_array_equal(out["TT"].values, ds["TT"].values)


def test_merge_three_irregular_rectangle():
    ds = _cube()
    tiles = [
        cut(ds, (0, 0), (9, 7)),
        cut(ds, (10, 0), (19, 7)),
        cut(ds, (0, 8), (19, 15)),
    ]
    out = merge_grids(*tiles)
    np.testing.assert_array_equal(out["TT"].values, ds["TT"].values)


def test_merge_list_form_and_fewer_than_two():
    ds = _cube()
    a = cut(ds, (0, 0), (9, 15))
    b = cut(ds, (10, 0), (19, 15))
    out = merge_grids([a, b])
    np.testing.assert_array_equal(out["TT"].values, ds["TT"].values)
    with pytest.raises(GridError, match="2\\+"):
        merge_grids(a)


def test_merge_mixed_grtyp_errors():
    ds = _cube()
    a = cut(ds, (0, 0), (9, 15))
    g = Grid.from_rpn("A", 72, 36)
    b = xr.Dataset(
        {"TT": (("y", "x"), np.zeros((36, 72), dtype=np.float32))},
        coords={"lon": (("y", "x"), g.lon), "lat": (("y", "x"), g.lat)},
        attrs={"grtyp": "A", "ni": 72, "nj": 36},
    )
    with pytest.raises(GridError, match="mixed grtyp"):
        merge_grids(a, b)


def test_merge_u_yinyang_errors():
    lon = np.linspace(-90, 90, 10 * 8).reshape(8, 10)
    lat = np.linspace(20, 60, 10 * 8).reshape(8, 10)
    g = Grid.from_lonlat(lon, lat, grtyp="U", yin_ny=4)
    ds = xr.Dataset(
        {"TT": (("y", "x"), np.arange(8 * 10, dtype=np.float32).reshape(8, 10))},
        coords={"lon": (("y", "x"), g.lon), "lat": (("y", "x"), g.lat)},
        attrs={"grtyp": "U", "ni": 10, "nj": 8, "yin_ny": 4},
    )
    a = cut(ds, (0, 0), (4, 3))
    b = cut(ds, (5, 0), (9, 3))
    assert a.attrs.get("grtyp") == "U" or Grid.from_dataset(a).grtyp == "U"
    with pytest.raises(GridError, match="Yin-Yang"):
        merge_grids(a, b)
