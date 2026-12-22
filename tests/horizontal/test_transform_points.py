"""transform_points — shape-preserving latlon / ij location maps."""

from __future__ import annotations

import numpy as np
import pytest

from aether import Grid, GridError, grids, transform_points

pytestmark = pytest.mark.h0


def _regional_l(*, nlon: int = 21, nlat: int = 11) -> Grid:
    lon = np.linspace(-40.0, 40.0, nlon)
    lat = np.linspace(20.0, 60.0, nlat)
    return grids.latlon(lon, lat)


def test_latlon_list_pairs_matches_ll_to_xy():
    src = _regional_l()
    dst = Grid.from_rpn("N", 21, 21, ig1=10, ig2=10, ig3=50000, ig4=0)
    pts = [(45.5019, -73.5674), (43.6511, -79.3470), (49.2827, -123.1207)]
    out = transform_points(pts, src, dst)
    assert isinstance(out, list)
    assert len(out) == 3
    assert all(isinstance(p, tuple) and len(p) == 2 for p in out)

    lats = np.array([p[0] for p in pts])
    lons = np.array([p[1] for p in pts])
    i_ref, j_ref = dst.ll_to_xy(lons, lats)
    for (j, i), jr, ir in zip(out, j_ref, i_ref):
        assert j == pytest.approx(float(jr), abs=1e-9)
        assert i == pytest.approx(float(ir), abs=1e-9)


def test_latlon_two_lists_and_ndarrays():
    src = _regional_l()
    dst = Grid.from_rpn("N", 21, 21, ig1=10, ig2=10, ig3=50000, ig4=0)
    lats = [45.5, 43.7]
    lons = [-73.6, -79.3]

    j_list, i_list = transform_points(lats, lons, src, dst)
    assert isinstance(j_list, list) and isinstance(i_list, list)

    la = np.asarray(lats, dtype=np.float64)
    lo = np.asarray(lons, dtype=np.float64)
    j_arr, i_arr = transform_points(la, lo, src, dst)
    assert isinstance(j_arr, np.ndarray) and isinstance(i_arr, np.ndarray)

    i_ref, j_ref = dst.ll_to_xy(lo, la)
    np.testing.assert_allclose(j_arr, j_ref)
    np.testing.assert_allclose(i_arr, i_ref)
    np.testing.assert_allclose(j_list, j_ref)
    np.testing.assert_allclose(i_list, i_ref)


def test_latlon_nx2_array():
    src = _regional_l()
    dst = Grid.from_rpn("N", 21, 21, ig1=10, ig2=10, ig3=50000, ig4=0)
    lats = np.array([45.5, 43.7])
    lons = np.array([-73.6, -79.3])
    arr = np.column_stack([lats, lons])
    out = transform_points(arr, src, dst)
    assert isinstance(out, np.ndarray)
    assert out.shape == (2, 2)
    i_ref, j_ref = dst.ll_to_xy(lons, lats)
    np.testing.assert_allclose(out[:, 0], j_ref)
    np.testing.assert_allclose(out[:, 1], i_ref)


def test_ij_identity_on_l():
    g = _regional_l()
    # Interior fractional indices
    j = np.array([2.0, 5.5, 8.0])
    i = np.array([3.0, 10.25, 15.0])
    j_out, i_out = transform_points(j, i, g, g, coords="ij")
    np.testing.assert_allclose(j_out, j, atol=1e-6)
    np.testing.assert_allclose(i_out, i, atol=1e-6)


def test_ij_l_to_n_finite():
    src = _regional_l()
    dst = Grid.from_rpn("N", 21, 21, ig1=10, ig2=10, ig3=50000, ig4=0)
    pts = [(3.0, 5.0), (6.0, 12.0)]
    out = transform_points(pts, src, dst, coords="ij")
    assert len(out) == 2
    for j, i in out:
        assert np.isfinite(j) and np.isfinite(i)


def test_tuple_pairs_preserved():
    src = _regional_l()
    dst = src
    pts = ((45.0, -70.0), (50.0, -80.0))
    out = transform_points(pts, src, dst)
    assert isinstance(out, tuple)


def test_bad_coords_and_shapes():
    src = _regional_l()
    dst = src
    with pytest.raises(GridError, match="coords"):
        transform_points([(45.0, -70.0)], src, dst, coords="xyz")
    with pytest.raises(GridError, match="length mismatch"):
        transform_points([45.0, 46.0], [-70.0], src, dst)
    with pytest.raises(GridError, match="must be a Grid"):
        transform_points([(45.0, -70.0)], "nope", dst)
    with pytest.raises(GridError, match="transform_points"):
        transform_points([(45.0, -70.0)], src)
