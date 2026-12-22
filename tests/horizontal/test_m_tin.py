"""H0: M-grid TIN — construct + barycentric nearest/linear/cubic + cons."""

from __future__ import annotations

import numpy as np
import pytest

from aether import MethodError, Regridder, grids
from aether.grid import Grid

pytestmark = pytest.mark.h0


def _square_tin():
    """Unit square split into two triangles; nodes 0..3.

    3 ---- 2
    |    / |
    |  /   |
    0 ---- 1
    """
    lon = np.array([0.0, 10.0, 10.0, 0.0])
    lat = np.array([0.0, 0.0, 10.0, 10.0])
    idx = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    return Grid.from_rpn("M", lon.size, 1, ax=lon, ay=lat, idx=idx)


def test_m_from_rpn_requires_idx():
    with pytest.raises(Exception, match="idx"):
        Grid.from_rpn("M", 4, 1, ax=[0, 1, 1, 0], ay=[0, 0, 1, 1])


def test_m_node_identity_nearest_and_linear():
    src = _square_tin()
    # Dest = same node lon/lat as a Y-like point set
    dst = Grid(src.lon.copy(), src.lat.copy(), grtyp="Y")
    field = np.array([[1.0, 2.0, 3.0, 4.0]])
    for method in ("nearest", "linear"):
        rg = Regridder(src, dst, method=method, extrap="undef")
        out = rg(field)
        np.testing.assert_allclose(out, field, atol=1e-12)


def test_m_centroid_linear_barycentric():
    """Centroid of lower-right triangle → equal blend of nodes 0,1,2."""
    src = _square_tin()
    # Centroid of triangle (0,1,2): lon=20/3, lat=10/3
    dst = grids.latlon(np.array([20.0 / 3.0]), np.array([10.0 / 3.0]))
    field = np.array([[10.0, 20.0, 30.0, 40.0]])
    rg = Regridder(src, dst, method="linear", extrap="undef")
    out = rg(field)
    expect = (10.0 + 20.0 + 30.0) / 3.0
    assert out.shape == dst.shape
    np.testing.assert_allclose(float(out.ravel()[0]), expect, atol=1e-10)


def test_m_centroid_nearest_picks_max_bary():
    src = _square_tin()
    # Point near node 1 inside triangle 0-1-2
    dst = grids.latlon(np.array([9.0]), np.array([0.5]))
    field = np.array([[1.0, 100.0, 1.0, 1.0]])
    rg = Regridder(src, dst, method="nearest", extrap="undef")
    out = rg(field)
    assert float(out.ravel()[0]) == 100.0


def test_m_off_mesh_undef():
    src = _square_tin()
    dst = grids.latlon(np.array([50.0]), np.array([50.0]))
    field = np.ones(src.shape)
    rg = Regridder(src, dst, method="linear", extrap="undef")
    out = rg(field)
    assert not np.isfinite(out).any()


def test_m_cubic_matches_linear_bary():
    """georef IR_CUBIC on M is barycentric linear — aether stamps approx."""
    from aether.build import build_weights

    src = _square_tin()
    dst = grids.latlon(np.array([20.0 / 3.0, 5.0]), np.array([10.0 / 3.0, 5.0]))
    w_lin = build_weights(src, dst, method="linear", extrap="undef")
    w_cub = build_weights(src, dst, method="cubic", extrap="undef")
    assert w_cub.meta.get("approx") == "linear_bary_on_tin"
    np.testing.assert_array_equal(w_cub.row, w_lin.row)
    np.testing.assert_array_equal(w_cub.col, w_lin.col)
    np.testing.assert_allclose(w_cub.weight, w_lin.weight, atol=1e-15)
    field = np.array([[10.0, 20.0, 30.0, 40.0]])
    out_c = Regridder(src, dst, method="cubic", extrap="undef")(field)
    out_l = Regridder(src, dst, method="linear", extrap="undef")(field)
    np.testing.assert_allclose(out_c, out_l, atol=1e-12)


def test_m_conservative_constant_to_l():
    src = _square_tin()
    dst = grids.latlon(np.linspace(1.0, 9.0, 5), np.linspace(1.0, 9.0, 5))
    field = np.full(src.shape, 7.0)
    rg = Regridder(src, dst, method="normalized_conservative", extrap="value")
    assert rg.weights.meta.get("backend") == "numpy_tin_conservative"
    out = rg(field)
    finite = np.isfinite(out)
    assert finite.any()
    np.testing.assert_allclose(out[finite], 7.0, atol=1e-6)


def test_m_conservative_row_sums_normalized():
    from aether.build import build_weights

    src = _square_tin()
    dst = grids.latlon(np.linspace(1.0, 9.0, 4), np.linspace(1.0, 9.0, 4))
    w = build_weights(src, dst, method="normalized_conservative", extrap="value")
    for r in np.unique(w.row):
        s = float(np.sum(w.weight[w.row == r]))
        assert s == pytest.approx(1.0, abs=1e-9)


def test_m_conservative_rejects_dest_m():
    src = _square_tin()
    dst = _square_tin()
    with pytest.raises(MethodError, match="dest grtyp M"):
        Regridder(src, dst, method="conservative", extrap="value")
