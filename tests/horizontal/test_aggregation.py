"""Index-box aggregation (``average`` / ``aggr``, ``nwgt`` / ``naggrmax``)."""

from __future__ import annotations

import numpy as np
import pytest

from aether import Regridder
from aether.aggregation import chebyshev_radius
from aether.build import apply_weights, build_weights
from aether.grid import Grid
from aether.methods import Method, normalize_method

pytestmark = pytest.mark.h0


def _l(lon, lat):
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    return Grid(lon2d, lat2d, grtyp="L", x_axis=lon, y_axis=lat)


def test_chebyshev_radius_fortran():
    assert chebyshev_radius(0) == 0
    assert chebyshev_radius(1) == 0
    assert chebyshev_radius(2) == 1
    assert chebyshev_radius(3) == 2


def test_average_build_not_proxy():
    src = _l(np.linspace(-2, 2, 5), np.linspace(-2, 2, 5))
    dst = _l(np.linspace(-2, 2, 3), np.linspace(-2, 2, 3))
    w = build_weights(src, dst, method="average", extrap="value")
    assert "approx" not in w.meta
    assert w.method == "average"
    assert w.meta.get("backend") in {"numpy_aggregation", "mojo_aggregation"}


def test_aggr_alias_equals_average():
    assert normalize_method("aggr") is Method.AVERAGE
    src = _l(np.linspace(-1, 1, 3), np.linspace(-1, 1, 3))
    dst = _l([0.0], [0.0])
    wa = build_weights(src, dst, method="average", extrap="value", nwgt=0)
    wb = build_weights(src, dst, method="aggr", extrap="value", nwgt=0)
    np.testing.assert_array_equal(wa.row, wb.row)
    np.testing.assert_array_equal(wa.col, wb.col)
    np.testing.assert_allclose(wa.weight, wb.weight)


def test_fine_2x2_to_one_cell_mean():
    """Four fine donors → one coarse cell: arithmetic mean."""
    src = _l([-0.25, 0.25], [-0.25, 0.25])
    dst = _l([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0])
    field = np.array([[1.0, 2.0], [3.0, 4.0]])
    w = build_weights(src, dst, method="average", extrap="value", nwgt=0)
    assert w.nnz == 4
    out = apply_weights(field, w, out_shape=dst.shape, extrap_value=np.nan)
    assert out[1, 1] == pytest.approx(2.5)
    assert np.isnan(out).sum() == 8


def test_constant_field_coarsen_constant():
    src = _l(np.linspace(-4, 4, 9), np.linspace(-4, 4, 9))
    dst = _l(np.linspace(-4, 4, 3), np.linspace(-4, 4, 3))
    field = np.full(src.shape, 7.0)
    rg = Regridder(src, dst, method="average", extrap="value", nwgt=0)
    out = rg(field)
    assert np.allclose(out, 7.0, equal_nan=False)


def test_nwgt2_increases_nnz():
    src = _l(np.linspace(-3, 3, 7), np.linspace(-3, 3, 7))
    dst = _l(np.linspace(-3, 3, 3), np.linspace(-3, 3, 3))
    w0 = build_weights(src, dst, method="average", extrap="value", nwgt=0)
    w2 = build_weights(src, dst, method="average", extrap="value", nwgt=2)
    assert w2.nnz > w0.nnz


def test_naggrmax_caps_and_renorms():
    src = _l(np.linspace(-2, 2, 5), np.linspace(-2, 2, 5))
    dst = _l([0.0], [0.0])
    w = build_weights(
        src, dst, method="average", extrap="value", nwgt=0, naggrmax=1
    )
    assert w.nnz == 1
    # Single donor → weight 1
    assert float(w.weight[0]) == pytest.approx(1.0)
    # Row sums ~1 for all dests that have donors
    for r in np.unique(w.row):
        assert float(np.sum(w.weight[w.row == r])) == pytest.approx(1.0)


def test_maximum_still_nearest_proxy():
    src = _l(np.linspace(-2, 2, 5), np.linspace(-2, 2, 5))
    dst = _l(np.linspace(-2, 2, 3), np.linspace(-2, 2, 3))
    w = build_weights(src, dst, method="maximum", extrap="value")
    assert w.meta.get("approx") == "nearest_proxy"
