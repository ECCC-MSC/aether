"""KD nearest tie-break (#39) and nearest src_idx lock/import."""

from __future__ import annotations

import numpy as np
import pytest

from aether.errors import WeightError
from aether.grids._common import curvilinear_nearest_xy
from aether.weights import Weights, assert_nearest_src_idx

pytestmark = pytest.mark.h0


def test_equidistant_tie_picks_min_flat_index():
    # Two source points symmetric about lon=0 on the equator; dest at midpoint.
    # Flat indices: west=0, east=1 → min flat wins.
    glon = np.array([[-1.0, 1.0]], dtype=np.float64)
    glat = np.array([[0.0, 0.0]], dtype=np.float64)
    qlo = np.array([[0.0]], dtype=np.float64)
    qla = np.array([[0.0]], dtype=np.float64)
    ii, jj = curvilinear_nearest_xy(glon, glat, qlo, qla, far_gate=False)
    assert float(ii.ravel()[0]) == 0.0
    assert float(jj.ravel()[0]) == 0.0

    # Swap column order so the geographically-west point is flat index 1.
    glon_swapped = np.array([[1.0, -1.0]], dtype=np.float64)
    glat_swapped = np.array([[0.0, 0.0]], dtype=np.float64)
    ii2, jj2 = curvilinear_nearest_xy(
        glon_swapped, glat_swapped, qlo, qla, far_gate=False
    )
    # Min flat index is still 0 (now the east point in lon space).
    assert float(ii2.ravel()[0]) == 0.0
    assert float(jj2.ravel()[0]) == 0.0


def test_four_way_corner_tie_picks_min_flat():
    # Dest at center of a 2x2 cell square → four equidistant corners.
    glon = np.array([[-1.0, 1.0], [-1.0, 1.0]], dtype=np.float64)
    glat = np.array([[-1.0, -1.0], [1.0, 1.0]], dtype=np.float64)
    qlo = np.array([[0.0]], dtype=np.float64)
    qla = np.array([[0.0]], dtype=np.float64)
    ii, jj = curvilinear_nearest_xy(glon, glat, qlo, qla, far_gate=False)
    # Flat 0 is (j=0,i=0).
    assert float(ii.ravel()[0]) == 0.0
    assert float(jj.ravel()[0]) == 0.0


def test_from_nearest_src_idx_builds_dense_nearest():
    src_idx = np.array([2, 0, 1, 2], dtype=np.int64)
    w = Weights.from_nearest_src_idx(src_idx, n_src=3)
    assert w.n_dst == 4 and w.n_src == 3
    assert w.method == "nearest"
    np.testing.assert_array_equal(w.row, np.arange(4))
    np.testing.assert_array_equal(w.col, src_idx)
    np.testing.assert_array_equal(w.weight, np.ones(4))
    assert w.meta.get("nearest_src_idx_lock") is True
    assert_nearest_src_idx(w, src_idx)


def test_from_nearest_src_idx_rejects_bad_indices():
    with pytest.raises(WeightError, match="out of range"):
        Weights.from_nearest_src_idx(np.array([0, 3]), n_src=3)
    with pytest.raises(WeightError, match="finite"):
        Weights.from_nearest_src_idx(np.array([0.0, np.nan]), n_src=2)
    with pytest.raises(WeightError, match="n_src"):
        Weights.from_nearest_src_idx(np.array([0]), n_src=0)


def test_assert_nearest_src_idx_reports_mismatch():
    w = Weights.from_nearest_src_idx(np.array([0, 1, 0]), n_src=2)
    with pytest.raises(AssertionError, match="mismatch"):
        assert_nearest_src_idx(w, np.array([0, 0, 0]))
