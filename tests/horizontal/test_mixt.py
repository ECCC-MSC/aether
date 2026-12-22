"""Resolution-adaptive ``mixt`` / ``mixtbc`` blend (aggr + linear/cubic)."""

from __future__ import annotations

import numpy as np
import pytest

from aether import Regridder
from aether.aggregation import build_aggregation_coo
from aether.build import apply_weights, build_weights
from aether.grid import Grid
from aether.mixt import MIXT_THRESHOLD, MIXTBC_THRESHOLD, mixt_threshold

pytestmark = pytest.mark.h0


def _l(lon, lat):
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    return Grid(lon2d, lat2d, grtyp="L", x_axis=lon, y_axis=lat)


def _row_nnz(w, dst_flat: int) -> int:
    return int(np.sum(w.row == dst_flat))


def test_mixt_thresholds():
    assert mixt_threshold("mixt") == MIXT_THRESHOLD == 5
    assert mixt_threshold("mixtbc") == MIXTBC_THRESHOLD == 13


def test_mixt_build_meta():
    src = _l(np.linspace(-2, 2, 5), np.linspace(-2, 2, 5))
    dst = _l(np.linspace(-2, 2, 3), np.linspace(-2, 2, 3))
    w = build_weights(src, dst, method="mixt", extrap="value")
    assert "approx" not in w.meta
    assert w.method == "mixt"
    assert w.meta.get("backend") in {"numpy_mixt", "mojo_mixt"}
    assert w.meta.get("mixt_threshold") == 5
    assert w.meta.get("stencil") == "linear"


def test_mixtbc_build_meta():
    src = _l(np.linspace(-2, 2, 5), np.linspace(-2, 2, 5))
    dst = _l(np.linspace(-2, 2, 3), np.linspace(-2, 2, 3))
    w = build_weights(src, dst, method="mixtbc", extrap="value")
    assert "approx" not in w.meta
    assert w.method == "mixtbc"
    assert w.meta.get("mixt_threshold") == 13
    assert w.meta.get("stencil") == "cubic"


def test_mixt_many_donors_uses_aggregation():
    """Fine→coarse center cell has nnz_aggr ≥ 5 → aggregation mean."""
    src = _l(np.linspace(-2, 2, 7), np.linspace(-2, 2, 7))
    dst = _l(np.linspace(-2, 2, 3), np.linspace(-2, 2, 3))
    a_row, _, _ = build_aggregation_coo(src, dst, nwgt=0)
    center = 1 * 3 + 1  # (j=1, i=1)
    assert int(np.sum(a_row == center)) >= 5

    field = np.arange(src.size, dtype=np.float64).reshape(src.shape)
    w_mixt = build_weights(src, dst, method="mixt", extrap="value", nwgt=0)
    w_avg = build_weights(src, dst, method="average", extrap="value", nwgt=0)
    out_m = apply_weights(field, w_mixt, out_shape=dst.shape, extrap_value=np.nan)
    out_a = apply_weights(field, w_avg, out_shape=dst.shape, extrap_value=np.nan)
    assert out_m[1, 1] == pytest.approx(out_a[1, 1])
    assert _row_nnz(w_mixt, center) == _row_nnz(w_avg, center)


def test_mixt_sparse_donors_uses_linear():
    """Coarse→fine: few aggr donors → stencil matches linear."""
    src = _l([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0])
    dst = _l(np.linspace(-1, 1, 5), np.linspace(-1, 1, 5))
    a_row, _, _ = build_aggregation_coo(src, dst, nwgt=0)
    # Pick a dest that is not a source node — typically nnz_aggr <= 1
    mid = 2 * 5 + 2
    assert int(np.sum(a_row == mid)) < 5

    field = np.cos(np.deg2rad(src.lat)) * np.sin(np.deg2rad(src.lon))
    w_mixt = build_weights(src, dst, method="mixt", extrap="value", nwgt=0)
    w_lin = build_weights(src, dst, method="linear", extrap="value")
    out_m = apply_weights(field, w_mixt, out_shape=dst.shape, extrap_value=np.nan)
    out_l = apply_weights(field, w_lin, out_shape=dst.shape, extrap_value=np.nan)
    assert out_m[2, 2] == pytest.approx(out_l[2, 2])
    assert _row_nnz(w_mixt, mid) == _row_nnz(w_lin, mid)


def test_mixt_constant_coarsen():
    src = _l(np.linspace(-4, 4, 9), np.linspace(-4, 4, 9))
    dst = _l(np.linspace(-4, 4, 3), np.linspace(-4, 4, 3))
    field = np.full(src.shape, 7.0)
    rg = Regridder(src, dst, method="mixt", extrap="value", nwgt=0)
    out = rg(field)
    finite = np.isfinite(out)
    assert finite.any()
    assert np.allclose(out[finite], 7.0)


def test_mixtbc_mid_count_uses_cubic():
    """5 ≤ nnz_aggr < 13 → mixtbc takes cubic, not aggregation."""
    src = _l(np.linspace(-2, 2, 7), np.linspace(-2, 2, 7))
    dst = _l(np.linspace(-2, 2, 3), np.linspace(-2, 2, 3))
    a_row, _, _ = build_aggregation_coo(src, dst, nwgt=0)
    center = 1 * 3 + 1
    n = int(np.sum(a_row == center))
    assert 5 <= n < 13, f"expected mid-range donor count, got {n}"

    field = np.arange(src.size, dtype=np.float64).reshape(src.shape)
    w_bc = build_weights(src, dst, method="mixtbc", extrap="value", nwgt=0)
    w_cub = build_weights(src, dst, method="cubic", extrap="value")
    w_avg = build_weights(src, dst, method="average", extrap="value", nwgt=0)
    out_bc = apply_weights(field, w_bc, out_shape=dst.shape, extrap_value=np.nan)
    out_c = apply_weights(field, w_cub, out_shape=dst.shape, extrap_value=np.nan)
    assert out_bc[1, 1] == pytest.approx(out_c[1, 1])
    assert _row_nnz(w_bc, center) == _row_nnz(w_cub, center)
    assert _row_nnz(w_bc, center) != _row_nnz(w_avg, center)


def test_mixtbc_many_donors_uses_aggregation():
    """nnz_aggr ≥ 13 → mixtbc keeps aggregation."""
    src = _l(np.linspace(-2, 2, 11), np.linspace(-2, 2, 11))
    dst = _l(np.linspace(-2, 2, 3), np.linspace(-2, 2, 3))
    a_row, _, _ = build_aggregation_coo(src, dst, nwgt=0)
    center = 1 * 3 + 1
    n = int(np.sum(a_row == center))
    assert n >= 13, f"expected ≥13 donors, got {n}"

    field = np.arange(src.size, dtype=np.float64).reshape(src.shape)
    w_bc = build_weights(src, dst, method="mixtbc", extrap="value", nwgt=0)
    w_avg = build_weights(src, dst, method="average", extrap="value", nwgt=0)
    out_bc = apply_weights(field, w_bc, out_shape=dst.shape, extrap_value=np.nan)
    out_a = apply_weights(field, w_avg, out_shape=dst.shape, extrap_value=np.nan)
    assert out_bc[1, 1] == pytest.approx(out_a[1, 1])
    assert _row_nnz(w_bc, center) == _row_nnz(w_avg, center)
