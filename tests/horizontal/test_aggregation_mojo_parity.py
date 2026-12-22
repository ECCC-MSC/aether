"""H0: Mojo ↔ NumPy aggregation COO parity."""

from __future__ import annotations

import numpy as np
import pytest

from aether import _mojo
from aether.aggregation import build_aggregation_coo
from aether.build import apply_weights, build_weights
from aether.grid import Grid
from aether.ocean_bdy import OceanBdy

pytestmark = [
    pytest.mark.h0,
    pytest.mark.skipif(
        not _mojo.available()
        or not hasattr(_mojo._load() or object(), "build_aggregation_coo"),
        reason="Mojo aggregation kernel unavailable",
    ),
]


def _l(lon, lat):
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    return Grid(lon2d, lat2d, grtyp="L", x_axis=lon, y_axis=lat)


def _coo_map(row, col, w):
    m = {}
    for r, c, ww in zip(row, col, w):
        key = (int(r), int(c))
        m[key] = m.get(key, 0.0) + float(ww)
    return m


def _assert_coo_close(a, b, *, tol=1e-12):
    ra, ca, wa = a
    rb, cb, wb = b
    ma, mb = _coo_map(ra, ca, wa), _coo_map(rb, cb, wb)
    assert ma.keys() == mb.keys(), (set(ma) - set(mb), set(mb) - set(ma))
    for k in ma:
        assert mb[k] == pytest.approx(ma[k], rel=tol, abs=tol), k


def _both_backends(monkeypatch, src, dst, **kw):
    monkeypatch.setenv("AETHER_BUILD_BACKEND", "numpy")
    np_coo = build_aggregation_coo(src, dst, **kw)
    monkeypatch.setenv("AETHER_BUILD_BACKEND", "mojo")
    mj_coo = build_aggregation_coo(src, dst, **kw)
    from aether import aggregation as aggregation_mod

    assert aggregation_mod.last_backend == "mojo_aggregation"
    return np_coo, mj_coo


def test_mojo_aggregation_matches_numpy(monkeypatch):
    src = _l(np.linspace(-3, 3, 7), np.linspace(-3, 3, 7))
    dst = _l(np.linspace(-3, 3, 3), np.linspace(-3, 3, 3))
    np_coo, mj_coo = _both_backends(monkeypatch, src, dst, nwgt=0)
    _assert_coo_close(np_coo, mj_coo)


def test_mojo_aggregation_nwgt_naggrmax(monkeypatch):
    src = _l(np.linspace(-2, 2, 5), np.linspace(-2, 2, 5))
    dst = _l(np.linspace(-2, 2, 3), np.linspace(-2, 2, 3))
    np_coo, mj_coo = _both_backends(
        monkeypatch, src, dst, nwgt=2, naggrmax=3
    )
    _assert_coo_close(np_coo, mj_coo)


def test_mojo_aggregation_wet_mask(monkeypatch):
    src = _l(np.linspace(-2, 2, 5), np.linspace(-2, 2, 5))
    dst = _l([0.0], [0.0])
    wet = np.ones(src.shape, dtype=bool)
    wet[0, :] = False
    wet[:, 0] = False
    np_coo, mj_coo = _both_backends(
        monkeypatch, src, dst, nwgt=0, src_valid=wet
    )
    _assert_coo_close(np_coo, mj_coo)


def test_mojo_aggregation_ocean_bdy(monkeypatch):
    src = _l(np.linspace(0, 10, 6), np.linspace(-2, 2, 5))
    dst = _l(np.linspace(0, 10, 8), np.linspace(-2, 2, 6))
    bdy = OceanBdy(nbdy="T", webdy=True, nrepeat=1, werepeat=2)
    np_coo, mj_coo = _both_backends(
        monkeypatch, src, dst, nwgt=2, dst_bdy=bdy
    )
    _assert_coo_close(np_coo, mj_coo)


def test_mojo_aggregation_half_even_rint(monkeypatch):
    """Direct kernel: numpy.rint half-to-even vs Mojo _rint_int."""
    fx = np.array(
        [0.5, 1.5, 2.5, 3.5, -0.5, -1.5, 0.0, 1.0, 2.49, 2.51],
        dtype=np.float64,
    )
    fy = np.zeros_like(fx)
    nx_d, ny_d, nx_s, ny_s = 8, 3, 10, 1
    meta = (nx_d, ny_d, nx_s, ny_s, 0, 50, 0, 0, 0, 0)
    mj = _mojo.build_aggregation(fx, fy, None, meta)

    from aether.aggregation import _build_aggregation_coo_numpy

    np_coo = _build_aggregation_coo_numpy(
        fx.reshape(ny_s, nx_s),
        fy.reshape(ny_s, nx_s),
        nx_s=nx_s,
        ny_s=ny_s,
        nx_d=nx_d,
        ny_d=ny_d,
        R=0,
        naggrmax=50,
        wet=None,
        dst_bdy=None,
    )
    _assert_coo_close(np_coo, mj)


def test_mojo_mixt_apply_matches_numpy(monkeypatch):
    src = _l(np.linspace(-2, 2, 7), np.linspace(-2, 2, 7))
    dst = _l(np.linspace(-2, 2, 3), np.linspace(-2, 2, 3))
    field = np.arange(src.size, dtype=np.float64).reshape(src.shape)
    monkeypatch.setenv("AETHER_BUILD_BACKEND", "numpy")
    w_np = build_weights(src, dst, method="mixt", extrap="value", nwgt=0)
    monkeypatch.setenv("AETHER_BUILD_BACKEND", "mojo")
    w_mj = build_weights(src, dst, method="mixt", extrap="value", nwgt=0)
    assert w_mj.meta.get("backend") == "mojo_mixt"
    out_np = apply_weights(field, w_np, out_shape=dst.shape, extrap_value=np.nan)
    out_mj = apply_weights(field, w_mj, out_shape=dst.shape, extrap_value=np.nan)
    np.testing.assert_allclose(out_mj, out_np, equal_nan=True, atol=1e-12)
