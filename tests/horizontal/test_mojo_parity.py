"""H0: Mojo ↔ NumPy stencil COO parity (float64; max|Δw| ≤ 1e-12, exact keys)."""

from __future__ import annotations

import numpy as np
import pytest

from aether import _mojo
from aether.errors import ExtrapAbort
from aether.methods import Extrap, Method
from aether.vectorized import build_stencil_vectorized

pytestmark = [
    pytest.mark.h0,
    pytest.mark.skipif(not _mojo.available(), reason="Mojo kernels unavailable"),
]

METHODS = (Method.NEAREST, Method.BILINEAR, Method.CUBIC)
EXTRAPS_COO = (Extrap.UNDEF, Extrap.VALUE, Extrap.NEAREST)
PERIODIC = (False, True)
# False: Python-list reference kernel; True: span writeback into prealloc numpy.
FAST = (False, True)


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


def _fx_fy(n: int, nx: int, ny: int, *, seed: int = 0, include_oob: bool = True):
    rng = np.random.default_rng(seed)
    fx = rng.uniform(-0.5, nx - 0.5, size=n)
    fy = rng.uniform(-0.5, ny - 0.5, size=n)
    # Interior points for cubic stability
    fx[0] = 2.3
    fy[0] = 2.7
    if include_oob:
        fx[-1] = -1.2
        fy[-1] = ny + 0.8
    return fx.astype(np.float64), fy.astype(np.float64)


@pytest.mark.parametrize("fast", FAST)
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("periodic_lon", PERIODIC)
@pytest.mark.parametrize("extrap", EXTRAPS_COO)
def test_mojo_stencil_matches_numpy(method, periodic_lon, extrap, fast):
    nx, ny, n = 12, 10, 40
    fx, fy = _fx_fy(n, nx, ny, seed=hash((method.value, periodic_lon, extrap.value)) % 2**31)
    np_coo = build_stencil_vectorized(
        fx, fy, nx, ny, method, extrap, periodic_lon=periodic_lon
    )
    mj_coo = _mojo.build_stencil(
        fx, fy, nx, ny, method.value, extrap.value, periodic_lon=periodic_lon, fast=fast
    )
    _assert_coo_close(np_coo, mj_coo)


@pytest.mark.parametrize("fast", FAST)
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("periodic_lon", PERIODIC)
def test_mojo_abort_matches_numpy(method, periodic_lon, fast):
    nx, ny = 12, 10
    # Lon may wrap when periodic; latitude OOB always aborts.
    fx = np.array([3.5, 4.0], dtype=np.float64)
    fy = np.array([-2.0, 4.0], dtype=np.float64)
    with pytest.raises(ExtrapAbort):
        build_stencil_vectorized(
            fx, fy, nx, ny, method, Extrap.ABORT, periodic_lon=periodic_lon
        )
    with pytest.raises(ExtrapAbort):
        _mojo.build_stencil(
            fx, fy, nx, ny, method.value, "abort", periodic_lon=periodic_lon, fast=fast
        )


@pytest.mark.parametrize("fast", FAST)
def test_mojo_stencil_stress_no_corruption(fast):
    """Catch read-after-free / pointer-class corruption in numpy buffer access."""
    nx, ny, n = 32, 24, 5000
    fx, fy = _fx_fy(n, nx, ny, seed=99, include_oob=False)
    # Keep points inside cubic halo
    fx = np.clip(fx, 1.1, nx - 3.1)
    fy = np.clip(fy, 1.1, ny - 3.1)
    np_coo = build_stencil_vectorized(
        fx, fy, nx, ny, Method.BILINEAR, Extrap.VALUE, periodic_lon=False
    )
    mj_coo = _mojo.build_stencil(
        fx, fy, nx, ny, "bilinear", "value", periodic_lon=False, fast=fast
    )
    _assert_coo_close(np_coo, mj_coo)
    assert np.all(np.isfinite(mj_coo[2]))
    assert np.all(mj_coo[1] >= 0)
    assert np.all(mj_coo[1] < nx * ny)


@pytest.mark.parametrize("method", METHODS)
def test_mojo_fast_matches_list_kernel_large(method):
    """Fast span kernel == list kernel well past the n=4096 corruption threshold."""
    nx, ny, n = 64, 48, 200_000
    fx, fy = _fx_fy(n, nx, ny, seed=7, include_oob=False)
    fx = np.clip(fx, 1.1, nx - 3.1)
    fy = np.clip(fy, 1.1, ny - 3.1)
    ref = _mojo.build_stencil(
        fx, fy, nx, ny, method.value, "value", periodic_lon=False, fast=False
    )
    got = _mojo.build_stencil(
        fx, fy, nx, ny, method.value, "value", periodic_lon=False, fast=True
    )
    for a, b in zip(ref, got):
        np.testing.assert_array_equal(a, b)
