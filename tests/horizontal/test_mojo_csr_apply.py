"""Mojo CSR SpMV parity vs SciPy (A10)."""

from __future__ import annotations

import os

import numpy as np
import pytest

from aether import Regridder, grids
from aether import _mojo
from aether import build as abuild
from aether.vectorized import apply_weights_vectorized

pytestmark = pytest.mark.h0


@pytest.fixture(scope="module")
def bilinear_weights():
    src = grids.global_latlon(dlon=2.0, dlat=2.0)
    dst = grids.global_latlon(dlon=4.0, dlat=4.0)
    return Regridder(src, dst, method="bilinear", extrap="undef").weights, src, dst


def test_csr_buffers_cached(bilinear_weights):
    w, _, _ = bilinear_weights
    a = w.csr_buffers(np.float64)
    b = w.csr_buffers(np.float64)
    assert a is b
    indptr, indices, data = a
    assert indptr.dtype == np.int64
    assert indices.dtype == np.int64
    assert data.dtype == np.float64
    assert indptr.shape == (w.n_dst + 1,)
    c32 = w.csr_buffers(np.float32)
    assert c32[2].dtype == np.float32
    assert w.csr_buffers(np.float32) is c32


@pytest.mark.skipif(not _mojo.available(), reason="Mojo kernels unavailable")
@pytest.mark.parametrize("n_fields", [1, 5])
def test_mojo_csr_matches_scipy(bilinear_weights, n_fields):
    """Mojo CSR SpMV is float64-only (#44); match SciPy float64 apply."""
    w, _, _ = bilinear_weights
    if not hasattr(_mojo._load(), "apply_weights_csr"):
        _mojo._reload()
    assert hasattr(_mojo._load(), "apply_weights_csr")

    rng = np.random.default_rng(11)
    flat = rng.standard_normal((n_fields, w.n_src)).astype(np.float64)
    indptr, indices, data = w.csr_buffers(np.float64)
    got = _mojo.apply_weights_csr(flat, indptr, indices, data, float("nan"))
    ref = apply_weights_vectorized(
        flat,
        w.row,
        w.col,
        w.weight,
        w.n_dst,
        float("nan"),
        csr=w.csr(np.float64),
        touched=w.touched(),
        dtype=np.float64,
    )
    assert got.shape == ref.shape
    assert got.dtype == np.float64
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12, equal_nan=True)


@pytest.mark.skipif(not _mojo.available(), reason="Mojo kernels unavailable")
def test_mojo_csr_promotes_float32_inputs(bilinear_weights):
    """f32 field/CSR data are promoted; wrapper returns float64 (#44)."""
    w, _, _ = bilinear_weights
    if not hasattr(_mojo._load(), "apply_weights_csr"):
        _mojo._reload()
    rng = np.random.default_rng(13)
    flat32 = rng.standard_normal((2, w.n_src)).astype(np.float32)
    indptr, indices, data32 = w.csr_buffers(np.float32)
    got = _mojo.apply_weights_csr(flat32, indptr, indices, data32, float("nan"))
    assert got.dtype == np.float64
    # Same promotion the wrapper performs: cast demoted CSR data back to f64.
    from scipy.sparse import csr_matrix

    mat = csr_matrix(
        (
            np.asarray(data32, dtype=np.float64),
            np.asarray(indices, dtype=np.int64),
            np.asarray(indptr, dtype=np.int64),
        ),
        shape=(w.n_dst, w.n_src),
    )
    ref = (mat @ flat32.astype(np.float64).T).T
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12, equal_nan=True)


@pytest.mark.skipif(not _mojo.available(), reason="Mojo kernels unavailable")
def test_apply_backend_mojo_matches_scipy(bilinear_weights):
    w, src, dst = bilinear_weights
    if not hasattr(_mojo._load(), "apply_weights_csr"):
        _mojo._reload()
    rng = np.random.default_rng(12)
    cube = rng.standard_normal((3, src.ny, src.nx))
    prev = os.environ.get("AETHER_APPLY_BACKEND")
    try:
        os.environ["AETHER_APPLY_BACKEND"] = "scipy"
        ref = abuild.apply_weights(cube, w, out_shape=dst.shape)
        os.environ["AETHER_APPLY_BACKEND"] = "mojo"
        got = abuild.apply_weights(cube, w, out_shape=dst.shape)
    finally:
        if prev is None:
            os.environ.pop("AETHER_APPLY_BACKEND", None)
        else:
            os.environ["AETHER_APPLY_BACKEND"] = prev
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12, equal_nan=True)
