"""Apply-path A2/A3/A4/A7: layout, touched cache, float32, chunked RHS."""

from __future__ import annotations

import os

import pytest

import numpy as np

from aether import Regridder, grids
from aether import build as abuild
from aether.vectorized import (
    apply_field_chunk,
    apply_weights_vectorized,
    reshape_apply_out,
)

pytestmark = pytest.mark.h0


def test_reshape_apply_out_matches_c_contiguous():
    src = grids.global_latlon(dlon=2.0, dlat=2.0)
    dst = grids.global_latlon(dlon=4.0, dlat=4.0)
    w = Regridder(src, dst, method="bilinear", extrap="undef").weights
    rng = np.random.default_rng(1)
    field = rng.standard_normal((8, src.ny, src.nx))
    flat = field.reshape(8, -1)

    out = apply_weights_vectorized(
        flat,
        w.row,
        w.col,
        w.weight,
        w.n_dst,
        np.nan,
        csr=w.csr(),
        touched=w.touched(),
    )
    shaped = reshape_apply_out(out, (8,), dst.shape)
    forced = np.ascontiguousarray(out).reshape(8, dst.ny, dst.nx)
    assert shaped.shape == (8, dst.ny, dst.nx)
    np.testing.assert_allclose(shaped, forced, equal_nan=True)


def test_apply_weights_multi_field_matches_serial_fields():
    src = grids.global_latlon(dlon=2.0, dlat=2.0)
    dst = grids.global_latlon(dlon=4.0, dlat=4.0)
    w = Regridder(src, dst, method="bilinear", extrap="undef").weights
    rng = np.random.default_rng(2)
    cube = rng.standard_normal((5, src.ny, src.nx))
    got = abuild.apply_weights(cube, w, out_shape=dst.shape)
    for i in range(5):
        one = abuild.apply_weights(cube[i], w, out_shape=dst.shape)
        np.testing.assert_allclose(got[i], one, equal_nan=True)


def test_touched_mask_cached():
    src = grids.global_latlon(dlon=5.0, dlat=5.0)
    dst = grids.global_latlon(dlon=10.0, dlat=10.0)
    w = Regridder(src, dst, method="bilinear", extrap="undef").weights
    a = w.touched()
    b = w.touched()
    assert a is b
    assert a.dtype == np.bool_
    assert a.shape == (w.n_dst,)
    assert a[w.row].all()


def test_chunked_rhs_matches_single_shot():
    src = grids.global_latlon(dlon=2.0, dlat=2.0)
    dst = grids.global_latlon(dlon=4.0, dlat=4.0)
    w = Regridder(src, dst, method="bilinear", extrap="undef").weights
    rng = np.random.default_rng(3)
    flat = rng.standard_normal((40, w.n_src))
    full = apply_weights_vectorized(
        flat,
        w.row,
        w.col,
        w.weight,
        w.n_dst,
        np.nan,
        csr=w.csr(),
        touched=w.touched(),
        field_chunk=40,
    )
    chunked = apply_weights_vectorized(
        flat,
        w.row,
        w.col,
        w.weight,
        w.n_dst,
        np.nan,
        csr=w.csr(),
        touched=w.touched(),
        field_chunk=7,
    )
    np.testing.assert_allclose(full, chunked, equal_nan=True)


def test_float32_apply_close_to_float64():
    src = grids.global_latlon(dlon=2.0, dlat=2.0)
    dst = grids.global_latlon(dlon=4.0, dlat=4.0)
    w = Regridder(src, dst, method="bilinear", extrap="undef").weights
    rng = np.random.default_rng(4)
    cube = rng.standard_normal((8, src.ny, src.nx)).astype(np.float32)
    out64 = abuild.apply_weights(cube, w, out_shape=dst.shape, dtype=np.float64)
    out32 = abuild.apply_weights(cube, w, out_shape=dst.shape, dtype=np.float32)
    assert out32.dtype == np.float32
    # SpMV is float64; float32 out is a round-trip of that result (#44).
    np.testing.assert_array_equal(out32, np.asarray(out64, dtype=np.float32))


def test_auto_dtype_follows_float32_input():
    src = grids.global_latlon(dlon=5.0, dlat=5.0)
    dst = grids.global_latlon(dlon=10.0, dlat=10.0)
    rg = Regridder(src, dst, method="bilinear", extrap="undef")
    field = np.ones((src.ny, src.nx), dtype=np.float32)
    out = rg(field)
    assert out.dtype == np.float32


@pytest.mark.parametrize("backend", ["scipy", "mojo"])
@pytest.mark.parametrize("method", ["bilinear", "cubic"])
def test_constant_float32_field_preserved_exactly(backend, method):
    """Issue #44: constant float32 fields must survive multi-nnz apply exactly."""
    prev = os.environ.get("AETHER_APPLY_BACKEND")
    os.environ["AETHER_APPLY_BACKEND"] = backend
    try:
        if backend == "mojo":
            from aether import _mojo

            if not _mojo.available():
                pytest.skip("Mojo kernels unavailable")
        src = grids.global_latlon(dlon=2.0, dlat=2.0)
        dst = grids.global_latlon(dlon=4.0, dlat=4.0)
        rg = Regridder(src, dst, method=method, extrap="undef", apply_dtype=np.float32)
        field = np.full((src.ny, src.nx), 2.0, dtype=np.float32)
        out = rg(field)
        assert out.dtype == np.float32
        finite = out[np.isfinite(out)]
        assert finite.size > 0
        np.testing.assert_array_equal(finite, np.float32(2.0))
    finally:
        if prev is None:
            os.environ.pop("AETHER_APPLY_BACKEND", None)
        else:
            os.environ["AETHER_APPLY_BACKEND"] = prev


def test_apply_field_chunk_bounds_temp():
    # Full 11.2k-field cube on 1M dest does not fit 512MiB → must chunk.
    c = apply_field_chunk(1_000_000, 11_200, 8)
    assert 32 <= c <= 512
    assert c < 11_200
    # Small problem fits → single-shot.
    assert apply_field_chunk(65_000, 80, 8) == 80
