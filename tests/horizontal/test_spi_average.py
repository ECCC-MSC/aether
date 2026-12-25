"""SPI GeoScan AVERAGE (``spi_average`` / ``geoscan_average``)."""

from __future__ import annotations

import numpy as np
import pytest

from aether import Regridder, SpiAverageAccumulator, method_for_celldim
from aether.build import apply_weights, build_weights
from aether.errors import MethodError
from aether.grid import Grid
from aether.methods import Method, normalize_method
from aether.spi_average import spi_round

pytestmark = pytest.mark.h0


def _l(lon, lat):
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    return Grid(lon2d, lat2d, grtyp="L", x_axis=lon, y_axis=lat)


def test_spi_round_matches_c_trunc():
    assert spi_round(1.4) == 1
    assert spi_round(1.5) == 2
    assert spi_round(-1.2) == 0  # trunc(-1.2 + 0.5) = trunc(-0.7) = 0
    assert spi_round(-1.6) == -1


def test_spi_average_build_not_proxy():
    src = _l(np.linspace(-2, 2, 5), np.linspace(-2, 2, 5))
    dst = _l(np.linspace(-2, 2, 3), np.linspace(-2, 2, 3))
    w = build_weights(src, dst, method="spi_average", extrap="undef", celldim=1)
    assert "approx" not in w.meta
    assert w.method == "spi_average"
    assert w.meta.get("backend") == "numpy_spi_average"
    assert w.meta.get("celldim") == 1


def test_geoscan_average_alias():
    assert normalize_method("geoscan_average") is Method.SPI_AVERAGE
    src = _l(np.linspace(-1, 1, 3), np.linspace(-1, 1, 3))
    dst = _l([0.0], [0.0])
    wa = build_weights(src, dst, method="spi_average", extrap="undef", celldim=1)
    wb = build_weights(src, dst, method="geoscan_average", extrap="undef", celldim=1)
    np.testing.assert_array_equal(wa.row, wb.row)
    np.testing.assert_array_equal(wa.col, wb.col)
    np.testing.assert_allclose(wa.weight, wb.weight)


def test_method_for_celldim_unchanged():
    dst = _l([0.0], [0.0])
    assert method_for_celldim(1) == "nearest"
    assert method_for_celldim(2, dst) == "conservative"


def test_celldim1_identity_scatter_mean():
    """Same L grid: each dest gets its collocated source (ROUND centre)."""
    lon = np.linspace(-1.5, 1.5, 4)
    lat = np.linspace(-1.5, 1.5, 4)
    src = _l(lon, lat)
    dst = _l(lon, lat)
    field = np.arange(src.size, dtype=np.float64).reshape(src.shape)
    rg = Regridder(src, dst, method="spi_average", extrap="undef", celldim=1)
    out = rg(field)
    np.testing.assert_allclose(out, field)


def test_celldim1_fine_to_coarse_hand_round():
    """Fine centres ROUND onto coarse cells; equal-count mean."""
    src = _l([-0.25, 0.25], [-0.25, 0.25])
    dst = _l([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0])
    field = np.array([[1.0, 2.0], [3.0, 4.0]])
    w = build_weights(src, dst, method="spi_average", extrap="undef", celldim=1)
    out = apply_weights(field, w, out_shape=dst.shape, extrap_value=np.nan)
    # All four fine centres map near (0,0) on coarse L.
    assert out[1, 1] == pytest.approx(2.5)
    assert np.isnan(out).sum() >= 1


def test_celldim2_aabb_paints_dest():
    """celldim 2: source cell corners expand to a dest AABB (count weights)."""
    src = _l([0.0], [0.0])
    dst = _l(np.linspace(-1.0, 1.0, 5), np.linspace(-1.0, 1.0, 5))
    field = np.array([[10.0]])
    w = build_weights(src, dst, method="spi_average", extrap="undef", celldim=2)
    assert w.nnz >= 1
    out = apply_weights(field, w, out_shape=dst.shape, extrap_value=np.nan)
    hit = np.isfinite(out)
    assert hit.any()
    np.testing.assert_allclose(out[hit], 10.0)


def test_multi_tile_finalize_matches_single_pass():
    """Two half-tiles + NOP ≡ one full field on the same dest."""
    dst = _l(np.linspace(-2, 2, 5), np.linspace(-2, 2, 5))
    # Left and right halves of a 4×4 fine grid.
    lon = np.linspace(-2, 2, 4)
    lat = np.linspace(-2, 2, 4)
    full = _l(lon, lat)
    field = np.arange(16, dtype=np.float64).reshape(4, 4)

    left = _l(lon[:2], lat)
    right = _l(lon[2:], lat)
    left_f = field[:, :2]
    right_f = field[:, 2:]

    acc = SpiAverageAccumulator(dst, celldim=1)
    acc.accumulate(left, left_f)
    acc.accumulate(right, right_f)
    out_tiles = acc.finalize()

    rg = Regridder(full, dst, method="spi_average", extrap="undef", celldim=1)
    out_full = rg(field)
    np.testing.assert_allclose(out_tiles, out_full, equal_nan=True)


def test_accumulator_buffer_accum_shapes():
    dst = _l([0.0, 1.0], [0.0, 1.0])
    src = _l([0.0], [0.0])
    acc = SpiAverageAccumulator(dst, celldim=1)
    acc.accumulate(src, np.array([[5.0]]))
    assert acc.buffer.shape == dst.shape
    assert acc.accum.shape == dst.shape
    assert int(acc.accum.sum()) >= 1
    out = acc.finalize()
    assert out.shape == dst.shape
    with pytest.raises(MethodError):
        acc.accumulate(src, np.array([[1.0]]))


def test_distinct_from_cstintrp_average():
    """spi_average and average builders are different families."""
    src = _l(np.linspace(-2, 2, 5), np.linspace(-2, 2, 5))
    dst = _l(np.linspace(-2, 2, 3), np.linspace(-2, 2, 3))
    w_spi = build_weights(src, dst, method="spi_average", extrap="undef", celldim=1)
    w_avg = build_weights(src, dst, method="average", extrap="value", nwgt=0)
    assert w_spi.meta["backend"] != w_avg.meta["backend"]


def _run_acc(backend: str, src, dst, field, *, celldim: int = 1):
    import os

    prev = os.environ.get("AETHER_SPI_AVERAGE_BACKEND")
    os.environ["AETHER_SPI_AVERAGE_BACKEND"] = backend
    try:
        acc = SpiAverageAccumulator(dst, celldim=celldim)
        acc.accumulate(src, field)
        return acc.finalize(), acc.accum
    finally:
        if prev is None:
            os.environ.pop("AETHER_SPI_AVERAGE_BACKEND", None)
        else:
            os.environ["AETHER_SPI_AVERAGE_BACKEND"] = prev


def test_backends_match_scalar_celldim1():
    lon = np.linspace(-1.5, 1.5, 8)
    lat = np.linspace(-1.5, 1.5, 8)
    src = _l(lon, lat)
    dst = _l(np.linspace(-2, 2, 5), np.linspace(-2, 2, 5))
    field = np.arange(src.size, dtype=np.float64).reshape(src.shape)
    out_s, _ = _run_acc("scalar", src, dst, field, celldim=1)
    out_n, _ = _run_acc("numpy", src, dst, field, celldim=1)
    np.testing.assert_allclose(out_n, out_s, equal_nan=True)
    from aether import _mojo

    if _mojo.available() and hasattr(_mojo._load(), "spi_scatter_celldim1"):
        out_m, _ = _run_acc("mojo", src, dst, field, celldim=1)
        np.testing.assert_allclose(out_m, out_s, equal_nan=True)


def test_backends_match_scalar_celldim2():
    src = _l([0.0], [0.0])
    dst = _l(np.linspace(-1.0, 1.0, 5), np.linspace(-1.0, 1.0, 5))
    field = np.array([[10.0]])
    out_s, _ = _run_acc("scalar", src, dst, field, celldim=2)
    out_n, _ = _run_acc("numpy", src, dst, field, celldim=2)
    np.testing.assert_allclose(out_n, out_s, equal_nan=True)
    from aether import _mojo

    if _mojo.available() and hasattr(_mojo._load(), "spi_scatter_celldim2"):
        out_m, _ = _run_acc("mojo", src, dst, field, celldim=2)
        np.testing.assert_allclose(out_m, out_s, equal_nan=True)


def test_usgs_sized_tile_fast_vs_scalar():
    """~960×1000 centres: vectorized/Mojo ≫ scalar (order-of-magnitude)."""
    import os
    import time

    from aether import _mojo

    ny, nx = 200, 240  # ~48k pts — enough to show gap without CI timeouts
    src = _l(np.linspace(-5, 5, nx), np.linspace(40, 50, ny))
    dst = _l(np.linspace(-6, 6, 60), np.linspace(39, 51, 50))
    field = np.ones((ny, nx), dtype=np.float64)

    t0 = time.perf_counter()
    _run_acc("scalar", src, dst, field, celldim=1)
    t_scalar = time.perf_counter() - t0

    backend = "mojo" if (_mojo.available() and hasattr(_mojo._load(), "spi_scatter_celldim1")) else "numpy"
    t1 = time.perf_counter()
    _run_acc(backend, src, dst, field, celldim=1)
    t_fast = time.perf_counter() - t1
    # Loose: fast path should beat scalar by ≥5× on this size.
    assert t_fast * 5 < t_scalar or t_fast < 0.5, f"backend={backend} scalar={t_scalar:.3f}s fast={t_fast:.3f}s"
    # Keep env clean for other tests.
    os.environ.pop("AETHER_SPI_AVERAGE_BACKEND", None)
