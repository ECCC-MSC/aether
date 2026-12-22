"""H0: Mojo ↔ NumPy O-grid (ORCA) ll_to_xy / xy_to_ll parity."""

from __future__ import annotations

import numpy as np
import pytest

from aether import _mojo
from aether.grids._o_math import nearest_seeds, o_ll_to_xy_from_seeds, o_xy_to_ll
from aether.ocean_bdy import OceanBdy
from aether.rpn_grids import wrap_longitude

pytestmark = [
    pytest.mark.h0,
    pytest.mark.skipif(not _mojo.available(), reason="Mojo kernels unavailable"),
]


def _mesh(ni: int = 20, nj: int = 14):
    lon1d = np.linspace(-40.0, 10.0, ni)
    lat1d = np.linspace(35.0, 65.0, nj)
    lon, lat = np.meshgrid(lon1d, lat1d, indexing="xy")
    lon = lon + 0.2 * np.sin(np.deg2rad(lat))
    lat = lat + 0.12 * np.cos(np.deg2rad(lon))
    return wrap_longitude(lon), lat


def test_o_ll_to_xy_mojo_numpy_parity():
    _mojo._reload()
    assert hasattr(_mojo._load(), "o_ll_to_xy")
    lon_g, lat_g = _mesh()
    # Interior queries + a few random interior lon/lats.
    rng = np.random.default_rng(0)
    lon_q = rng.uniform(-35.0, 5.0, size=80)
    lat_q = rng.uniform(38.0, 62.0, size=80)
    seeds = nearest_seeds(lon_g, lat_g, lon_q, lat_q)
    fx_np, fy_np = o_ll_to_xy_from_seeds(lon_g, lat_g, lon_q, lat_q, seeds)
    fx_mj, fy_mj = _mojo.o_ll_to_xy(lon_g, lat_g, lon_q, lat_q, seeds)
    both = np.isfinite(fx_np) & np.isfinite(fx_mj)
    assert both.mean() > 0.7
    np.testing.assert_allclose(fx_mj[both], fx_np[both], atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(fy_mj[both], fy_np[both], atol=1e-12, rtol=0.0)
    # Where NumPy found a cell, Mojo should too (same seeds).
    assert np.array_equal(np.isfinite(fx_np), np.isfinite(fx_mj))


def test_o_ll_to_xy_mojo_numpy_parity_ocean_bdy():
    """GESPS-like folds: Mojo must match NumPy corner walks."""
    _mojo._reload()
    lon_g, lat_g = _mesh(ni=24, nj=18)
    bdy = OceanBdy(nbdy="T", webdy=True, nrepeat=1, werepeat=2)
    rng = np.random.default_rng(1)
    lon_q = rng.uniform(-38.0, 8.0, size=120)
    lat_q = rng.uniform(36.0, 64.0, size=120)
    seeds = nearest_seeds(lon_g, lat_g, lon_q, lat_q)
    fx_np, fy_np = o_ll_to_xy_from_seeds(
        lon_g, lat_g, lon_q, lat_q, seeds, bdy=bdy
    )
    fx_mj, fy_mj = _mojo.o_ll_to_xy(
        lon_g, lat_g, lon_q, lat_q, seeds, bdy=bdy
    )
    both = np.isfinite(fx_np) & np.isfinite(fx_mj)
    assert both.mean() > 0.5
    np.testing.assert_allclose(fx_mj[both], fx_np[both], atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(fy_mj[both], fy_np[both], atol=1e-12, rtol=0.0)
    assert np.array_equal(np.isfinite(fx_np), np.isfinite(fx_mj))


def test_o_xy_to_ll_mojo_numpy_parity():
    _mojo._reload()
    assert hasattr(_mojo._load(), "o_xy_to_ll")
    lon_g, lat_g = _mesh()
    x = np.linspace(1.0, 18.0, 40)
    y = np.linspace(1.0, 12.0, 40)
    lo_np, la_np = o_xy_to_ll(lon_g, lat_g, x, y)
    lo_mj, la_mj = _mojo.o_xy_to_ll(lon_g, lat_g, x, y)
    np.testing.assert_allclose(lo_mj, lo_np, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(la_mj, la_np, atol=1e-12, rtol=0.0)
