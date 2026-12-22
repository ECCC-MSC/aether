"""Ocean depth remap (cstvintrp-style) synthetic tests."""

from __future__ import annotations

import numpy as np
import pytest

from aether.ocean_vinterp import (
    apply_ocean_vinterp,
    cell_edges_from_centers,
    depth_overlap_weights,
    spread_vertical,
)

pytestmark = pytest.mark.h0


def test_cell_edges_surface_zero():
    z = np.array([0.5, 1.5, 3.5])
    e = cell_edges_from_centers(z, upper_bound_0=True)
    assert e[0] == 0.0
    np.testing.assert_allclose(0.5 * (e[:-1] + e[1:]), z)


def test_identity_overlap_same_edges():
    z = np.array([0.5, 1.5, 4.0])
    e = cell_edges_from_centers(z)
    w = depth_overlap_weights(e, e)
    np.testing.assert_allclose(np.diag(w), 1.0, atol=1e-12)
    assert np.allclose(w.sum(axis=0), 1.0, atol=1e-12)


def test_apply_identity_column():
    ny, nx, nz = 3, 4, 5
    z = np.linspace(0.5, 9.5, nz)
    field = np.broadcast_to(
        z[:, None, None], (nz, ny, nx)
    ).copy()
    out, wet = apply_ocean_vinterp(field, z, z)
    np.testing.assert_allclose(out, field)
    assert wet.all()


def test_spread_vertical_fills_gap():
    field = np.zeros((3, 2, 2))
    wet = np.zeros((3, 2, 2), dtype=bool)
    field[0] = 2.0
    field[2] = 4.0
    wet[0] = True
    wet[2] = True
    f2, w2 = spread_vertical(field, wet, 1)
    assert w2[1].all()
    np.testing.assert_allclose(f2[1], 3.0)


def test_nsprdh_then_column_remap():
    z = np.array([1.0, 3.0])
    field = np.ones((2, 3, 3))
    wet = np.ones((2, 3, 3), dtype=bool)
    wet[:, 1, 1] = False
    field[:, 1, 1] = np.nan
    out, ow = apply_ocean_vinterp(
        field, z, z, src_wet=wet, nsprdh=1
    )
    assert ow[0, 1, 1]
    np.testing.assert_allclose(out[0, 1, 1], 1.0)


def test_horiz_then_vert_compose():
    """Scalar O nearest + depth remap compose (w_temp/salinity chain shape)."""
    from aether.grid import Grid
    from aether.regridder import Regridder

    lon = np.linspace(0.0, 2.0, 3)
    lat = np.linspace(0.0, 2.0, 3)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    g = Grid(lon2d, lat2d, grtyp="O")
    zsrc = np.array([0.5, 1.5])
    zdst = np.array([0.5, 1.5])
    cube = np.stack(
        [np.full(g.shape, 2.0), np.full(g.shape, 4.0)],
        axis=0,
    )
    rg = Regridder(g, g, method="nearest", extrap="undef")
    horiz = np.stack([np.asarray(rg(cube[k])) for k in range(cube.shape[0])])
    out, wet = apply_ocean_vinterp(horiz, zsrc, zdst)
    np.testing.assert_allclose(out, cube)
    assert wet.all()
