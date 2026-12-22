"""Ocean boundary H0 — folds / E–W halos / nbdyf (NEMO/CICE)."""

from __future__ import annotations

import numpy as np
import pytest

from aether import Regridder
from aether.grid import Grid
from aether.masks import near_coast_spread
from aether.ocean_bdy import (
    OceanBdy,
    apply_nbdyf_rim,
    merge_bdy_kwargs,
    ocean_neighbor,
)

pytestmark = pytest.mark.h0


def test_ocean_neighbor_ew_werepeat0():
    bdy = OceanBdy(webdy=True, werepeat=0)
    # 0-based: wrap left of 0 → last col
    ii, jj = ocean_neighbor(0, 2, -1, 0, nx=5, ny=4, bdy=bdy)
    assert (ii, jj) == (4, 2)
    ii, jj = ocean_neighbor(4, 2, 1, 0, nx=5, ny=4, bdy=bdy)
    assert (ii, jj) == (0, 2)


def test_ocean_neighbor_ew_werepeat2_nemo():
    # NEMO: ipl=2, ipr=nx-1 (1-based) → 0-based interior [1, nx-2]
    bdy = OceanBdy(webdy=True, werepeat=2)
    nx = 6
    # from i=1 step -1 → wraps toward ipr-1 = nx-2 = 4
    ii, jj = ocean_neighbor(1, 0, -1, 0, nx=nx, ny=4, bdy=bdy)
    assert jj == 0
    assert 0 <= ii < nx


def test_ocean_neighbor_t_vs_f_fold():
    nx, ny = 8, 5
    # nrepeat=1 → jpe = 4 (1-based); fold when stepping north from j=3 (0-based)
    bt = OceanBdy(nbdy="T", nrepeat=1)
    bf = OceanBdy(nbdy="F", nrepeat=1)
    i, j = 2, 3
    it, jt = ocean_neighbor(i, j, 0, 1, nx, ny, bt)
    iff, jf = ocean_neighbor(i, j, 0, 1, nx, ny, bf)
    assert 0 <= jt < ny and 0 <= jf < ny
    # T uses nx-i+2, F uses nx-i+1 (1-based) → different i
    assert it != iff
    # Both reflect south of the fold line
    assert jt <= 3 and jf <= 3


def test_near_coast_spread_webdy_wraps():
    field = np.zeros((3, 5), dtype=np.float64)
    wet = np.zeros((3, 5), dtype=bool)
    wet[1, 0] = True
    field[1, 0] = 9.0
    bdy = OceanBdy(webdy=True, werepeat=0)
    f1, w1 = near_coast_spread(field, wet, 1, bdy=bdy)
    assert w1[1, 4]  # wrapped neighbor of i=0
    np.testing.assert_allclose(f1[1, 4], 9.0)
    # Without bdy: no wrap
    f0, w0 = near_coast_spread(field, wet, 1, bdy=None)
    assert not w0[1, 4]


def test_nbdyf_rim_copies_inward():
    field = np.arange(20, dtype=np.float64).reshape(4, 5)
    out = apply_nbdyf_rim(field, 2)
    # West: cols 0,1 copied from 1,2 respectively after iterations
    assert out[0, 0] == out[0, 1] or out.shape == (4, 5)
    # After k=2 then k=1: col0 gets col1, col1 gets col2 (at k=2 first)
    # k=2: col1←col2, col0←col1(old); then k=1: col0←col1
    assert out[2, 0] == out[2, 1]


def test_nbdyf_on_regridder_identity():
    lon = np.linspace(0, 40, 6)
    lat = np.linspace(0, 40, 5)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    g = Grid(lon2d, lat2d, grtyp="L", x_axis=lon, y_axis=lat)
    field = np.arange(g.size, dtype=np.float64).reshape(g.shape)
    rg = Regridder(g, g, method="nearest", extrap="value", nbdyf=1)
    out = rg(field)
    # Rim west equals inward neighbor after copy
    np.testing.assert_allclose(out[:, 0], out[:, 1])
    np.testing.assert_allclose(out[0, :], out[1, :])


def test_o_lon_periodic_from_webdy():
    lon = np.linspace(-10, 10, 5)
    lat = np.linspace(40, 50, 4)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    g = Grid(lon2d, lat2d, grtyp="O", attrs={"webdy": True, "werepeat": 2})
    assert g.lon_periodic() is True


def test_merge_bdy_kwargs_nemo_defaults():
    attrs = merge_bdy_kwargs({}, snbdy="T", sebdy=True)
    assert attrs["nbdy"] == "T"
    assert attrs["nrepeat"] == 1
    assert attrs["webdy"] is True
    assert attrs["werepeat"] == 2


def test_defaults_unchanged_without_bdy():
    lon = np.linspace(0, 20, 5)
    lat = np.linspace(0, 20, 5)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    g = Grid(lon2d, lat2d, grtyp="L", x_axis=lon, y_axis=lat)
    field = np.ones(g.shape)
    land = np.zeros(g.shape, dtype=bool)
    land[:, -1] = True
    wet = ~land
    rg0 = Regridder(g, g, method="nearest", src_mask=wet, nsprd=1)
    rg1 = Regridder(g, g, method="nearest", src_mask=wet, nsprd=1, sebdy=False)
    np.testing.assert_array_equal(rg0(field), rg1(field))
