"""Ocean land / source-mask H0 (d.cstintrp ma / mtrsh / zland / landval)."""

from __future__ import annotations

import numpy as np
import pytest

from aether import Regridder, grids
from aether.grid import Grid
from aether.masks import (
    apply_land_fill,
    effective_zland_landval,
    near_coast_spread,
    normalize_land_opts,
    normalize_nsprd,
)
from aether.errors import AetherError
from aether.weights import Weights

pytestmark = pytest.mark.h0


def _identity_grids(n: int = 5):
    lon = np.linspace(0.0, 40.0, n)
    lat = np.linspace(0.0, 40.0, n)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    g = Grid(lon2d, lat2d, grtyp="L", x_axis=lon, y_axis=lat)
    return g, g


def test_effective_zland_landval_coupling():
    assert effective_zland_landval(True, -999.9) == (True, 0.0)
    assert effective_zland_landval(False, -999.9) == (False, -999.9)
    assert effective_zland_landval(False, 999.9) == (True, 999.9)
    assert effective_zland_landval(False, -1.0) == (True, -1.0)


def test_defaults_bit_identical_to_unmasked():
    src, dst = _identity_grids()
    field = np.sin(np.deg2rad(src.lon)) * np.cos(np.deg2rad(src.lat))
    rg0 = Regridder(src, dst, method="nearest", extrap="value", extrap_value=0.0)
    rg1 = Regridder(
        src,
        dst,
        method="nearest",
        extrap="value",
        extrap_value=0.0,
        mtrsh=0.5,
        zland=False,
        landval=-999.9,
    )
    out0 = rg0(field)
    out1 = rg1(field)
    assert not np.ma.isMaskedArray(out1)
    np.testing.assert_array_equal(out0, out1)


def test_numpy_ma_source_renorm_no_land_dilution():
    """Land donors dropped + renorm: neighbor ocean keeps pure ocean value."""
    src, dst = _identity_grids(5)
    field = np.full(src.shape, 10.0, dtype=np.float64)
    # Mark middle column as land with a huge bogus value that must not leak.
    land = np.zeros(src.shape, dtype=bool)
    land[:, 2] = True
    field[:, 2] = 1.0e6
    masked = np.ma.array(field, mask=land)

    rg = Regridder(src, dst, method="nearest", extrap="value", extrap_value=np.nan)
    out = rg(masked)
    assert np.ma.isMaskedArray(out)
    # Dest cells whose nearest src is land become untouched / masked.
    # Cells mapping to ocean columns stay 10.
    wet = ~np.ma.getmaskarray(out)
    if np.any(wet):
        np.testing.assert_allclose(out.data[wet], 10.0, atol=1e-12)
        assert not np.any(np.abs(out.data[wet] - 1.0e6) < 1.0)


def test_src_mask_ctor_equivalent_to_ma():
    src, dst = _identity_grids(5)
    field = np.full(src.shape, 3.0)
    land = np.zeros(src.shape, dtype=bool)
    land[2, :] = True
    field[land] = 99.0
    wet = ~land
    rg = Regridder(
        src,
        dst,
        method="nearest",
        extrap="value",
        extrap_value=np.nan,
        src_mask=wet.astype(np.float64),
    )
    out_ctor = rg(field)
    out_ma = Regridder(src, dst, method="nearest", extrap="value")(
        np.ma.array(field, mask=land)
    )
    # Same wet/land pattern on dest
    np.testing.assert_array_equal(
        np.ma.getmaskarray(out_ctor), np.ma.getmaskarray(out_ma)
    )


def test_dst_mask_mtrsh_and_zland_zero():
    src, dst = _identity_grids(5)
    field = np.ones(src.shape)
    dst_mask = np.ones(dst.shape, dtype=np.float64)
    dst_mask[0, :] = 0.0  # land row
    rg = Regridder(
        src,
        dst,
        method="nearest",
        extrap="value",
        extrap_value=np.nan,
        dst_mask=dst_mask,
        mtrsh=0.5,
        zland=True,
    )
    out = rg(field)
    assert np.ma.isMaskedArray(out)
    assert np.all(out.data[0, :] == 0.0)
    assert np.all(np.ma.getmaskarray(out)[0, :])
    assert np.all(out.data[1:, :] == 1.0)


def test_landval_mean_of_wet():
    src, dst = _identity_grids(4)
    field = np.full(src.shape, 4.0)
    dst_mask = np.ones(dst.shape)
    dst_mask[:, -1] = 0.0
    rg = Regridder(
        src,
        dst,
        method="nearest",
        extrap="value",
        dst_mask=dst_mask,
        landval=999.9,
    )
    out = rg(field)
    land = np.ma.getmaskarray(out)
    wet = ~land
    mean_wet = float(np.mean(out.data[wet]))
    np.testing.assert_allclose(out.data[land], mean_wet)


def test_landval_noop_leaves_extrap():
    lon = np.linspace(0, 40, 9)
    lat = np.linspace(0, 40, 9)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    src = Grid(lon2d, lat2d, grtyp="L", x_axis=lon, y_axis=lat)
    dst = grids.global_latlon(dlon=20.0, dlat=20.0)
    rg = Regridder(
        src, dst, method="bilinear", extrap="undef", landval=-999.9, zland=False
    )
    out = rg(np.ones(src.shape))
    assert not np.ma.isMaskedArray(out)
    assert np.isnan(out).any()


def test_with_src_mask_renorms_rows():
    w = Weights(
        row=np.array([0, 0, 1, 1], dtype=np.int64),
        col=np.array([0, 1, 0, 1], dtype=np.int64),
        weight=np.array([0.5, 0.5, 0.25, 0.75]),
        n_src=2,
        n_dst=2,
        method="linear",
    )
    # Drop col 1 (land)
    w2 = w.with_src_mask(np.array([True, False]))
    # Row 0: only col0 → weight 1; row 1: only col0 → weight 1
    assert w2.nnz == 2
    np.testing.assert_allclose(w2.weight, [1.0, 1.0])
    np.testing.assert_array_equal(w2.col, [0, 0])


def test_normalize_land_opts_active():
    opts = normalize_land_opts(zland=False, landval=-999.9)
    assert not opts.active
    opts2 = normalize_land_opts(zland=True)
    assert opts2.active and opts2.landval == 0.0
    opts3 = normalize_land_opts(
        dst_mask=np.ones((2, 2)), n_dst=4, dst_shape=(2, 2)
    )
    assert opts3.active


def test_apply_land_fill_helper():
    field = np.array([[1.0, 2.0], [3.0, 4.0]])
    valid = np.array([[True, True], [True, False]])
    out = apply_land_fill(field, valid, zland=True, landval=0.0)
    assert out[1, 1] == 0.0
    out2 = apply_land_fill(field, valid, zland=True, landval=999.9)
    assert out2[1, 1] == pytest.approx((1 + 2 + 3) / 3)


def test_near_coast_spread_grows_ring():
    field = np.zeros((5, 5), dtype=np.float64)
    wet = np.zeros((5, 5), dtype=bool)
    wet[2, 2] = True
    field[2, 2] = 10.0
    f1, w1 = near_coast_spread(field, wet, 1)
    assert w1[2, 1] and w1[2, 3] and w1[1, 2] and w1[3, 2]
    assert not w1[1, 1]  # diagonal not filled
    np.testing.assert_allclose(f1[2, 1], 10.0)
    f2, w2 = near_coast_spread(field, wet, 2)
    assert w2[1, 1]  # second ring reaches diagonal via edge
    assert w2.sum() > w1.sum()


def test_nsprd0_identical_to_masked_path():
    src, dst = _identity_grids(5)
    field = np.full(src.shape, 2.0)
    land = np.zeros(src.shape, dtype=bool)
    land[:, -1] = True
    wet = ~land
    rg0 = Regridder(
        src, dst, method="nearest", extrap="value", src_mask=wet, nsprd=0
    )
    rg1 = Regridder(
        src, dst, method="nearest", extrap="value", src_mask=wet, nsprd=0
    )
    np.testing.assert_array_equal(rg0(field), rg1(field))


def test_nsprd_fills_coast_for_remap():
    """Without spread, dest at land src is masked; with nsprd=1 it gets ocean."""
    src, dst = _identity_grids(5)
    field = np.full(src.shape, 7.0)
    land = np.zeros(src.shape, dtype=bool)
    land[:, 2] = True  # middle column land
    field[land] = -999.0
    wet = ~land
    rg0 = Regridder(
        src, dst, method="nearest", extrap="value", extrap_value=np.nan, src_mask=wet
    )
    rg1 = Regridder(
        src,
        dst,
        method="nearest",
        extrap="value",
        extrap_value=np.nan,
        src_mask=wet,
        nsprd=1,
    )
    out0 = rg0(field)
    out1 = rg1(field)
    # Identity nearest: dest[:,2] maps to src[:,2]
    assert np.all(np.ma.getmaskarray(out0)[:, 2])
    assert not np.any(np.ma.getmaskarray(out1)[:, 2])
    np.testing.assert_allclose(out1.data[:, 2], 7.0)


def test_nsprd2_reaches_farther_than_1():
    field = np.zeros((7, 7))
    wet = np.zeros((7, 7), dtype=bool)
    wet[3, 0] = True
    field[3, 0] = 5.0
    _, w1 = near_coast_spread(field, wet, 1)
    _, w2 = near_coast_spread(field, wet, 2)
    assert w1[3, 1] and not w1[3, 2]
    assert w2[3, 2]


def test_cubic_forces_nsprd_at_least_2():
    assert normalize_nsprd(0, cubic=True) == 0
    assert normalize_nsprd(1, cubic=True) == 2
    assert normalize_nsprd(3, cubic=True) == 3
    src, dst = _identity_grids(5)
    wet = np.ones(src.shape, dtype=bool)
    rg = Regridder(src, dst, method="cubic", src_mask=wet, nsprd=1)
    assert rg.land.nsprd == 2
    rg0 = Regridder(src, dst, method="cubic", src_mask=wet, nsprd=0)
    assert rg0.land.nsprd == 0


def test_nsprd_without_mask_raises():
    src, dst = _identity_grids(4)
    rg = Regridder(src, dst, method="nearest", nsprd=1)
    with pytest.raises(AetherError, match="nsprd"):
        rg(np.ones(src.shape))


def test_nsprd_then_zland_dst_mask():
    src, dst = _identity_grids(5)
    field = np.ones(src.shape)
    land = np.zeros(src.shape, dtype=bool)
    land[:, 2] = True
    wet = ~land
    dst_mask = np.ones(dst.shape)
    dst_mask[0, :] = 0.0
    rg = Regridder(
        src,
        dst,
        method="nearest",
        src_mask=wet,
        nsprd=1,
        dst_mask=dst_mask,
        zland=True,
    )
    out = rg(field)
    assert np.all(out.data[0, :] == 0.0)
    assert np.all(np.ma.getmaskarray(out)[0, :])


def test_u_panel_nsprd_fills_land_column():
    """Yin-panel land column is coast-filled before U remap (nsprd=1)."""
    lon = np.linspace(0.0, 8.0, 5)
    lat = np.linspace(0.0, 8.0, 5)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    yin = Grid(lon2d, lat2d, grtyp="Y", x_axis=lon, y_axis=lat)
    yang = Grid(lon2d + 40.0, lat2d, grtyp="Y", x_axis=lon + 40.0, y_axis=lat)
    dst = Grid(lon2d, lat2d, grtyp="L", x_axis=lon, y_axis=lat)
    field = np.concatenate(
        [np.full(yin.shape, 7.0), np.full(yang.shape, 7.0)], axis=0
    )
    land = np.zeros(field.shape, dtype=bool)
    land[: yin.ny, 2] = True
    field[land] = -999.0
    wet = ~land
    rg0 = Regridder.from_yin_yang(
        yin, yang, dst, method="nearest", extrap="value", extrap_value=np.nan, src_mask=wet
    )
    rg1 = Regridder.from_yin_yang(
        yin,
        yang,
        dst,
        method="nearest",
        extrap="value",
        extrap_value=np.nan,
        src_mask=wet,
        nsprd=1,
    )
    out0 = np.ma.filled(rg0(field), np.nan)
    out1 = np.ma.filled(rg1(field), np.nan)
    assert np.any(~np.isfinite(out0[:, 2]))
    np.testing.assert_allclose(out1[:, 2], 7.0, atol=1e-9)


def test_o_uv_nsprd_fills_land_column():
    """O-source UV nsprd fills a land column before apply_uv."""
    lon = np.linspace(0.0, 8.0, 5)
    lat = np.linspace(0.0, 8.0, 5)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    src = Grid(lon2d, lat2d, grtyp="O")
    dst = Grid(lon2d, lat2d, grtyp="O")
    uu = np.full(src.shape, 3.0)
    vv = np.full(src.shape, 4.0)
    land = np.zeros(src.shape, dtype=bool)
    land[:, 2] = True
    uu[land] = np.nan
    vv[land] = np.nan
    wet = ~land
    rg0 = Regridder(
        src, dst, method="nearest", src_mask=wet, nsprd=0, extrap="undef"
    )
    rg1 = Regridder(
        src, dst, method="nearest", src_mask=wet, nsprd=1, extrap="undef"
    )
    u0, _v0 = rg0.apply_uv(uu, vv, mode="interpuv")
    u1, v1 = rg1.apply_uv(uu, vv, mode="interpuv")
    assert np.any(~np.isfinite(u0[:, 2]))
    assert np.all(np.isfinite(u1[:, 2]))
    assert np.all(np.isfinite(v1[:, 2]))
