"""Rectilinear conservative / normalized_conservative remapping."""

from __future__ import annotations

import numpy as np
import pytest

from aether import Regridder, grids
from aether.build import apply_weights, build_weights
from aether.conservative import cell_areas_from_edges, cell_edges_1d
from aether.errors import MethodError
from aether.grid import Grid

pytestmark = pytest.mark.h0

def _regional_l(nlon=21, nlat=11):
    lon = np.linspace(-40, 40, nlon)
    lat = np.linspace(-20, 20, nlat)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    return Grid(lon2d, lat2d, grtyp="L", x_axis=lon, y_axis=lat)


def test_cell_edges_midpoints():
    c = np.array([0.0, 10.0, 20.0])
    e = cell_edges_1d(c)
    np.testing.assert_allclose(e, [-5.0, 5.0, 15.0, 25.0])


def test_conservative_identity_normalized():
    """H0: L identity remap reproduces the field (float64)."""
    src = _regional_l()
    field = np.cos(np.deg2rad(src.lat)) * np.sin(np.deg2rad(src.lon))
    for method in ("conservative", "normalized_conservative"):
        w = build_weights(src, src, method=method, extrap="value")
        assert "approx" not in w.meta
        assert w.meta.get("backend") == "numpy_conservative"
        out = apply_weights(field, w, out_shape=src.shape, extrap_value=np.nan)
        np.testing.assert_allclose(out, field, atol=1e-9, err_msg=method)


@pytest.mark.parametrize("grtyp", ("A", "B"))
def test_conservative_identity_ab(grtyp):
    """H0: A/B global identity under conservative on the finite intersection.

    Periodic lon wrap can leave a dateline column NaN under ``extrap=value``;
    we require high finite coverage and tight agreement where both are finite.
    """
    src = Grid.from_rpn(grtyp, 36, 19)
    field = np.cos(np.deg2rad(src.lat)) * np.sin(np.deg2rad(src.lon))
    for method in ("conservative", "normalized_conservative"):
        w = build_weights(src, src, method=method, extrap="value")
        assert "approx" not in w.meta
        out = apply_weights(field, w, out_shape=src.shape, extrap_value=np.nan)
        both = np.isfinite(out) & np.isfinite(field)
        assert both.mean() >= 0.90, f"{grtyp}/{method} finite frac={both.mean():.3f}"
        np.testing.assert_allclose(
            out[both], field[both], atol=1e-8, err_msg=f"{grtyp}/{method}"
        )


def test_normalized_conservative_constant_field():
    src = _regional_l(nlon=36, nlat=19)
    dst = grids.global_latlon(dlon=20.0, dlat=20.0, lat_min=-20, lat_max=20, lon_min=-40, lon_max=40)
    # Regional dest covering src footprint
    lon = np.linspace(-40, 40, 9)
    lat = np.linspace(-20, 20, 5)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    dst = Grid(lon2d, lat2d, grtyp="L", x_axis=lon, y_axis=lat)
    field = np.full(src.shape, 7.0)
    out = Regridder(src, dst, method="normalized_conservative", extrap="value")(field)
    np.testing.assert_allclose(out, 7.0, atol=1e-10)


def test_conservative_value_sum_on_coarsen():
    """Georef IR_CONSERVATIVE: Σ out ≈ Σ src when dest partitions the same domain."""
    lon = np.linspace(-40, 40, 21)
    lat = np.linspace(-20, 20, 11)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    src = Grid(lon2d, lat2d, grtyp="L", x_axis=lon, y_axis=lat)
    # Dest: every other center (coarser, aligned subset of same window)
    lon_d = lon[::2]
    lat_d = lat[::2]
    lon2d_d, lat2d_d = np.meshgrid(lon_d, lat_d, indexing="xy")
    dst = Grid(lon2d_d, lat2d_d, grtyp="L", x_axis=lon_d, y_axis=lat_d)
    field = np.cos(np.deg2rad(lat2d)) ** 2 * (1.0 + 0.1 * np.sin(np.deg2rad(lon2d)))
    out = Regridder(src, dst, method="conservative", extrap="value")(field)
    # With w=A_ov/A_src and dest edges covering the src domain, value-sum is conserved
    assert np.sum(out) == pytest.approx(np.sum(field), rel=2e-3)


def test_conservative_area_mass_via_overlap_weights():
    """Area-integrated quantity: Σ_s src*A_src ≈ Σ_{d,s} src*A_ov constructed from weights."""
    src = _regional_l(nlon=16, nlat=9)
    lon_d = np.linspace(-40, 40, 5)
    lat_d = np.linspace(-20, 20, 3)
    lon2d, lat2d = np.meshgrid(lon_d, lat_d, indexing="xy")
    dst = Grid(lon2d, lat2d, grtyp="L", x_axis=lon_d, y_axis=lat_d)
    field = np.ones(src.shape)
    w = build_weights(src, dst, method="conservative", extrap="value")
    src_lon_e = cell_edges_1d(src.x_axis)
    src_lat_e = cell_edges_1d(src.y_axis, clamp_lat=True)
    a_src = cell_areas_from_edges(src_lon_e, src_lat_e).ravel()
    mass_src = float(np.sum(field.ravel() * a_src))
    # Reconstruct A_ov = w * A_src[col]; mass received = Σ src[col]*A_ov
    mass_recv = float(np.sum(field.ravel()[w.col] * (w.weight * a_src[w.col])))
    assert mass_recv == pytest.approx(mass_src, rel=1e-6)


def test_conservative_rejects_unsupported_u_y():
    lon = np.linspace(-10, 10, 5)
    lat = np.linspace(-5, 5, 4)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    src = Grid(lon2d, lat2d, grtyp="Y")
    dst = grids.latlon(lon, lat)
    with pytest.raises(MethodError, match="not supported"):
        build_weights(src, dst, method="conservative", extrap="value")


def test_proxy_methods_still_approx():
    src = _regional_l()
    dst = grids.latlon(np.linspace(-40, 40, 5), np.linspace(-20, 20, 3))
    w = build_weights(src, dst, method="average", extrap="value")
    assert "approx" not in w.meta
    assert w.method == "average"
    w2 = build_weights(src, dst, method="fast", extrap="value")
    assert w2.meta.get("approx") == "bilinear_proxy"
    w3 = build_weights(src, dst, method="maximum", extrap="value")
    assert w3.meta.get("approx") == "nearest_proxy"


def test_mojo_conservative_matches_numpy():
    from aether import _mojo
    from aether.conservative import cell_edges_1d, build_conservative_coo
    from aether.methods import Method

    if not _mojo.available() or not hasattr(_mojo._load(), "build_conservative_weights"):
        pytest.skip("Mojo conservative kernel unavailable")

    src = _regional_l(nlon=9, nlat=5)
    for normalize, method in (
        (False, Method.CONSERVATIVE),
        (True, Method.NORMALIZED_CONSERVATIVE),
    ):
        r, c, w, _ = build_conservative_coo(src, src, method)
        sle = cell_edges_1d(src.x_axis)
        sbe = cell_edges_1d(src.y_axis, clamp_lat=True)
        rr, cc, ww = _mojo.build_conservative(sle, sbe, sle, sbe, False, normalize)
        assert len(rr) == len(r)
        np_map = {(int(r[i]), int(c[i])): float(w[i]) for i in range(len(r))}
        mj_map = {(int(rr[i]), int(cc[i])): float(ww[i]) for i in range(len(rr))}
        assert np_map.keys() == mj_map.keys()
        for k in np_map:
            assert mj_map[k] == pytest.approx(np_map[k], rel=1e-12, abs=1e-15)
