"""Curvilinear / polygon conservative (Z/E/# → L and IV_* aliases)."""

from __future__ import annotations

import numpy as np
import pytest

from aether import Regridder, grids
from aether.build import apply_weights, build_weights
from aether.conservative import build_conservative_coo, cell_edges_1d, spherical_rect_area
from aether.conservative_curvilinear import (
    build_polygon_conservative_coo,
    build_src_bboxes,
    candidate_src_indices,
    cell_quads,
    cell_quads_from_grid,
    polygon_overlap_area,
    spherical_polygon_area,
    sutherland_hodgman,
)
from aether.errors import MethodError
from aether.grid import Grid
from aether.methods import Method
from aether.rpn_grids import rotated_egrid_to_lonlat, wrap_longitude

pytestmark = pytest.mark.h0

def _regional_l(nlon=11, nlat=7):
    lon = np.linspace(-40, 40, nlon)
    lat = np.linspace(-20, 20, nlat)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    return Grid(lon2d, lat2d, grtyp="L", x_axis=lon, y_axis=lat)


def _warped_z(nlon=12, nlat=8):
    lon = np.linspace(-30, 30, nlon)
    lat = np.linspace(20, 50, nlat)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    lon2d = lon2d + 0.15 * np.sin(np.deg2rad(lat2d))
    lat2d = lat2d + 0.05 * np.cos(np.deg2rad(lon2d))
    return Grid(lon2d, lat2d, grtyp="Z")


def test_l_quads_match_cell_edges():
    g = _regional_l(5, 3)
    quads, valid = cell_quads_from_grid(g)
    assert valid.all()
    lon_e = cell_edges_1d(g.x_axis)
    lat_e = cell_edges_1d(g.y_axis, clamp_lat=True)
    exp = np.array(
        [
            [lon_e[0], lat_e[0]],
            [lon_e[1], lat_e[0]],
            [lon_e[1], lat_e[1]],
            [lon_e[0], lat_e[1]],
        ]
    )
    np.testing.assert_allclose(quads[0], exp)


def test_spherical_polygon_matches_rect():
    a = spherical_rect_area(-10.0, 10.0, -5.0, 5.0)
    q = np.array([[-10.0, -5.0], [10.0, -5.0], [10.0, 5.0], [-10.0, 5.0]])
    np.testing.assert_allclose(spherical_polygon_area(q), a, rtol=1e-12)


def test_sutherland_hodgman_overlap_full():
    a = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]])
    b = np.array([[1.0, 1.0], [3.0, 1.0], [3.0, 3.0], [1.0, 3.0]])
    inter = sutherland_hodgman(a, b)
    assert inter.shape[0] >= 3
    # planar area of unit square overlap
    from aether.conservative_curvilinear import _planar_ring_area

    assert abs(_planar_ring_area(inter)) == pytest.approx(1.0, abs=1e-9)


def test_polygon_l_identity_matches_rectilinear():
    g = _regional_l(9, 5)
    r1, c1, w1, _ = build_polygon_conservative_coo(
        g, g, Method.NORMALIZED_CONSERVATIVE
    )
    r2, c2, w2, _ = build_conservative_coo(g, g, Method.NORMALIZED_CONSERVATIVE)
    m1 = {(int(r1[i]), int(c1[i])): float(w1[i]) for i in range(len(w1))}
    m2 = {(int(r2[i]), int(c2[i])): float(w2[i]) for i in range(len(w2))}
    assert m1.keys() == m2.keys()
    for k in m1:
        assert m1[k] == pytest.approx(m2[k], rel=1e-10, abs=1e-12)


def test_mojo_polygon_conservative_matches_numpy():
    """H0: Mojo polygon COO ↔ NumPy on warped Z→L (rel=1e-12)."""
    from aether import _mojo
    from aether.conservative_curvilinear import spherical_polygon_area

    if not _mojo.available() or not hasattr(
        _mojo._load(), "build_polygon_conservative_weights"
    ):
        pytest.skip("Mojo polygon conservative kernel unavailable")

    src = _warped_z(12, 8)
    dst = _regional_l(11, 7)
    src_q, src_ok = cell_quads(np.asarray(src.lon), np.asarray(src.lat))
    dst_q, dst_ok = cell_quads_from_grid(dst)
    src_bb = build_src_bboxes(src_q, src_ok)
    src_area = np.zeros(src_q.shape[0], dtype=np.float64)
    for k in range(src_q.shape[0]):
        if src_ok[k]:
            src_area[k] = spherical_polygon_area(src_q[k])

    for normalize, method in (
        (False, Method.CONSERVATIVE),
        (True, Method.NORMALIZED_CONSERVATIVE),
    ):
        r, c, w, meta = build_polygon_conservative_coo(src, dst, method)
        assert meta.get("backend") == "numpy_polygon_conservative"
        rr, cc, ww = _mojo.build_polygon_conservative(
            src_q, dst_q, src_area, src_bb, dst_ok, False, normalize
        )
        assert len(rr) == len(r)
        np_map = {(int(r[i]), int(c[i])): float(w[i]) for i in range(len(r))}
        mj_map = {(int(rr[i]), int(cc[i])): float(ww[i]) for i in range(len(rr))}
        assert np_map.keys() == mj_map.keys()
        for k in np_map:
            assert mj_map[k] == pytest.approx(np_map[k], rel=1e-12, abs=1e-15)


def test_candidate_search_matches_naive_small():
    src = _warped_z(6, 5)
    dst = _regional_l(4, 3)
    src_q, src_ok = cell_quads_from_grid(src)
    dst_q, dst_ok = cell_quads_from_grid(dst)
    bb = build_src_bboxes(src_q, src_ok)
    for d in range(dst_q.shape[0]):
        if not dst_ok[d]:
            continue
        cands = set(int(i) for i in candidate_src_indices(dst_q[d], bb, periodic=False))
        naive = set()
        for s in range(src_q.shape[0]):
            if not src_ok[s]:
                continue
            if polygon_overlap_area(dst_q[d], src_q[s]) > 0.0:
                naive.add(s)
        assert naive <= cands


def test_z_to_l_normalized_constant():
    src = _warped_z()
    dst = grids.global_latlon(
        lon_min=-28.0,
        lon_max=28.0,
        lat_min=22.0,
        lat_max=48.0,
        dlon=4.0,
        dlat=4.0,
    )
    w = build_weights(src, dst, method="normalized_conservative", extrap="value")
    assert "approx" not in w.meta
    assert w.meta.get("geometry") == "curvilinear_spherical"
    out = apply_weights(
        np.full(src.shape, 5.0), w, out_shape=dst.shape, extrap_value=np.nan
    )
    both = np.isfinite(out)
    assert both.mean() > 0.5
    np.testing.assert_allclose(out[both], 5.0, atol=1e-8)


def test_z_to_l_smooth_field():
    src = _warped_z()
    dst = grids.global_latlon(
        lon_min=-28.0,
        lon_max=28.0,
        lat_min=22.0,
        lat_max=48.0,
        dlon=5.0,
        dlat=5.0,
    )
    field = np.cos(np.deg2rad(src.lat)) * np.sin(np.deg2rad(src.lon))
    out = Regridder(src, dst, method="normalized_conservative", extrap="value")(field)
    assert np.isfinite(out).mean() > 0.4
    assert np.nanmax(np.abs(out)) < 2.0


def test_e_to_l_and_l_to_e_smoke():
    xlat1, xlon1, xlat2, xlon2 = 60.0, -100.0, 0.0, -10.0
    ax = np.linspace(-15.0, 15.0, 9)
    ay = np.linspace(-8.0, 8.0, 7)
    lat, lon = rotated_egrid_to_lonlat(xlat1, xlon1, xlat2, xlon2, ay, ax)
    lon = wrap_longitude(np.asarray(lon, dtype=np.float64))
    e = Grid(
        lon,
        lat,
        grtyp="Z",
        attrs={
            "xlat1": xlat1,
            "xlon1": xlon1,
            "xlat2": xlat2,
            "xlon2": xlon2,
            "ni": ax.size,
            "nj": ay.size,
        },
        x_axis=ax,
        y_axis=ay,
    )
    dst = grids.global_latlon(
        lon_min=float(np.nanmin(lon)) + 1.0,
        lon_max=float(np.nanmax(lon)) - 1.0,
        lat_min=float(np.nanmin(lat)) + 1.0,
        lat_max=float(np.nanmax(lat)) - 1.0,
        dlon=3.0,
        dlat=3.0,
    )
    w = build_weights(e, dst, method="conservative", extrap="value")
    assert w.meta.get("geometry") == "curvilinear_spherical"
    assert w.nnz > 0
    w2 = build_weights(dst, e, method="conservative", extrap="value")
    assert w2.nnz > 0


def test_z_to_z_coarsen_smoke():
    src = _warped_z(10, 8)
    lon = np.linspace(-28, 28, 5)
    lat = np.linspace(22, 48, 4)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    lon2d = lon2d + 0.1 * np.sin(np.deg2rad(lat2d))
    dst = Grid(lon2d, lat2d, grtyp="Z")
    w = build_weights(src, dst, method="normalized_conservative", extrap="value")
    assert "approx" not in w.meta
    out = apply_weights(
        np.ones(src.shape), w, out_shape=dst.shape, extrap_value=np.nan
    )
    assert np.isfinite(out).sum() > 0


def test_dateline_band_quads():
    # Keep lon continuous across 180 before corner construction
    lon = np.linspace(170.0, 190.0, 6)
    lat = np.linspace(-5.0, 5.0, 4)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    g = Grid(wrap_longitude(lon2d), lat2d, grtyp="Z")
    quads, valid = cell_quads(lon2d, lat2d)  # continuous lon input
    assert valid.any()
    for k in range(quads.shape[0]):
        if not valid[k]:
            continue
        span = float(np.max(quads[k, :, 0]) - np.min(quads[k, :, 0]))
        assert span < 40.0


def test_iv_conservative_alias_no_proxy():
    src = _warped_z()
    dst = grids.global_latlon(
        lon_min=-28.0, lon_max=28.0, lat_min=22.0, lat_max=48.0, dlon=6.0, dlat=6.0
    )
    w = build_weights(src, dst, method="iv_conservative", extrap="value")
    assert w.method == "iv_conservative"
    assert "approx" not in w.meta
    assert w.meta.get("backend") == "numpy_polygon_conservative"
    w2 = build_weights(src, dst, method="iv_normalized_conservative", extrap="value")
    assert "approx" not in w2.meta


def test_u_grid_raises():
    src = _warped_z()
    gu = Grid(src.lon, src.lat, grtyp="U", attrs={"yin_ny": 4, "subgrids": 2})
    dst = grids.global_latlon(dlon=10.0, dlat=10.0)
    with pytest.raises(MethodError, match="not supported"):
        build_weights(gu, dst, method="conservative", extrap="value")


def test_o_like_smoke():
    """O/X-style 2-D lon/lat without axes — polygon path."""
    lon = np.linspace(-50, -10, 8)
    lat = np.linspace(30, 55, 6)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    # mild shear
    lon2d = lon2d + 0.2 * (lat2d - 40.0)
    src = Grid(lon2d, lat2d, grtyp="O")
    dst = grids.global_latlon(
        lon_min=-48.0, lon_max=-12.0, lat_min=32.0, lat_max=53.0, dlon=5.0, dlat=5.0
    )
    w = build_weights(src, dst, method="conservative", extrap="value")
    assert w.meta.get("geometry") == "curvilinear_spherical"
    assert w.nnz > 0
