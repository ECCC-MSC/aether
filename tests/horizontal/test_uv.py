"""H0 UV / wind rotation: InterpUV + weightindex cosa/sina."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from aether import MethodError, Regridder, WeightError, grids
from aether.grid import Grid
from aether.rpn_grids import rotated_egrid_to_lonlat, wrap_longitude
from aether.uv import (
    angles_from_ang_deg,
    apply_uv,
    rotate_uv,
    uv2dir,
    uv2wd,
    wd2uv,
)
from aether.weights import Weights

pytestmark = pytest.mark.h0


def _dir_close(a: np.ndarray, b: np.ndarray, atol: float = 1e-8) -> None:
    delta = np.abs((np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0)
    np.testing.assert_array_less(delta, atol + 1e-15)


def test_weights_cosa_must_be_n_dst():
    with pytest.raises(WeightError, match="n_dst"):
        Weights(
            row=np.array([0, 0], dtype=np.int64),
            col=np.array([0, 1], dtype=np.int64),
            weight=np.array([0.5, 0.5]),
            n_src=2,
            n_dst=1,
            cosa=np.array([1.0, 1.0]),  # nnz length — wrong
            sina=np.array([0.0, 0.0]),
        )


def test_weights_unpaired_cosa():
    with pytest.raises(WeightError, match="cosa and sina"):
        Weights(
            row=np.array([0], dtype=np.int64),
            col=np.array([0], dtype=np.int64),
            weight=np.array([1.0]),
            n_src=1,
            n_dst=1,
            cosa=np.array([1.0]),
        )


def test_labg_uv2wd_wd2uv_roundtrip():
    g = grids.global_latlon(dlon=10.0, dlat=10.0)
    uu = np.cos(np.deg2rad(g.lat))
    vv = np.sin(np.deg2rad(g.lon))
    spd, direction = uv2wd(g, uu, vv, g.lat, g.lon)
    uu2, vv2 = wd2uv(g, spd, direction, g.lat, g.lon)
    np.testing.assert_allclose(uu2, uu, atol=1e-10, rtol=0.0)
    np.testing.assert_allclose(vv2, vv, atol=1e-10, rtol=0.0)


def test_labg_uv2wd_mojo_matches_numpy(monkeypatch):
    from aether import _mojo
    from aether.errors import GridError

    g = grids.global_latlon(dlon=10.0, dlat=10.0)
    uu = np.cos(np.deg2rad(g.lat))
    vv = np.sin(np.deg2rad(g.lon))
    uu[0, 0] = 0.0
    vv[0, 0] = 0.0
    monkeypatch.setattr("aether.uv._labg_uv2wd_mojo", lambda *a, **k: None)
    spd_np, dir_np = uv2wd(g, uu, vv, g.lat, g.lon)
    monkeypatch.undo()
    if not (_mojo.available() and hasattr(_mojo, "labg_uv2wd_compact")):
        pytest.skip("Mojo labg_uv2wd_compact unavailable")
    spd_mj, dir_mj = uv2wd(g, uu, vv, g.lat, g.lon)
    np.testing.assert_allclose(spd_mj, spd_np, rtol=1e-12, atol=1e-12)
    _dir_close(dir_mj, dir_np, atol=1e-8)
    wd = uv2dir(g, uu, vv, g.lat, g.lon)
    _dir_close(wd, dir_mj, atol=1e-8)
    assert float(wd[0, 0]) == 0.0
    lon_copy = wrap_longitude(g.lon + 360.0)
    _, dir_w = uv2wd(g, uu, vv, g.lat, lon_copy)
    _dir_close(dir_w, dir_mj, atol=1e-8)
    with pytest.raises(GridError, match="rlat/rlon"):
        _ = g.rlat


def test_ns_uv2wd_mojo_matches_numpy(monkeypatch):
    from aether import _mojo

    src_n = Grid.from_rpn("N", 11, 11, ig1=10, ig2=10, ig3=50000, ig4=0)
    uu = np.cos(np.deg2rad(src_n.lat))
    vv = np.sin(np.deg2rad(src_n.lon))
    monkeypatch.setattr("aether.uv._ns_uv2wd_mojo", lambda *a, **k: None)
    spd_np, dir_np = uv2wd(src_n, uu, vv, src_n.lat, src_n.lon)
    monkeypatch.undo()
    if not (_mojo.available() and hasattr(_mojo, "n_uv2wd_compact")):
        pytest.skip("Mojo n_uv2wd_compact unavailable")
    spd_mj, dir_mj = uv2wd(src_n, uu, vv, src_n.lat, src_n.lon)
    np.testing.assert_allclose(spd_mj, spd_np, rtol=1e-12, atol=1e-12)
    _dir_close(dir_mj, dir_np, atol=1e-8)
    src_s = Grid.from_rpn("S", 11, 11, ig1=10, ig2=10, ig3=50000, ig4=0)
    uu_s = np.ones(src_s.shape)
    vv_s = np.zeros(src_s.shape)
    monkeypatch.setattr("aether.uv._ns_uv2wd_mojo", lambda *a, **k: None)
    spd_s_np, dir_s_np = uv2wd(src_s, uu_s, vv_s, src_s.lat, src_s.lon)
    monkeypatch.undo()
    spd_s, dir_s = uv2wd(src_s, uu_s, vv_s, src_s.lat, src_s.lon)
    np.testing.assert_allclose(spd_s, spd_s_np, rtol=1e-12, atol=1e-12)
    _dir_close(dir_s, dir_s_np, atol=1e-8)


def test_rotate_uv_identity_and_90deg():
    uu = np.array([1.0, 0.0, 2.0])
    vv = np.array([0.0, 1.0, -1.0])
    c1 = np.ones(3)
    s0 = np.zeros(3)
    u2, v2 = rotate_uv(uu, vv, c1, s0)
    np.testing.assert_allclose(u2, uu)
    np.testing.assert_allclose(v2, vv)
    # 90°: cosa=0, sina=1 → (u,v)=(1,0) → (0,1)
    c0 = np.zeros(3)
    s1 = np.ones(3)
    u3, v3 = rotate_uv(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), c0, s1)
    np.testing.assert_allclose(u3, [0.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(v3, [1.0, 0.0, 0.0], atol=1e-12)


def test_angles_from_ang_deg_sign():
    c, s = angles_from_ang_deg(np.array([90.0]))
    np.testing.assert_allclose(c, [0.0], atol=1e-12)
    np.testing.assert_allclose(s, [-1.0], atol=1e-12)


def test_weightindex_identity_and_90_on_l():
    src = grids.global_latlon(
        lon_min=-20.0, lon_max=20.0, lat_min=30.0, lat_max=50.0, dlon=4.0, dlat=4.0
    )
    dst = grids.global_latlon(
        lon_min=-18.0, lon_max=18.0, lat_min=32.0, lat_max=48.0, dlon=4.0, dlat=4.0
    )
    rg = Regridder(src, dst, method="bilinear", extrap="undef")
    uu = np.ones(src.shape)
    vv = np.zeros(src.shape)
    n_dst = dst.size
    w_id = rg.weights.with_uv_angles(np.ones(n_dst), np.zeros(n_dst))
    u1, v1 = apply_uv(w_id, src, dst, uu, vv, mode="weightindex")
    u_s = rg(uu)
    v_s = rg(vv)
    both = np.isfinite(u1) & np.isfinite(u_s)
    assert both.sum() > 10
    np.testing.assert_allclose(u1[both], u_s[both], atol=1e-10)
    np.testing.assert_allclose(v1[both], v_s[both], atol=1e-10)

    # 90°: (1,0) → (0,1) after remap+rotate
    w90 = rg.weights.with_uv_angles(np.zeros(n_dst), np.ones(n_dst))
    u2, v2 = apply_uv(w90, src, dst, uu, vv, mode="weightindex")
    both2 = np.isfinite(u2) & np.isfinite(v2) & np.isfinite(u_s)
    assert both2.sum() > 10
    np.testing.assert_allclose(u2[both2], 0.0, atol=1e-9)
    np.testing.assert_allclose(v2[both2], u_s[both2], atol=1e-9)


def test_interpuv_l_to_l_identity():
    src = grids.global_latlon(
        lon_min=-30.0, lon_max=30.0, lat_min=20.0, lat_max=60.0, dlon=3.0, dlat=3.0
    )
    dst = grids.global_latlon(
        lon_min=-28.0, lon_max=28.0, lat_min=22.0, lat_max=58.0, dlon=3.0, dlat=3.0
    )
    rg = Regridder(src, dst, method="bilinear", extrap="undef")
    uu = np.cos(np.deg2rad(src.lat)) * np.sin(np.deg2rad(src.lon))
    vv = np.sin(np.deg2rad(src.lat))
    u_out, v_out = rg.apply_uv(uu, vv, mode="interpuv")
    # Scalar remap of components (correct for L↔L geographic)
    u_s = rg(uu)
    v_s = rg(vv)
    both = np.isfinite(u_out) & np.isfinite(u_s)
    assert both.mean() > 0.8
    np.testing.assert_allclose(u_out[both], u_s[both], atol=1e-8, rtol=0.0)
    np.testing.assert_allclose(v_out[both], v_s[both], atol=1e-8, rtol=0.0)


def test_interpuv_leading_levels_match_per_level():
    """Multi-level UU/VV must not IndexError when gathering dest lat/lon (#37)."""
    src = grids.global_latlon(
        lon_min=-30.0, lon_max=30.0, lat_min=20.0, lat_max=60.0, dlon=3.0, dlat=3.0
    )
    dst = grids.global_latlon(
        lon_min=-28.0, lon_max=28.0, lat_min=22.0, lat_max=58.0, dlon=3.0, dlat=3.0
    )
    rg = Regridder(src, dst, method="bilinear", extrap="undef")
    uu0 = np.cos(np.deg2rad(src.lat)) * np.sin(np.deg2rad(src.lon))
    vv0 = np.sin(np.deg2rad(src.lat))
    uu = np.stack([uu0, 2.0 * uu0, -0.5 * uu0], axis=0)
    vv = np.stack([vv0, 2.0 * vv0, -0.5 * vv0], axis=0)
    u_out, v_out = rg.apply_uv(uu, vv, mode="interpuv")
    assert u_out.shape == (3,) + dst.shape
    for k in range(3):
        u_k, v_k = rg.apply_uv(uu[k], vv[k], mode="interpuv")
        both = np.isfinite(u_out[k]) & np.isfinite(u_k)
        assert both.mean() > 0.8
        np.testing.assert_allclose(u_out[k][both], u_k[both], atol=1e-8, rtol=0.0)
        np.testing.assert_allclose(v_out[k][both], v_k[both], atol=1e-8, rtol=0.0)


def test_interpuv_y_dest_nx3_multilevel_no_indexerror():
    """IHP-style Y dest with nx==3 must not trip _take_fin reshape(#37 Theme 2)."""
    src = grids.global_latlon(
        lon_min=-130.0, lon_max=-70.0, lat_min=40.0, lat_max=55.0, dlon=2.0, dlat=2.0
    )
    lon = np.array([[-73.75, -79.38, -123.18]], dtype=np.float64)
    lat = np.array([[45.73, 43.40, 49.18]], dtype=np.float64)
    dst = Grid.from_lonlat(lon, lat, grtyp="Y")
    assert dst.shape == (1, 3)
    rg = Regridder(src, dst, method="bilinear", extrap="maximum")
    uu0 = np.cos(np.deg2rad(src.lat))
    vv0 = np.sin(np.deg2rad(src.lon))
    uu = np.stack([uu0 * (1.0 + 0.01 * k) for k in range(12)], axis=0)
    vv = np.stack([vv0 * (1.0 + 0.01 * k) for k in range(12)], axis=0)
    u_out, v_out = rg.apply_uv(uu, vv, mode="interpuv")
    assert u_out.shape == (12, 1, 3)
    assert v_out.shape == (12, 1, 3)
    assert np.isfinite(u_out).any()


def test_maximum_extrap_linear_past_edge_not_value_clamp():
    """MAXIMUM keeps tx past [0,1] on the edge pair; VALUE clamps t→1 (#37)."""
    from aether.vectorized import build_stencil_vectorized
    from aether.methods import Extrap, Method

    nx, ny = 5, 4
    # One dest just past the last column (fx = nx-1 + 0.3 → edge pair i0=nx-2).
    fx = np.array([nx - 1 + 0.3], dtype=np.float64)
    fy = np.array([1.25], dtype=np.float64)
    _r_m, c_m, w_m = build_stencil_vectorized(
        fx, fy, nx, ny, Method.LINEAR, Extrap.MAXIMUM
    )
    _r_v, c_v, w_v = build_stencil_vectorized(
        fx, fy, nx, ny, Method.LINEAR, Extrap.VALUE
    )
    assert c_m.size > 0 and c_v.size > 0
    # Reconstruct x-weights on j0=1 (ty=0.25 → row factor 0.75).
    j0 = 1
    i0, i1 = nx - 2, nx - 1
    col0 = j0 * nx + i0
    col1 = j0 * nx + i1
    w0_m = float(w_m[c_m == col0].sum()) if np.any(c_m == col0) else 0.0
    w1_m = float(w_m[c_m == col1].sum()) if np.any(c_m == col1) else 0.0
    w0_v = float(w_v[c_v == col0].sum()) if np.any(c_v == col0) else 0.0
    w1_v = float(w_v[c_v == col1].sum()) if np.any(c_v == col1) else 0.0
    # MAXIMUM tx=1.3 → w0=(1-1.3)*0.75, w1=1.3*0.75
    np.testing.assert_allclose(w0_m, (1.0 - 1.3) * 0.75, atol=1e-12)
    np.testing.assert_allclose(w1_m, 1.3 * 0.75, atol=1e-12)
    # VALUE tx=1 → w0=0, w1=0.75
    np.testing.assert_allclose(w0_v, 0.0, atol=1e-12)
    np.testing.assert_allclose(w1_v, 0.75, atol=1e-12)
    assert not np.isclose(w0_m, w0_v) or not np.isclose(w1_m, w1_v)


def _rotated_e_grid(
    *,
    ni: int = 21,
    nj: int = 11,
    xlat1: float = 60.0,
    xlon1: float = -100.0,
    xlat2: float = 0.0,
    xlon2: float = -10.0,
) -> Grid:
    ax = np.linspace(-20.0, 20.0, ni)
    ay = np.linspace(-10.0, 10.0, nj)
    lat, lon = rotated_egrid_to_lonlat(xlat1, xlon1, xlat2, xlon2, ay, ax)
    lon = wrap_longitude(np.asarray(lon, dtype=np.float64))
    lat = np.asarray(lat, dtype=np.float64)
    return Grid(
        lon,
        lat,
        grtyp="Z",
        attrs={
            "xlat1": xlat1,
            "xlon1": xlon1,
            "xlat2": xlat2,
            "xlon2": xlon2,
            "ni": ni,
            "nj": nj,
        },
        x_axis=ax,
        y_axis=ay,
    )


def test_e_uv2wd_2d_mojo_matches_numpy(monkeypatch):
    """On-grid 2-D E UV2WD: Mojo ravel path vs NumPy XYZ/einsum."""
    from aether import _mojo

    src = _rotated_e_grid()
    uu = np.cos(np.deg2rad(src.lat)) * np.sin(np.deg2rad(src.lon))
    vv = np.sin(np.deg2rad(src.lat))
    monkeypatch.setattr("aether.uv._e_uv2wd_mojo", lambda *a, **k: None)
    spd_np, dir_np = uv2wd(src, uu, vv, src.lat, src.lon)
    monkeypatch.undo()
    if not (_mojo.available() and hasattr(_mojo, "e_uv2wd_compact")):
        pytest.skip("Mojo e_uv2wd_compact unavailable")
    spd_mj, dir_mj = uv2wd(src, uu, vv, src.lat, src.lon)
    assert spd_mj.shape == uu.shape
    np.testing.assert_allclose(spd_mj, spd_np, rtol=1e-12, atol=1e-12)
    _dir_close(dir_mj, dir_np, atol=1e-8)


def test_e_uv2wd_leading_dim_broadcast():
    src = _rotated_e_grid()
    uu = np.cos(np.deg2rad(src.lat)) * np.sin(np.deg2rad(src.lon))
    vv = np.sin(np.deg2rad(src.lat))
    spd0, dir0 = uv2wd(src, uu, vv, src.lat, src.lon)
    nlev = 3
    uu3 = np.stack([uu * (k + 1) for k in range(nlev)], axis=0)
    vv3 = np.stack([vv * (k + 1) for k in range(nlev)], axis=0)
    spd3, dir3 = uv2wd(src, uu3, vv3, src.lat, src.lon)
    assert spd3.shape == (nlev, src.ny, src.nx)
    for k in range(nlev):
        np.testing.assert_allclose(spd3[k], spd0 * (k + 1), rtol=1e-12, atol=1e-12)
        _dir_close(dir3[k], dir0, atol=1e-8)


def test_e_rlat_rlon_cached_matches_omit_kwargs():
    src = _rotated_e_grid()
    uu = np.ones(src.shape)
    vv = np.zeros(src.shape)
    rlat = src.rlat
    rlon = src.rlon
    assert src.rlat is rlat and src.rlon is rlon
    spd0, dir0 = uv2wd(src, uu, vv, src.lat, src.lon)
    spd1, dir1 = uv2wd(src, uu, vv, src.lat, src.lon, rlat=rlat, rlon=rlon)
    np.testing.assert_allclose(spd0, spd1, rtol=1e-12, atol=1e-12)
    _dir_close(dir0, dir1, atol=1e-8)
    _dir_close(uv2dir(src, uu, vv, src.lat, src.lon, rlat=rlat, rlon=rlon), dir0)


def test_interpuv_e_uv2wd_differs_from_l_and_remap_smoke():
    """Tilted E UV2WD differs from L; E→L apply_uv is finite and non-scalar."""
    src = _rotated_e_grid()
    # Rotated-mesh corner (not rlat=rlon=0) so EN basis rotation is visible
    lat = np.array([[float(src.lat[0, 0])]])
    lon = np.array([[float(src.lon[0, 0])]])
    uu = np.array([[1.0]])
    vv = np.array([[0.0]])
    g_l = grids.latlon(lon.ravel(), lat.ravel())
    spd_e, dir_e = uv2wd(src, uu, vv, lat, lon)
    spd_l, dir_l = uv2wd(g_l, uu, vv, lat, lon)
    assert abs(float(np.asarray(dir_e).ravel()[0] - np.asarray(dir_l).ravel()[0])) > 1.0

    dst = grids.global_latlon(
        lon_min=float(np.nanmin(src.lon)) + 2.0,
        lon_max=float(np.nanmax(src.lon)) - 2.0,
        lat_min=float(np.nanmin(src.lat)) + 2.0,
        lat_max=float(np.nanmax(src.lat)) - 2.0,
        dlon=2.0,
        dlat=2.0,
    )
    rg = Regridder(src, dst, method="bilinear", extrap="undef")
    uu = np.ones(src.shape)
    vv = np.zeros(src.shape)
    u_uv, v_uv = rg.apply_uv(uu, vv, mode="interpuv")
    u_s = rg(uu)
    v_s = rg(vv)
    both = np.isfinite(u_uv) & np.isfinite(u_s)
    assert both.sum() > 20
    delta = np.nanmean(np.abs(u_uv[both] - u_s[both])) + np.nanmean(
        np.abs(v_uv[both] - v_s[both])
    )
    assert delta > 1e-3


def test_apply_uv_auto_routing():
    src = grids.global_latlon(dlon=5.0, dlat=5.0)
    dst = grids.global_latlon(dlon=10.0, dlat=10.0)
    rg = Regridder(src, dst, method="nearest", extrap="undef")
    uu = np.ones(src.shape)
    vv = np.zeros(src.shape)
    u_a, v_a = rg.apply_uv(uu, vv, mode="auto")  # interpuv
    u_i, v_i = rg.apply_uv(uu, vv, mode="interpuv")
    np.testing.assert_allclose(u_a, u_i, equal_nan=True)
    np.testing.assert_allclose(v_a, v_i, equal_nan=True)

    w = rg.weights.with_uv_angles(
        np.ones(dst.size), np.zeros(dst.size)
    )
    rg2 = Regridder(src, dst, method="nearest", weights=w, extrap="undef")
    u_b, v_b = rg2.apply_uv(uu, vv, mode="auto")
    u_w, v_w = rg2.apply_uv(uu, vv, mode="weightindex")
    np.testing.assert_allclose(u_b, u_w, equal_nan=True)
    np.testing.assert_allclose(v_b, v_w, equal_nan=True)


def test_uv_parquet_roundtrip(tmp_path: Path):
    src = grids.global_latlon(dlon=20.0, dlat=20.0)
    dst = grids.global_latlon(dlon=40.0, dlat=40.0)
    rg = Regridder(src, dst, method="nearest", extrap="undef")
    w = rg.weights.with_uv_angles(np.ones(dst.size), np.zeros(dst.size))
    path = tmp_path / "w.parquet"
    w.to_parquet(path)
    w2 = Weights.from_parquet(path)
    assert w2.cosa is not None and w2.sina is not None
    np.testing.assert_allclose(w2.cosa, w.cosa)
    np.testing.assert_allclose(w2.sina, w.sina)
    assert w2.cosa.size == w2.n_dst


def test_ns_uv2wd_wd2uv_roundtrip():
    """Polar-stereo N/S UV2WD ↔ WD2UV round-trip (librmn ez_*llwfgdw)."""
    src_n = Grid.from_rpn("N", 21, 21, ig1=10, ig2=10, ig3=50000, ig4=0)
    uu = np.cos(np.deg2rad(src_n.lat))
    vv = np.sin(np.deg2rad(src_n.lon))
    spd, direction = uv2wd(src_n, uu, vv, src_n.lat, src_n.lon)
    uu2, vv2 = wd2uv(src_n, spd, direction, src_n.lat, src_n.lon)
    np.testing.assert_allclose(uu2, uu, atol=1e-10, rtol=0.0)
    np.testing.assert_allclose(vv2, vv, atol=1e-10, rtol=0.0)

    src_s = Grid.from_rpn("S", 21, 21, ig1=10, ig2=10, ig3=50000, ig4=0)
    uu_s = np.ones(src_s.shape)
    vv_s = np.zeros(src_s.shape)
    spd_s, dir_s = uv2wd(src_s, uu_s, vv_s, src_s.lat, src_s.lon)
    uu3, vv3 = wd2uv(src_s, spd_s, dir_s, src_s.lat, src_s.lon)
    np.testing.assert_allclose(uu3, uu_s, atol=1e-10, rtol=0.0)
    np.testing.assert_allclose(vv3, vv_s, atol=1e-10, rtol=0.0)


def test_ns_uv2wd_known_westerly():
    """N-grid: UU>0 VV=0 → meteorological direction uses lon+dgrw."""
    src = Grid.from_rpn("N", 5, 5, ig1=3, ig2=3, ig3=50000, ig4=0)
    dgrw = float(src.attrs["ps_dlon"])
    i, j = 2, 2
    lon = float(src.lon[j, i])
    uu = np.zeros(src.shape)
    vv = np.zeros(src.shape)
    uu[j, i] = 1.0
    spd, direction = uv2wd(src, uu, vv, src.lat, src.lon)
    assert abs(float(spd[j, i]) - 1.0) < 1e-12
    # ez_llwfgdw N: dir = lon + dgrw - atan2(0, uu)*180/pi = lon + dgrw
    expect = (lon + dgrw) % 360.0
    assert abs(float(direction[j, i]) - expect) < 1e-6


def test_apply_uv_u_panels_smoke():
    """Yin-Yang apply_uv (InterpYYUV-style) produces finite rotated wind."""
    from aether.rpn_grids import rotated_egrid_to_lonlat

    def _panel(pole, *, ni=36, nj=25, yang=False):
        xlat1, xlon1, xlat2, xlon2 = pole
        ax = np.linspace(0.0, 359.0, ni)
        ay = np.linspace(-89.0, 89.0, nj)
        lat, lon = rotated_egrid_to_lonlat(xlat1, xlon1, xlat2, xlon2, ay, ax)
        key = "yang_pole" if yang else "yin_pole"
        return Grid(
            wrap_longitude(lon),
            lat,
            grtyp="Y",
            attrs={
                "panel_pole": pole,
                key: pole,
                "xlat1": xlat1,
                "xlon1": xlon1,
                "xlat2": xlat2,
                "xlon2": xlon2,
                "grref": "E",
            },
            x_axis=ax,
            y_axis=ay,
        )

    yin = _panel((0.0, 0.0, 0.0, -90.0))
    yang = _panel((0.0, -90.0, 0.0, 0.0), yang=True)
    dst = grids.global_latlon(dlon=20.0, dlat=20.0)
    uu = np.concatenate([np.ones(yin.shape), np.ones(yang.shape)], axis=0)
    vv = np.concatenate([np.zeros(yin.shape), np.zeros(yang.shape)], axis=0)
    rg = Regridder.from_yin_yang(yin, yang, dst, method="nearest", extrap="undef")
    u_out, v_out = rg.apply_uv(uu, vv, mode="interpuv")
    assert u_out.shape == dst.shape
    assert np.isfinite(u_out).mean() > 0.2
    assert np.isfinite(v_out).mean() > 0.2
    with pytest.raises(MethodError, match="weightindex"):
        rg.apply_uv(uu, vv, mode="weightindex")


def test_yy_uv_panel_remapper_cache_reuse():
    """Second apply_uv must reuse yin/yang remappers and match the first result."""
    from aether.rpn_grids import rotated_egrid_to_lonlat, wrap_longitude

    def _panel(pole, *, ni=36, nj=25, yang=False):
        xlat1, xlon1, xlat2, xlon2 = pole
        ax = np.linspace(0.0, 359.0, ni)
        ay = np.linspace(-89.0, 89.0, nj)
        lat, lon = rotated_egrid_to_lonlat(xlat1, xlon1, xlat2, xlon2, ay, ax)
        key = "yang_pole" if yang else "yin_pole"
        return Grid(
            wrap_longitude(lon),
            lat,
            grtyp="Y",
            attrs={
                "panel_pole": pole,
                key: pole,
                "xlat1": xlat1,
                "xlon1": xlon1,
                "xlat2": xlat2,
                "xlon2": xlon2,
                "grref": "E",
            },
            x_axis=ax,
            y_axis=ay,
        )

    yin = _panel((0.0, 0.0, 0.0, -90.0))
    yang = _panel((0.0, -90.0, 0.0, 0.0), yang=True)
    dst = grids.global_latlon(dlon=20.0, dlat=20.0)
    uu = np.concatenate([np.ones(yin.shape), np.ones(yang.shape)], axis=0)
    vv = np.concatenate([np.zeros(yin.shape), np.zeros(yang.shape)], axis=0)
    rg = Regridder.from_yin_yang(yin, yang, dst, method="bilinear", extrap="undef")
    u1, v1 = rg.apply_uv(uu, vv, mode="interpuv")
    cache = rg._yy_uv_cache
    assert cache is not None and cache.ready(rg.method.value)
    assert cache.yang_owned is not None
    rg_yin_id = id(cache.rg_yin)
    rg_yang_id = id(cache.rg_yang)
    owned_id = id(cache.yang_owned)
    u2, v2 = rg.apply_uv(uu, vv, mode="interpuv")
    assert id(rg._yy_uv_cache.rg_yin) == rg_yin_id
    assert id(rg._yy_uv_cache.rg_yang) == rg_yang_id
    assert id(rg._yy_uv_cache.yang_owned) == owned_id
    np.testing.assert_allclose(u2, u1, equal_nan=True)
    np.testing.assert_allclose(v2, v1, equal_nan=True)


def _skewed_o(ni: int = 11, nj: int = 9) -> Grid:
    """Gently sheared lat-lon mesh tagged as grtyp O."""
    lon1d = np.linspace(-20.0, 20.0, ni)
    lat1d = np.linspace(30.0, 50.0, nj)
    lon2d, lat2d = np.meshgrid(lon1d, lat1d, indexing="xy")
    # Shear lon with latitude so i-dir is not pure east
    lon2d = lon2d + 0.15 * (lat2d - lat2d.mean())
    return Grid(lon2d, lat2d, grtyp="O")


def test_o_uv2wd_wd2uv_roundtrip():
    g = _skewed_o()
    uu = np.cos(np.deg2rad(g.lat))
    vv = np.sin(np.deg2rad(g.lon))
    spd, direction = uv2wd(g, uu, vv, g.lat, g.lon)
    uu2, vv2 = wd2uv(g, spd, direction, g.lat, g.lon)
    # Interior (avoid edge extrapolation noise)
    sl = (slice(2, -2), slice(2, -2))
    np.testing.assert_allclose(uu2[sl], uu[sl], atol=1e-8, rtol=0.0)
    np.testing.assert_allclose(vv2[sl], vv[sl], atol=1e-8, rtol=0.0)


def test_o_wd2uv_identity_matches_locate(monkeypatch):
    """Cell-centre shortcut must match locate+sample_dij on the grid's own nodes."""
    g = _skewed_o()
    uu = np.cos(np.deg2rad(g.lat))
    vv = np.sin(np.deg2rad(g.lon))
    spd, direction = uv2wd(g, uu, vv, g.lat, g.lon)
    uu_id, vv_id = wd2uv(g, spd, direction, g.lat, g.lon)
    monkeypatch.setattr("aether.uv_ocean._is_grid_nodes", lambda *_a, **_k: False)
    uu_loc, vv_loc = wd2uv(g, spd, direction, g.lat, g.lon)
    sl = (slice(2, -2), slice(2, -2))
    np.testing.assert_allclose(uu_id[sl], uu_loc[sl], atol=1e-8, rtol=0.0)
    np.testing.assert_allclose(vv_id[sl], vv_loc[sl], atol=1e-8, rtol=0.0)


def test_yy_uv_overlap_maskyy_not_rebuilt(monkeypatch):
    """Second apply must not recompute MaskYY ownership."""
    from aether.grids import yymask

    def _panel(pole, *, ni=36, nj=25, yang=False):
        xlat1, xlon1, xlat2, xlon2 = pole
        ax = np.linspace(0.0, 359.0, ni)
        ay = np.linspace(-89.0, 89.0, nj)
        lat, lon = rotated_egrid_to_lonlat(xlat1, xlon1, xlat2, xlon2, ay, ax)
        key = "yang_pole" if yang else "yin_pole"
        return Grid(
            wrap_longitude(lon),
            lat,
            grtyp="Y",
            attrs={
                "panel_pole": pole,
                key: pole,
                "xlat1": xlat1,
                "xlon1": xlon1,
                "xlat2": xlat2,
                "xlon2": xlon2,
                "grref": "E",
            },
            x_axis=ax,
            y_axis=ay,
        )

    yin = _panel((0.0, 0.0, 0.0, -90.0))
    yang = _panel((0.0, -90.0, 0.0, 0.0), yang=True)
    dst = grids.global_latlon(dlon=20.0, dlat=20.0)
    uu = np.concatenate([np.ones(yin.shape), np.ones(yang.shape)], axis=0)
    vv = np.concatenate([np.zeros(yin.shape), np.zeros(yang.shape)], axis=0)
    n = {"n": 0}
    orig = yymask.maskyy_ownership

    def _counting(*args, **kwargs):
        n["n"] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(yymask, "maskyy_ownership", _counting)
    rg = Regridder.from_yin_yang(yin, yang, dst, method="bilinear", extrap="undef")
    rg.apply_uv(uu, vv, mode="interpuv")
    assert n["n"] == 1
    rg.apply_uv(uu, vv, mode="interpuv")
    assert n["n"] == 1


def test_yy_uv_overlap_kd_not_rebuilt(monkeypatch):
    """When MaskYY cannot run, geometry KD ownership is computed once."""
    from scipy.spatial import cKDTree

    from aether.grids import yymask

    def _panel(pole, *, ni=36, nj=25, yang=False):
        xlat1, xlon1, xlat2, xlon2 = pole
        ax = np.linspace(0.0, 359.0, ni)
        ay = np.linspace(-89.0, 89.0, nj)
        lat, lon = rotated_egrid_to_lonlat(xlat1, xlon1, xlat2, xlon2, ay, ax)
        key = "yang_pole" if yang else "yin_pole"
        return Grid(
            wrap_longitude(lon),
            lat,
            grtyp="Y",
            attrs={
                "panel_pole": pole,
                key: pole,
                "xlat1": xlat1,
                "xlon1": xlon1,
                "xlat2": xlat2,
                "xlon2": xlon2,
                "grref": "E",
            },
            x_axis=ax,
            y_axis=ay,
        )

    yin = _panel((0.0, 0.0, 0.0, -90.0))
    yang = _panel((0.0, -90.0, 0.0, 0.0), yang=True)
    dst = grids.global_latlon(dlon=20.0, dlat=20.0)
    uu = np.concatenate([np.ones(yin.shape), np.ones(yang.shape)], axis=0)
    vv = np.concatenate([np.zeros(yin.shape), np.zeros(yang.shape)], axis=0)
    n_tree = {"n": 0}

    class _CountingTree(cKDTree):
        def __init__(self, *args, **kwargs):
            n_tree["n"] += 1
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(yymask, "maskyy_can_apply", lambda _yin: False)
    monkeypatch.setattr("scipy.spatial.cKDTree", _CountingTree)
    rg = Regridder.from_yin_yang(yin, yang, dst, method="bilinear", extrap="undef")
    rg.apply_uv(uu, vv, mode="interpuv")
    n1 = n_tree["n"]
    assert n1 >= 2
    rg.apply_uv(uu, vv, mode="interpuv")
    assert n_tree["n"] == n1


def test_o_to_l_analytic_en_wind():
    """EN wind on O → apply_uv → L recovers EN (interior)."""
    from aether.uv import _labg_uv2wd

    src = _skewed_o(ni=13, nj=11)
    dst = grids.global_latlon(
        lon_min=float(np.nanmin(src.lon)) + 2.0,
        lon_max=float(np.nanmax(src.lon)) - 2.0,
        lat_min=float(np.nanmin(src.lat)) + 1.5,
        lat_max=float(np.nanmax(src.lat)) - 1.5,
        dlon=2.0,
        dlat=2.0,
    )
    ue = np.ones(src.shape)
    vn = np.zeros(src.shape)
    spd_e, dir_e = _labg_uv2wd(ue, vn)
    uu_o, vv_o = wd2uv(src, spd_e, dir_e, src.lat, src.lon)

    rg = Regridder(src, dst, method="bilinear", extrap="undef")
    u_out, v_out = rg.apply_uv(uu_o, vv_o, mode="interpuv")
    both = np.isfinite(u_out) & np.isfinite(v_out)
    assert both.mean() > 0.5
    np.testing.assert_allclose(u_out[both], 1.0, atol=2e-3, rtol=0.0)
    np.testing.assert_allclose(v_out[both], 0.0, atol=2e-3, rtol=0.0)


def test_l_to_o_recovers_en():
    from aether.uv import _labg_wd2uv

    src = grids.global_latlon(
        lon_min=-18.0, lon_max=18.0, lat_min=32.0, lat_max=48.0, dlon=2.0, dlat=2.0
    )
    dst = _skewed_o(ni=11, nj=9)
    ue = np.ones(src.shape)
    vn = np.zeros(src.shape)
    rg = Regridder(src, dst, method="bilinear", extrap="undef")
    u_o, v_o = rg.apply_uv(ue, vn, mode="interpuv")
    spd, direction = uv2wd(dst, u_o, v_o, dst.lat, dst.lon)
    ue2, vn2 = _labg_wd2uv(spd, direction)
    both = np.isfinite(ue2) & np.isfinite(vn2)
    assert both.mean() > 0.5
    np.testing.assert_allclose(ue2[both], 1.0, atol=5e-3, rtol=0.0)
    np.testing.assert_allclose(vn2[both], 0.0, atol=5e-3, rtol=0.0)


def test_m_uv_en_roundtrip_and_remap():
    lon = np.array([0.0, 10.0, 10.0, 0.0])
    lat = np.array([0.0, 0.0, 10.0, 10.0])
    idx = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    src = Grid.from_rpn("M", lon.size, 1, ax=lon, ay=lat, idx=idx)
    uu = np.array([[1.0, 1.0, 1.0, 1.0]])
    vv = np.array([[0.0, 0.0, 0.0, 0.0]])
    spd, direction = uv2wd(src, uu, vv, src.lat, src.lon)
    uu2, vv2 = wd2uv(src, spd, direction, src.lat, src.lon)
    np.testing.assert_allclose(uu2, uu, atol=1e-10)
    np.testing.assert_allclose(vv2, vv, atol=1e-10)

    dst = grids.latlon(np.linspace(1.0, 9.0, 5), np.linspace(1.0, 9.0, 5))
    rg = Regridder(src, dst, method="linear", extrap="undef")
    u_out, v_out = rg.apply_uv(uu, vv, mode="interpuv")
    both = np.isfinite(u_out) & np.isfinite(v_out)
    assert both.any()
    np.testing.assert_allclose(u_out[both], 1.0, atol=1e-6)
    np.testing.assert_allclose(v_out[both], 0.0, atol=1e-6)
