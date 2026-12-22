"""Isolines — marching squares on a structured 2-D field."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from aether import GridError, isolines

pytestmark = pytest.mark.h0


def _l_field(z: np.ndarray, *, periodic: bool = False) -> xr.DataArray:
    ny, nx = z.shape
    if periodic:
        lon = np.linspace(-180.0, 180.0, nx, endpoint=False)
        lat = np.linspace(-40.0, 40.0, ny)
    else:
        lon = -80.0 + 0.5 * np.arange(nx)
        lat = 40.0 + 0.5 * np.arange(ny)
    return xr.DataArray(
        z.astype(np.float64),
        dims=("y", "x"),
        coords={"y": np.arange(ny), "x": np.arange(nx), "lat": ("y", lat), "lon": ("x", lon)},
        attrs={"grtyp": "L"},
        name="PN",
    )


def test_isolines_closed_blob():
    ny, nx = 21, 21
    jj, ii = np.ogrid[0:ny, 0:nx]
    z = 10.0 * np.exp(-((ii - 10) ** 2 + (jj - 10) ** 2) / 12.0)
    da = _l_field(z)
    out = isolines(da, levels=[5.0], simplify=0.0)
    assert out.sizes["n_lines"] >= 1
    k = 0
    sl = slice(int(out.offsets[k]), int(out.offsets[k + 1]))
    assert sl.stop - sl.start >= 4
    assert int(out.closed[k]) == 1
    assert "lon" in out and "lat" in out and "i" in out


def test_isolines_saddle_two_segments():
    z = np.array(
        [
            [0.0, 0.0, 2.0],
            [0.0, 1.0, 2.0],
            [2.0, 2.0, 0.0],
        ]
    )
    da = _l_field(z)
    out = isolines(da, levels=[1.0], simplify=0.0)
    assert out.sizes["n_lines"] >= 1


def test_isolines_fst_fill_not_crossed_and_empty():
    ny, nx = 8, 12
    z = np.broadcast_to(np.linspace(0.0, 10.0, nx), (ny, nx)).copy()
    z[3:6, 4:7] = 1.0e30
    da = _l_field(z)
    out = isolines(da, levels=[5.0], simplify=0.0)
    assert out.sizes["n_lines"] >= 1
    ii = np.asarray(out.i.values)
    jj = np.asarray(out.j.values)
    inside = (ii >= 4.0) & (ii <= 6.0) & (jj >= 3.0) & (jj <= 5.0)
    assert not np.any(inside)
    empty = isolines(da, levels=np.array([], dtype=np.float64))
    assert empty.offsets.size == 1 and int(empty.offsets[0]) == 0


def test_isolines_levels_must_increase():
    da = _l_field(np.arange(16.0).reshape(4, 4))
    with pytest.raises(GridError, match="strictly increasing"):
        isolines(da, levels=[3.0, 2.0, 1.0])


def test_isolines_periodic_wrap_stays_one_or_more_csr_lines():
    ny, nx = 16, 32
    ii = np.arange(nx)
    dwrap = np.minimum(ii, nx - ii)
    z = np.exp(-(dwrap[None, :].astype(np.float64) ** 2) / 8.0)
    z = np.broadcast_to(z, (ny, nx)).copy()
    da = _l_field(z, periodic=True)
    out = isolines(da, levels=[0.5], lon_periodic=True, simplify=0.0)
    assert out.sizes["n_lines"] >= 1
    # wrap is native-grid: at least one line should use high i near nx-1 and/or low i
    i = np.asarray(out.i.values)
    assert np.any(i < 3.0) or np.any(i > nx - 4.0)


def _canon_segs(i0, j0, i1, j1, li):
    i0 = np.asarray(i0, dtype=np.float64).reshape(-1)
    j0 = np.asarray(j0, dtype=np.float64).reshape(-1)
    i1 = np.asarray(i1, dtype=np.float64).reshape(-1)
    j1 = np.asarray(j1, dtype=np.float64).reshape(-1)
    li = np.asarray(li, dtype=np.int32).reshape(-1)
    swap = (i0 > i1) | ((i0 == i1) & (j0 > j1))
    a0 = np.where(swap, i1, i0)
    b0 = np.where(swap, j1, j0)
    a1 = np.where(swap, i0, i1)
    b1 = np.where(swap, j0, j1)
    order = np.lexsort((b1, a1, b0, a0, li))
    return (
        li[order],
        np.round(a0[order], 12),
        np.round(b0[order], 12),
        np.round(a1[order], 12),
        np.round(b1[order], 12),
    )


def test_isolines_segments_mojo_numpy_parity():
    from aether import _mojo
    from aether.isoline import isolines_segments_numpy

    _mojo._reload()
    if not _mojo.available() or not hasattr(_mojo._load() or object(), "isolines_segments"):
        pytest.skip("Mojo isolines_segments unavailable")
    rng = np.random.default_rng(5)
    z = rng.normal(size=(14, 18))
    z[4, 6] = np.nan
    levels = np.array([-0.5, 0.25, 0.8], dtype=np.float64)
    np_pack = isolines_segments_numpy(z, levels, False)
    mj_pack = _mojo.isolines_segments(z, levels, False)
    a, b = _canon_segs(*np_pack), _canon_segs(*mj_pack)
    np.testing.assert_array_equal(a[0], b[0])
    for k in range(1, 5):
        np.testing.assert_allclose(a[k], b[k], rtol=0.0, atol=1e-12)

    ny, nx = 10, 16
    ii = np.arange(nx)
    dwrap = np.minimum(ii, nx - ii)
    zw = np.broadcast_to(np.exp(-(dwrap.astype(np.float64) ** 2) / 8.0), (ny, nx)).copy()
    lev_w = np.array([0.5], dtype=np.float64)
    np_w = isolines_segments_numpy(zw, lev_w, True)
    mj_w = _mojo.isolines_segments(zw, lev_w, True)
    aw, bw = _canon_segs(*np_w), _canon_segs(*mj_w)
    np.testing.assert_array_equal(aw[0], bw[0])
    for k in range(1, 5):
        np.testing.assert_allclose(aw[k], bw[k], rtol=0.0, atol=1e-12)


def _canon_closed_line(ds, k: int) -> np.ndarray:
    sl = slice(int(ds.offsets[k]), int(ds.offsets[k + 1]))
    pts = np.column_stack(
        (np.asarray(ds.i.values[sl]), np.asarray(ds.j.values[sl]))
    )
    if pts.shape[0] > 1 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    if pts.shape[0] == 0:
        return pts
    k0 = int(np.lexsort((np.round(pts[:, 1], 12), np.round(pts[:, 0], 12)))[0])
    pts = np.roll(pts, -k0, axis=0)
    if pts.shape[0] > 2:
        nxt = tuple(np.round(pts[1], 12))
        prv = tuple(np.round(pts[-1], 12))
        if nxt > prv:
            pts = np.vstack((pts[0:1], pts[:0:-1]))
    return np.round(pts, 12)


def test_isolines_mojo_numpy_pipeline_parity(monkeypatch):
    from aether import _mojo

    _mojo._reload()
    if not _mojo.available() or not hasattr(_mojo._load() or object(), "isolines_segments"):
        pytest.skip("Mojo isolines_segments unavailable")
    ny, nx = 21, 21
    jj, ii = np.ogrid[0:ny, 0:nx]
    z = 10.0 * np.exp(-((ii - 10) ** 2 + (jj - 10) ** 2) / 12.0)
    da = _l_field(z)
    monkeypatch.setenv("AETHER_ISOLINE_BACKEND", "numpy")
    np_out = isolines(da, levels=[5.0], simplify=0.0)
    monkeypatch.setenv("AETHER_ISOLINE_BACKEND", "mojo")
    mj_out = isolines(da, levels=[5.0], simplify=0.0)
    assert int(np_out.sizes["n_lines"]) == int(mj_out.sizes["n_lines"])
    np.testing.assert_allclose(np_out.level.values, mj_out.level.values, atol=1e-12)
    np.testing.assert_array_equal(np_out.closed.values, mj_out.closed.values)
    for k in range(int(np_out.sizes["n_lines"])):
        np.testing.assert_allclose(
            _canon_closed_line(np_out, k),
            _canon_closed_line(mj_out, k),
            rtol=0.0,
            atol=1e-12,
        )


def _canon_polyline(ii, jj, closed: bool):
    pts = np.column_stack((np.asarray(ii, dtype=np.float64), np.asarray(jj, dtype=np.float64)))
    if closed and pts.shape[0] > 1 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    if pts.shape[0] == 0:
        return (bool(closed), ())
    k0 = int(np.lexsort((np.round(pts[:, 1], 12), np.round(pts[:, 0], 12)))[0])
    pts = np.roll(pts, -k0, axis=0)
    if pts.shape[0] > 2:
        nxt = tuple(np.round(pts[1], 12))
        prv = tuple(np.round(pts[-1], 12))
        if nxt > prv:
            pts = np.vstack((pts[0:1], pts[:0:-1]))
    return (bool(closed), tuple(map(tuple, np.round(pts, 12).tolist())))


def test_isolines_packed_stitch_matches_tuple_link():
    from aether.isoline import (
        _link,
        _link_packed,
        _packed_to_segs,
        isolines_segments_numpy,
    )

    rng = np.random.default_rng(9)
    z = rng.normal(size=(12, 16))
    levels = np.array([-0.4, 0.25], dtype=np.float64)
    i0, j0, i1, j1, li = isolines_segments_numpy(z, levels, False)
    nx = z.shape[1]
    for ilev in range(levels.size):
        old = _link(_packed_to_segs(i0, j0, i1, j1, li, ilev), nx, False)
        m = li == ilev
        new = _link_packed(i0[m], j0[m], i1[m], j1[m], nx, False)
        canon_old = sorted(_canon_polyline(a, b, c) for a, b, c in old)
        canon_new = sorted(_canon_polyline(a, b, c) for a, b, c in new)
        assert canon_old == canon_new

    ny, nx = 10, 16
    ii = np.arange(nx)
    dwrap = np.minimum(ii, nx - ii)
    zw = np.broadcast_to(np.exp(-(dwrap.astype(np.float64) ** 2) / 8.0), (ny, nx)).copy()
    lev_w = np.array([0.5], dtype=np.float64)
    i0w, j0w, i1w, j1w, liw = isolines_segments_numpy(zw, lev_w, True)
    old_w = _link(_packed_to_segs(i0w, j0w, i1w, j1w, liw, 0), nx, True)
    m = liw == 0
    new_w = _link_packed(i0w[m], j0w[m], i1w[m], j1w[m], nx, True)
    assert sorted(_canon_polyline(a, b, c) for a, b, c in old_w) == sorted(
        _canon_polyline(a, b, c) for a, b, c in new_w
    )


