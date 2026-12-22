"""Extrema — 8-neighbour H/L with disk uniqueness and separation."""

from __future__ import annotations

import numpy as np
import pytest

from aether import extrema
from aether._field2d import grid_from_field

pytestmark = pytest.mark.h0

# ~3 cells at 1° / 40°N; disk relief vs background is then several contour units.
_SEP_M = 250e3


def _l_field(z: np.ndarray) -> "object":
    import xarray as xr

    ny, nx = z.shape
    lon = -80.0 + 1.0 * np.arange(nx)
    lat = 40.0 + 1.0 * np.arange(ny)
    return xr.DataArray(
        z.astype(np.float64),
        dims=("y", "x"),
        coords={"y": np.arange(ny), "x": np.arange(nx), "lat": ("y", lat), "lon": ("x", lon)},
        attrs={"grtyp": "L"},
        name="PN",
    )


def _periodic_l_field(z: np.ndarray) -> "object":
    import xarray as xr

    ny, nx = z.shape
    dlon = 360.0 / nx
    lon = dlon * np.arange(nx, dtype=np.float64)
    lat = 40.0 + 1.0 * np.arange(ny, dtype=np.float64)
    return xr.DataArray(
        z.astype(np.float64),
        dims=("y", "x"),
        coords={"y": np.arange(ny), "x": np.arange(nx), "lat": ("y", lat), "lon": ("x", lon)},
        attrs={"grtyp": "L"},
        name="PN",
    )


def test_extrema_high_and_low():
    z = np.zeros((24, 24))
    z[8, 8] = 20.0
    z[8, 9] = 19.0
    z[16, 16] = -15.0
    da = _l_field(z)
    out = extrema(da, min_prominence=1.0, min_separation_m=_SEP_M, margin=3)
    kinds = set(int(k) for k in out.kind.values)
    assert 1 in kinds
    assert -1 in kinds
    assert "lon" in out and "prominence" in out


def test_extrema_margin_and_prominence():
    z = np.zeros((20, 20))
    z[1, 10] = 50.0
    z[10, 10] = 8.0
    da = _l_field(z)
    skipped = extrema(da, min_prominence=1.0, min_separation_m=_SEP_M, margin=3)
    js = skipped.j.values
    assert 1 not in set(js.tolist())
    weak = extrema(da, min_prominence=50.0, min_separation_m=_SEP_M, margin=3)
    assert weak.sizes["n"] == 0


def test_extrema_separation_keeps_stronger():
    z = np.zeros((30, 30))
    z[10, 10] = 20.0
    z[10, 12] = 18.0
    da = _l_field(z)
    out = extrema(da, min_prominence=1.0, min_separation_m=1.0e9, margin=3)
    highs = out.kind.values == 1
    assert int(np.count_nonzero(highs)) == 1
    assert float(out.value.values[highs][0]) == pytest.approx(20.0)


def test_extrema_broad_gaussian_low():
    ny, nx = 48, 48
    jj, ii = np.ogrid[:ny, :nx]
    sigma = 8.0
    z = -10.0 * np.exp(-((ii - 24.0) ** 2 + (jj - 24.0) ** 2) / (2.0 * sigma**2))
    da = _l_field(z)
    out = extrema(da, min_prominence=1.0, min_separation_m=1.0e6, margin=3)
    lows = out.kind.values == -1
    assert int(np.count_nonzero(lows)) == 1
    assert int(out.i.values[lows][0]) == 24
    assert int(out.j.values[lows][0]) == 24


def test_extrema_two_cell_spike_suppressed():
    ny, nx = 40, 40
    jj, ii = np.ogrid[:ny, :nx]
    sigma = 3.0
    z = 10.0 * np.exp(-((ii - 16.0) ** 2 + (jj - 16.0) ** 2) / (2.0 * sigma**2))
    z[16, 10] = 4.0
    z[16, 11] = 3.8
    da = _l_field(z)
    out = extrema(da, min_prominence=1.0, min_separation_m=600e3, margin=3)
    highs = out.kind.values == 1
    assert int(np.count_nonzero(highs)) == 1
    assert int(out.i.values[highs][0]) == 16
    assert int(out.j.values[highs][0]) == 16
    assert 10 not in set(int(v) for v in out.i.values[highs])


def test_extrema_dateline_min_periodic():
    ny, nx = 24, 72
    z = np.zeros((ny, nx))
    z[12, 0] = -15.0
    da = _periodic_l_field(z)
    assert grid_from_field(da).lon_periodic()
    out = extrema(da, min_prominence=1.0, min_separation_m=1.0e6, margin=3)
    lows = out.kind.values == -1
    assert int(np.count_nonzero(lows)) == 1
    assert int(out.i.values[lows][0]) == 0
    assert int(out.j.values[lows][0]) == 12


def _pack(ds):
    kind = np.asarray(ds.kind.values)
    order = np.lexsort(
        (
            np.asarray(ds.i.values),
            np.asarray(ds.j.values),
            kind,
        )
    )
    return (
        kind[order],
        np.asarray(ds.i.values)[order],
        np.asarray(ds.j.values)[order],
        np.asarray(ds.value.values)[order],
        np.asarray(ds.prominence.values)[order],
    )


def test_extrema_flags_mojo_numpy_parity():
    from aether import _mojo
    from aether.extrema import flags_numpy

    _mojo._reload()
    if not _mojo.available() or not hasattr(_mojo._load() or object(), "extrema_flags"):
        pytest.skip("Mojo extrema_flags unavailable")
    rng = np.random.default_rng(3)
    z = rng.normal(size=(17, 23))
    z[4, 5] = np.nan
    z[8, 8] = 12.0
    z[8, 9] = 12.0
    hi_n, lo_n = flags_numpy(z)
    hi_m, lo_m = _mojo.extrema_flags(z)
    np.testing.assert_array_equal(hi_n, hi_m.astype(bool))
    np.testing.assert_array_equal(lo_n, lo_m.astype(bool))


def test_extrema_disk_mojo_numpy_parity():
    from aether import _mojo
    from aether.extrema import _row_spacing_m, disk_stats_numpy, flags_numpy

    _mojo._reload()
    if not _mojo.available() or not hasattr(_mojo._load() or object(), "extrema_disk_stats"):
        pytest.skip("Mojo extrema_disk_stats unavailable")
    rng = np.random.default_rng(11)
    z = rng.normal(scale=3.0, size=(20, 24))
    z[6, 7] += 9.0
    z[14, 15] -= 8.0
    da = _l_field(z)
    grid = grid_from_field(da)
    ny, nx = z.shape
    ii, jj = np.meshgrid(
        np.arange(nx, dtype=np.float64),
        np.arange(ny, dtype=np.float64),
        indexing="xy",
    )
    lon2d, lat2d = grid.xy_to_ll(ii, jj)
    lon2d = np.asarray(lon2d, dtype=np.float64).reshape(ny, nx)
    lat2d = np.asarray(lat2d, dtype=np.float64).reshape(ny, nx)
    hi, lo = flags_numpy(z)
    both = hi & lo
    hi = hi & ~both
    lo = lo & ~both
    hj, hi_i = np.nonzero(hi)
    lj, lo_i = np.nonzero(lo)
    cand_i = np.concatenate([hi_i, lo_i]).astype(np.int32)
    cand_j = np.concatenate([hj, lj]).astype(np.int32)
    high = np.concatenate(
        [np.ones(hi_i.size, dtype=np.uint8), np.zeros(lo_i.size, dtype=np.uint8)]
    )
    if cand_i.size == 0:
        pytest.skip("no 8-neighbour seeds")
    di_row, dj_row = _row_spacing_m(lon2d, lat2d, periodic=False)
    u_n, p_n = disk_stats_numpy(
        z, lon2d, lat2d, cand_i, cand_j, high, 400e3, di_row, dj_row, periodic=False
    )
    u_m, p_m = _mojo.extrema_disk_stats(
        z, lon2d, lat2d, cand_i, cand_j, high, di_row, dj_row, 400e3, False
    )
    np.testing.assert_array_equal(u_n, u_m)
    np.testing.assert_allclose(p_n, p_m, rtol=0.0, atol=1e-12)


def test_extrema_mojo_numpy_parity(monkeypatch):
    from aether import _mojo

    _mojo._reload()
    if not _mojo.available() or not hasattr(_mojo._load() or object(), "extrema_disk_stats"):
        pytest.skip("Mojo extrema_disk_stats unavailable")

    rng = np.random.default_rng(7)
    z = rng.normal(scale=4.0, size=(28, 36))
    z[10, 12] -= 12.0
    z[18, 20] += 15.0
    da = _l_field(z)
    wrap = np.zeros((20, 48))
    wrap[10, 0] = -9.0
    wrap[10, 5] = 11.0
    da_w = _periodic_l_field(wrap)
    for field in (da, da_w):
        monkeypatch.setenv("AETHER_EXTREMA_BACKEND", "numpy")
        np_out = extrema(field, min_prominence=1.0, min_separation_m=400e3, margin=2)
        monkeypatch.setenv("AETHER_EXTREMA_BACKEND", "mojo")
        mj_out = extrema(field, min_prominence=1.0, min_separation_m=400e3, margin=2)
        a, b = _pack(np_out), _pack(mj_out)
        assert a[0].tolist() == b[0].tolist()
        assert a[1].tolist() == b[1].tolist()
        assert a[2].tolist() == b[2].tolist()
        np.testing.assert_allclose(a[3], b[3], rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(a[4], b[4], rtol=0.0, atol=1e-12)


def test_extrema_defaults_match_explicit():
    z = np.zeros((24, 24))
    z[8, 8] = 20.0
    z[16, 16] = -15.0
    da = _l_field(z)
    a = _pack(extrema(da, margin=3))
    b = _pack(extrema(da, min_prominence=4.0, min_separation_m=1.0e6, margin=3))
    assert a[0].tolist() == b[0].tolist()
    assert a[1].tolist() == b[1].tolist()
    assert a[2].tolist() == b[2].tolist()
    np.testing.assert_allclose(a[3], b[3], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(a[4], b[4], rtol=0.0, atol=1e-12)


def test_extrema_defaults_cut_noise_vs_400km():
    rng = np.random.default_rng(2)
    ny, nx = 60, 120
    lon = np.linspace(-180.0, 180.0, nx, endpoint=False)
    lat = np.linspace(-60.0, 60.0, ny)
    jj, ii = np.ogrid[:ny, :nx]
    z = np.zeros((ny, nx), dtype=np.float64)
    for jc, ic, amp, sig in (
        (ny // 5, nx // 4, -18.0, 6.0),
        (ny // 2, nx // 2, 12.0, 7.0),
        (3 * ny // 4, 3 * nx // 4, -14.0, 5.0),
        (ny // 3, 3 * nx // 4, 9.0, 4.0),
    ):
        z += amp * np.exp(-((ii - ic) ** 2 + (jj - jc) ** 2) / (2.0 * sig**2))
    z += rng.normal(scale=0.4, size=z.shape)
    import xarray as xr

    da = xr.DataArray(
        z,
        dims=("y", "x"),
        coords={"y": np.arange(ny), "x": np.arange(nx), "lat": ("y", lat), "lon": ("x", lon)},
        attrs={"grtyp": "L"},
        name="PN",
    )
    pepper = extrema(da, min_prominence=1.0, min_separation_m=400e3, margin=2)
    chart = extrema(da, margin=2)
    assert int(chart.sizes["n"]) < int(pepper.sizes["n"])
    assert int(chart.sizes["n"]) <= 40
    bowl = _l_field(
        -10.0
        * np.exp(
            -((np.ogrid[:48, :48][1] - 24.0) ** 2 + (np.ogrid[:48, :48][0] - 24.0) ** 2)
            / (2.0 * 8.0**2)
        )
    )
    one = extrema(bowl, margin=3)
    lows = one.kind.values == -1
    assert int(np.count_nonzero(lows)) == 1
    assert int(one.i.values[lows][0]) == 24
    assert int(one.j.values[lows][0]) == 24


def _plateau_pack(ii, jj, vv):
    ii = np.asarray(ii, dtype=np.int32)
    jj = np.asarray(jj, dtype=np.int32)
    vv = np.asarray(vv, dtype=np.float64)
    order = np.lexsort((ii, jj, vv))
    return ii[order], jj[order], vv[order]


def test_extrema_plateau_centroids_match_ndimage_stats():
    from scipy import ndimage

    from aether.extrema import _LABEL4, _plateau_centroids, _plateau_centroids_dfs

    z = np.zeros((10, 12), dtype=np.float64)
    seed = np.zeros((10, 12), dtype=bool)
    z[1, 1] = 9.0
    seed[1, 1] = True
    z[4:6, 4:6] = 3.0
    seed[4:6, 4:6] = True
    z[7, 2] = 5.0
    z[7, 3] = 5.0
    z[7, 4] = 8.0
    seed[7, 2:5] = True
    got = _plateau_pack(*_plateau_centroids(z, seed))

    labels, nlab = ndimage.label(seed, structure=_LABEL4)
    ys, xs = np.indices(z.shape, dtype=np.float64)
    idx = np.arange(1, nlab + 1)
    zmin = np.asarray(ndimage.minimum(z, labels, idx))
    zmax = np.asarray(ndimage.maximum(z, labels, idx))
    jc = np.rint(np.asarray(ndimage.mean(ys, labels, idx))).astype(np.int64)
    ic = np.rint(np.asarray(ndimage.mean(xs, labels, idx))).astype(np.int64)
    np.clip(jc, 0, z.shape[0] - 1, out=jc)
    np.clip(ic, 0, z.shape[1] - 1, out=ic)
    homo = zmin == zmax
    is_all, js_all, vals = [], [], []
    if np.any(homo):
        is_all.append(ic[homo].astype(np.int32))
        js_all.append(jc[homo].astype(np.int32))
        vals.append(z[jc[homo], ic[homo]].astype(np.float64))
    for lab in idx[~homo].tolist():
        ii, jj, vv = _plateau_centroids_dfs(z, labels == lab)
        if ii.size:
            is_all.append(ii)
            js_all.append(jj)
            vals.append(vv)
    ref = _plateau_pack(
        np.concatenate(is_all),
        np.concatenate(js_all),
        np.concatenate(vals),
    )
    np.testing.assert_array_equal(got[0], ref[0])
    np.testing.assert_array_equal(got[1], ref[1])
    np.testing.assert_allclose(got[2], ref[2], rtol=0.0, atol=1e-12)


