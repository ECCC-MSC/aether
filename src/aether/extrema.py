"""Chart-style highs and lows on a 2-D native-grid slice."""

from __future__ import annotations

import logging
import os
from typing import Optional

import numpy as np
import xarray as xr
from scipy import ndimage

from aether._field2d import (
    EARTH_RADIUS_M,
    field_yx,
    finite_mask,
    grid_from_field,
    haversine_m,
    horizontal_dims,
    lonlat_to_xyz,
)
from aether.errors import GridError

_NEI8 = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)
_NEI4 = ((-1, 0), (1, 0), (0, -1), (0, 1))
_LABEL4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)
_DEFAULT_PROMINENCE = 4.0
_DEFAULT_SEPARATION_M = 1.0e6

logger = logging.getLogger(__name__)


def _empty() -> xr.Dataset:
    z64 = np.zeros(0, dtype=np.float64)
    return xr.Dataset(
        {
            "kind": ("n", np.zeros(0, dtype=np.int8)),
            "i": ("n", np.zeros(0, dtype=np.int32)),
            "j": ("n", np.zeros(0, dtype=np.int32)),
            "lon": ("n", z64.copy()),
            "lat": ("n", z64.copy()),
            "value": ("n", z64.copy()),
            "prominence": ("n", z64.copy()),
        }
    )


def _local_extreme(
    z: np.ndarray, ok: np.ndarray, *, high: bool, periodic: bool = False
) -> np.ndarray:
    """Strict 8-neighbour extrema.

    aether-spec ``d_p2_tie`` / ``d_p2_boundary``: a tie is not a high, and a
    cell missing any of the 8 finite neighbours is not an extremum. On a
    non-periodic grid that drops the border. A periodic longitude wraps ``i``
    so a dateline column can still qualify (``test_extrema_dateline_min_periodic``).
    """
    ny, nx = z.shape
    flag = np.zeros((ny, nx), dtype=bool)
    if ny < 3 or nx < 1:
        return flag
    if not periodic:
        if nx < 3:
            return flag
        centre = z[1:-1, 1:-1]
        good = ok[1:-1, 1:-1].copy()
        strict = np.ones(centre.shape, dtype=bool)
        for dj, di in _NEI8:
            nb = z[1 + dj : ny - 1 + dj, 1 + di : nx - 1 + di]
            good &= np.isfinite(nb)
            if high:
                strict &= centre > nb
            else:
                strict &= centre < nb
        flag[1:-1, 1:-1] = good & strict
        return flag
    zp = np.pad(z, ((0, 0), (1, 1)), mode="wrap")
    centre = z[1:-1, :]
    good = ok[1:-1, :] & np.isfinite(centre)
    strict = np.ones(centre.shape, dtype=bool)
    for dj, di in _NEI8:
        nb = zp[1 + dj : ny - 1 + dj, 1 + di : nx + 1 + di]
        good &= np.isfinite(nb)
        if high:
            strict &= centre > nb
        else:
            strict &= centre < nb
    flag[1:-1, :] = good & strict
    return flag


def _plateau_centroids_dfs(
    z: np.ndarray, seed: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """4-connected equal-value blobs → rounded mean (i, j) and value."""
    ny, nx = z.shape
    visited = np.zeros((ny, nx), dtype=bool)
    js_all, is_all, vals = [], [], []
    js, iis = np.nonzero(seed)
    for j0, i0 in zip(js.tolist(), iis.tolist()):
        if visited[j0, i0]:
            continue
        target = z[j0, i0]
        stack = [(j0, i0)]
        visited[j0, i0] = True
        blob_j = [j0]
        blob_i = [i0]
        while stack:
            j, i = stack.pop()
            for dj, di in _NEI4:
                jj, ii = j + dj, i + di
                if jj < 0 or jj >= ny or ii < 0 or ii >= nx:
                    continue
                if visited[jj, ii] or not seed[jj, ii]:
                    continue
                if z[jj, ii] != target:
                    continue
                visited[jj, ii] = True
                stack.append((jj, ii))
                blob_j.append(jj)
                blob_i.append(ii)
        jc = int(np.rint(np.mean(blob_j)))
        ic = int(np.rint(np.mean(blob_i)))
        jc = min(max(jc, 0), ny - 1)
        ic = min(max(ic, 0), nx - 1)
        js_all.append(jc)
        is_all.append(ic)
        vals.append(float(z[jc, ic]))
    return (
        np.asarray(is_all, dtype=np.int32),
        np.asarray(js_all, dtype=np.int32),
        np.asarray(vals, dtype=np.float64),
    )


def _plateau_centroids(
    z: np.ndarray, seed: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """4-connected seed blobs → rounded mean (i, j); mixed-value blobs use DFS."""
    ny, nx = z.shape
    if not np.any(seed):
        return (
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.float64),
        )
    labels, nlab = ndimage.label(seed, structure=_LABEL4)
    if nlab == 0:
        return (
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.float64),
        )
    jj, ii = np.nonzero(labels)
    lab = labels[jj, ii]
    nslot = nlab + 1
    counts = np.bincount(lab, minlength=nslot)
    sum_j = np.bincount(lab, jj.astype(np.float64), minlength=nslot)
    sum_i = np.bincount(lab, ii.astype(np.float64), minlength=nslot)
    zv = z[jj, ii]
    zmin = np.full(nslot, np.inf, dtype=np.float64)
    zmax = np.full(nslot, -np.inf, dtype=np.float64)
    np.minimum.at(zmin, lab, zv)
    np.maximum.at(zmax, lab, zv)
    cnt = np.maximum(counts[1:], 1)
    jc = np.rint(sum_j[1:] / cnt).astype(np.int64)
    ic = np.rint(sum_i[1:] / cnt).astype(np.int64)
    np.clip(jc, 0, ny - 1, out=jc)
    np.clip(ic, 0, nx - 1, out=ic)
    idx = np.arange(1, nlab + 1)
    homo = zmin[1:] == zmax[1:]
    is_all: list[np.ndarray] = []
    js_all: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    if np.any(homo):
        ic_h = ic[homo].astype(np.int32)
        jc_h = jc[homo].astype(np.int32)
        is_all.append(ic_h)
        js_all.append(jc_h)
        vals.append(z[jc_h, ic_h].astype(np.float64))
    mixed = idx[~homo]
    for lab in mixed.tolist():
        ii, jj, vv = _plateau_centroids_dfs(z, labels == lab)
        if ii.size:
            is_all.append(ii)
            js_all.append(jj)
            vals.append(vv)
    if not is_all:
        return (
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.float64),
        )
    return (
        np.concatenate(is_all).astype(np.int32, copy=False),
        np.concatenate(js_all).astype(np.int32, copy=False),
        np.concatenate(vals).astype(np.float64, copy=False),
    )


def _row_spacing_m(
    lon: np.ndarray, lat: np.ndarray, *, periodic: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Per-row cell spacing (metres) at column ``nx // 2``."""
    ny, nx = lon.shape
    i0 = nx // 2
    i1 = (i0 + 1) % nx if periodic and nx > 1 else min(i0 + 1, nx - 1)
    di = haversine_m(lon[:, i0], lat[:, i0], lon[:, i1], lat[:, i1])
    j = np.arange(ny)
    j1 = np.minimum(j + 1, ny - 1)
    dj = haversine_m(lon[j, i0], lat[j, i0], lon[j1, i0], lat[j1, i0])
    return (
        np.maximum(np.ravel(di).astype(np.float64), 1.0),
        np.maximum(np.ravel(dj).astype(np.float64), 1.0),
    )


def _unit_xyz(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    xyz = lonlat_to_xyz(lon, lat)
    nrm = np.linalg.norm(xyz, axis=-1, keepdims=True)
    return xyz / np.maximum(nrm, 1e-15)


def _disk_stats_one(
    z: np.ndarray,
    xyz: np.ndarray,
    i: int,
    j: int,
    *,
    high: bool,
    radius_m: float,
    di_row: np.ndarray,
    dj_row: np.ndarray,
    periodic: bool,
    cos_r: float,
) -> tuple[np.uint8, float]:
    """Stream uniqueness + prominence over a geodesic window (NumPy reference)."""
    ny, nx = z.shape
    c = z[j, i]
    if not np.isfinite(c):
        return np.uint8(0), 0.0
    di_m = max(float(di_row[j]), 1.0)
    dj_m = max(float(dj_row[j]), 1.0)
    r = float(radius_m)
    ni = int(np.ceil(r / di_m)) + 1
    nj = int(np.ceil(r / dj_m)) + 1
    ni = min(ni, nx if periodic else max(nx - 1, 0))
    nj = min(nj, max(ny - 1, 0))
    j0 = max(0, j - nj)
    j1 = min(ny, j + nj + 1)
    if periodic:
        cols = np.arange(i - ni, i + ni + 1) % nx
        sl = z[j0:j1][:, cols]
        xyzw = xyz[j0:j1][:, cols]
        ci = int(ni)
    else:
        i0 = max(0, i - ni)
        i1 = min(nx, i + ni + 1)
        sl = z[j0:j1, i0:i1]
        xyzw = xyz[j0:j1, i0:i1]
        ci = i - i0
    cj = j - j0
    xc = xyz[j, i]
    dots = xyzw[..., 0] * xc[0] + xyzw[..., 1] * xc[1] + xyzw[..., 2] * xc[2]
    finite = np.isfinite(sl)
    in_disk = finite & (dots >= cos_r)
    if 0 <= cj < sl.shape[0] and 0 <= ci < sl.shape[1] and finite[cj, ci]:
        in_disk[cj, ci] = True
    if not np.any(in_disk):
        return np.uint8(0), 0.0
    vals = sl[in_disk]
    if high:
        unique = not np.any(vals > c)
        prominence = float(c - np.min(vals))
    else:
        unique = not np.any(vals < c)
        prominence = float(np.max(vals) - c)
    return np.uint8(1 if unique else 0), prominence


def disk_stats_numpy(
    z: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    cand_i: np.ndarray,
    cand_j: np.ndarray,
    high: np.ndarray,
    radius_m: float,
    di_row: np.ndarray,
    dj_row: np.ndarray,
    *,
    periodic: bool,
    earth_m: float = EARTH_RADIUS_M,
) -> tuple[np.ndarray, np.ndarray]:
    """NumPy reference: uniqueness + disk relief for each candidate."""
    n = int(np.asarray(cand_i).size)
    unique = np.zeros(n, dtype=np.uint8)
    prom = np.zeros(n, dtype=np.float64)
    if n == 0:
        return unique, prom
    r = float(radius_m)
    earth = float(earth_m)
    cand_i = np.asarray(cand_i, dtype=np.int32).reshape(-1)
    cand_j = np.asarray(cand_j, dtype=np.int32).reshape(-1)
    high_u = np.asarray(high, dtype=np.uint8).reshape(-1)
    if r <= 0.0:
        unique[:] = 1
        return unique, prom
    alpha = r / max(earth, 1e-15)
    glob = alpha >= np.pi
    if glob:
        finite = np.isfinite(z)
        if not np.any(finite):
            return unique, prom
        zf = z[finite]
        for k in range(n):
            i = int(cand_i[k])
            j = int(cand_j[k])
            c = float(z[j, i])
            if not np.isfinite(c):
                continue
            if high_u[k]:
                unique[k] = np.uint8(0 if np.any(zf > c) else 1)
                promin = float(c - np.min(zf))
            else:
                unique[k] = np.uint8(0 if np.any(zf < c) else 1)
                promin = float(np.max(zf) - c)
            prom[k] = promin
        return unique, prom
    xyz = _unit_xyz(lon, lat)
    cos_r = float(np.cos(min(alpha, np.pi)))
    for k in range(n):
        unique[k], prom[k] = _disk_stats_one(
            z,
            xyz,
            int(cand_i[k]),
            int(cand_j[k]),
            high=bool(high_u[k]),
            radius_m=r,
            di_row=di_row,
            dj_row=dj_row,
            periodic=periodic,
            cos_r=cos_r,
        )
    return unique, prom


def _extrema_backend() -> str:
    choice = os.environ.get("AETHER_EXTREMA_BACKEND", "mojo").strip().lower()
    if choice in {"numpy", "mojo"}:
        return choice
    if choice in {"", "auto"}:
        return "mojo"
    logger.debug("Unknown AETHER_EXTREMA_BACKEND=%r; using NumPy", choice)
    return "numpy"


def flags_numpy(
    z: np.ndarray, *, periodic: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """NumPy 8-neighbour H/L (True where a finite cell is a local max/min)."""
    ok = np.isfinite(z)
    return (
        _local_extreme(z, ok, high=True, periodic=periodic),
        _local_extreme(z, ok, high=False, periodic=periodic),
    )


def _flags_batch(z: np.ndarray, *, periodic: bool = False) -> tuple[np.ndarray, np.ndarray]:
    # The Mojo flag kernel is the non-periodic interior rule (d_p2_*).
    # Periodic longitude uses the NumPy wrap so a dateline column can qualify.
    if periodic:
        return flags_numpy(z, periodic=True)
    want = _extrema_backend()
    if want == "mojo":
        try:
            from aether import _mojo

            mod = _mojo._load() if _mojo.available() else None
            if mod is not None and hasattr(mod, "extrema_flags"):
                hi_u, lo_u = _mojo.extrema_flags(z)
                return hi_u.astype(bool), lo_u.astype(bool)
            logger.debug("AETHER_EXTREMA_BACKEND=mojo but flags kernel unavailable; NumPy")
        except Exception as exc:  # noqa: BLE001 — fall back to NumPy
            logger.debug("Mojo extrema_flags failed (%s); using NumPy", exc)
    return flags_numpy(z)


def _disk_stats_batch(
    z: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    cand_i: np.ndarray,
    cand_j: np.ndarray,
    high: np.ndarray,
    radius_m: float,
    di_row: np.ndarray,
    dj_row: np.ndarray,
    *,
    periodic: bool,
) -> tuple[np.ndarray, np.ndarray]:
    want = _extrema_backend()
    n = int(np.asarray(cand_i).size)
    if n == 0:
        return np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.float64)
    if want == "mojo":
        try:
            from aether import _mojo

            mod = _mojo._load() if _mojo.available() else None
            if mod is not None and hasattr(mod, "extrema_disk_stats"):
                return _mojo.extrema_disk_stats(
                    z,
                    lon,
                    lat,
                    cand_i,
                    cand_j,
                    high,
                    di_row,
                    dj_row,
                    float(radius_m),
                    bool(periodic),
                    earth_m=EARTH_RADIUS_M,
                )
            logger.debug("AETHER_EXTREMA_BACKEND=mojo but kernel unavailable; NumPy")
        except Exception as exc:  # noqa: BLE001 — fall back to NumPy
            logger.debug("Mojo extrema_disk_stats failed (%s); using NumPy", exc)
    return disk_stats_numpy(
        z,
        lon,
        lat,
        cand_i,
        cand_j,
        high,
        radius_m,
        di_row,
        dj_row,
        periodic=periodic,
        earth_m=EARTH_RADIUS_M,
    )


def _seed_bin_keys(
    lon: np.ndarray, lat: np.ndarray, radius_m: float, earth_m: float = EARTH_RADIUS_M
) -> np.ndarray:
    """Equal-angle bin ids of size ``radius_m / earth`` (lon wraps)."""
    ddeg = float(np.degrees(float(radius_m) / max(float(earth_m), 1e-15)))
    ddeg = max(ddeg, 1e-6)
    nlon = max(int(np.ceil(360.0 / ddeg)), 1)
    nlat = max(int(np.ceil(180.0 / ddeg)), 1)
    lon_n = np.mod(np.asarray(lon, dtype=np.float64), 360.0)
    lat_n = np.clip(np.asarray(lat, dtype=np.float64), -90.0, 90.0)
    ilon = np.minimum((lon_n * (nlon / 360.0)).astype(np.int64), nlon - 1)
    ilat = np.minimum(((lat_n + 90.0) * (nlat / 180.0)).astype(np.int64), nlat - 1)
    return ilat * np.int64(nlon) + ilon


def _bin_prethin(
    cand_i: np.ndarray,
    cand_j: np.ndarray,
    cand_val: np.ndarray,
    cand_high: np.ndarray,
    lon2d: np.ndarray,
    lat2d: np.ndarray,
    radius_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Keep the strongest high and strongest low per equal-angle bin of ``radius_m``."""
    n = int(cand_i.size)
    if n == 0 or float(radius_m) <= 0.0:
        return cand_i, cand_j, cand_val, cand_high
    lon_p = lon2d[cand_j, cand_i]
    lat_p = lat2d[cand_j, cand_i]
    keys = _seed_bin_keys(lon_p, lat_p, radius_m)
    keep: list[int] = []
    hi = cand_high != 0
    lo = ~hi
    for mask, stronger in ((hi, True), (lo, False)):
        if not np.any(mask):
            continue
        idx = np.nonzero(mask)[0]
        order = np.argsort(-cand_val[idx] if stronger else cand_val[idx], kind="stable")
        seen: set[int] = set()
        for k in idx[order].tolist():
            key = int(keys[k])
            if key in seen:
                continue
            seen.add(key)
            keep.append(int(k))
    if not keep:
        z0 = np.zeros(0, dtype=np.int32)
        return z0, z0.copy(), np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.uint8)
    sel = np.asarray(keep, dtype=np.int64)
    return cand_i[sel], cand_j[sel], cand_val[sel], cand_high[sel]


def extrema(
    da: xr.DataArray,
    *,
    min_prominence: Optional[float] = None,
    min_separation_m: Optional[float] = None,
    margin: int = 3,
    x_dim: Optional[str] = None,
    y_dim: Optional[str] = None,
) -> xr.Dataset:
    """8-neighbour highs/lows unique in a geodesic disk of ``min_separation_m``.

    Defaults (when omitted) are chart-scale: ``min_prominence=4`` and
    ``min_separation_m=1e6`` (1000 km). Explicit kwargs still win. Seeds are
    binned at that radius before the disk scan; uniqueness and same-kind NMS
    are unchanged.
    """
    if not isinstance(da, xr.DataArray):
        raise GridError("extrema expects a DataArray")
    if min_prominence is None:
        min_prominence = _DEFAULT_PROMINENCE
    if min_separation_m is None:
        min_separation_m = _DEFAULT_SEPARATION_M
    x_dim, y_dim = horizontal_dims(da, x_dim, y_dim)
    z = field_yx(da, x_dim, y_dim)
    ny, nx = int(z.shape[0]), int(z.shape[1])
    if ny < 2 or nx < 2:
        return _empty()
    ok = finite_mask(z)
    zc = np.where(ok, z, np.nan)
    periodic = False
    try:
        periodic = bool(grid_from_field(da).lon_periodic())
    except GridError:
        periodic = False
    hi, lo = _flags_batch(zc, periodic=periodic)
    both = hi & lo
    hi = hi & ~both
    lo = lo & ~both
    hi_i, hi_j, hi_v = _plateau_centroids(zc, hi)
    lo_i, lo_j, lo_v = _plateau_centroids(zc, lo)

    margin = max(0, int(margin))
    grid = grid_from_field(da)
    periodic = bool(grid.lon_periodic())
    lon2d = np.asarray(grid.lon, dtype=np.float64)
    lat2d = np.asarray(grid.lat, dtype=np.float64)
    if lon2d.shape != (ny, nx) or lat2d.shape != (ny, nx):
        ii, jj = np.meshgrid(
            np.arange(nx, dtype=np.float64),
            np.arange(ny, dtype=np.float64),
            indexing="xy",
        )
        lon_a, lat_a = grid.xy_to_ll(ii, jj)
        lon2d = np.asarray(lon_a, dtype=np.float64).reshape(ny, nx)
        lat2d = np.asarray(lat_a, dtype=np.float64).reshape(ny, nx)
    radius = float(min_separation_m)
    di_row, dj_row = _row_spacing_m(lon2d, lat2d, periodic=periodic)

    cand_i: list[int] = []
    cand_j: list[int] = []
    cand_val: list[float] = []
    cand_high: list[int] = []
    for _kind, ii, jj, vv, high in (
        (1, hi_i, hi_j, hi_v, 1),
        (-1, lo_i, lo_j, lo_v, 0),
    ):
        for i, j, val in zip(ii.tolist(), jj.tolist(), vv.tolist()):
            if j < margin or j >= ny - margin:
                continue
            if not periodic and (i < margin or i >= nx - margin):
                continue
            if not np.isfinite(zc[j, i]):
                continue
            cand_i.append(int(i))
            cand_j.append(int(j))
            cand_val.append(float(val))
            cand_high.append(int(high))

    if not cand_i:
        return _empty()
    ci = np.asarray(cand_i, dtype=np.int32)
    cj = np.asarray(cand_j, dtype=np.int32)
    cv = np.asarray(cand_val, dtype=np.float64)
    ch = np.asarray(cand_high, dtype=np.uint8)
    ci, cj, cv, ch = _bin_prethin(ci, cj, cv, ch, lon2d, lat2d, radius)
    if ci.size == 0:
        return _empty()
    uniq, prom_a = _disk_stats_batch(
        zc,
        lon2d,
        lat2d,
        ci,
        cj,
        ch,
        radius,
        di_row,
        dj_row,
        periodic=periodic,
    )
    thr = float(min_prominence)
    rows: list[tuple[int, int, int, float, float]] = []
    for k in range(ci.size):
        if uniq[k] == 0 or float(prom_a[k]) < thr:
            continue
        rows.append((int(ch[k]) * 2 - 1, int(ci[k]), int(cj[k]), float(cv[k]), float(prom_a[k])))

    if not rows:
        return _empty()
    rows.sort(key=lambda r: -r[4])
    kept: list[tuple[int, int, int, float, float, float, float]] = []
    kept_kind: list[int] = []
    kept_lon: list[float] = []
    kept_lat: list[float] = []
    sep = float(min_separation_m)
    for kind, i, j, val, prom in rows:
        lon_p = float(lon2d[j, i])
        lat_p = float(lat2d[j, i])
        if kept and sep > 0.0:
            same = [k for k, kk in enumerate(kept_kind) if kk == kind]
            if same:
                d = haversine_m(
                    np.full(len(same), lon_p),
                    np.full(len(same), lat_p),
                    np.asarray(kept_lon)[same],
                    np.asarray(kept_lat)[same],
                )
                if float(np.min(d)) < sep:
                    continue
        kept.append((kind, i, j, val, prom, lon_p, lat_p))
        kept_kind.append(kind)
        kept_lon.append(lon_p)
        kept_lat.append(lat_p)

    kind = np.array([r[0] for r in kept], dtype=np.int8)
    i_out = np.array([r[1] for r in kept], dtype=np.int32)
    j_out = np.array([r[2] for r in kept], dtype=np.int32)
    val = np.array([r[3] for r in kept], dtype=np.float64)
    prom = np.array([r[4] for r in kept], dtype=np.float64)
    lon = np.array([r[5] for r in kept], dtype=np.float64)
    lat = np.array([r[6] for r in kept], dtype=np.float64)
    return xr.Dataset(
        {
            "kind": ("n", kind),
            "i": ("n", i_out),
            "j": ("n", j_out),
            "lon": ("n", lon),
            "lat": ("n", lat),
            "value": ("n", val),
            "prominence": ("n", prom),
        }
    )
