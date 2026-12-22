"""Shared lon/lat extract and index-mapping helpers for grid handlers."""

from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, Optional, Tuple

import numpy as np
import xarray as xr

from aether.constants import (
    KD_FAR_PERCENTILE,
    KD_FAR_SPACING_FACTOR,
    KD_TIE_ABS_EPS,
    KD_TIE_K,
    KD_TIE_REL_EPS,
    LON_SPAN_GLOBAL_DEG,
)
from aether.errors import GridError
from aether.rpn_grids import wrap_longitude

# Override for ``kd_far_gate()`` (Regridder / build_weights ``far_gate=``).
_KD_FAR_GATE_OVERRIDE: ContextVar[Optional[bool]] = ContextVar(
    "aether_kd_far_gate_override", default=None
)


def lon_seam_repeated(lon: np.ndarray) -> bool:
    """True when first and last longitude columns are the same geographic seam."""
    lon_a = np.asarray(lon, dtype=np.float64)
    if lon_a.ndim != 2 or lon_a.shape[1] < 2:
        return False
    dlon = abs(
        ((float(lon_a[0, -1]) - float(lon_a[0, 0]) + 180.0) % 360.0) - 180.0
    )
    return dlon < 1.0e-4


def kd_workers() -> int:
    """Thread count for ``cKDTree`` queries.

    ``AETHER_KD_WORKERS`` caps nested parallelism; worker processes set it to 1
    so N processes x M KD threads cannot oversubscribe the machine. Unset means
    ``-1`` (all cores), which is right for a single-process run.
    """
    raw = os.environ.get("AETHER_KD_WORKERS", "").strip()
    if not raw:
        return -1
    try:
        value = int(raw)
    except ValueError:
        return -1
    return 1 if value == 0 else value


def kd_far_gate() -> bool:
    """Whether curvilinear KD rejects far queries (NaN indices).

    Default **on** (footprint-safe: dests farther than ~1 source cell spacing
    get NaN so stencil/extrap leave them undef). Opt out for xESMF-style
    ``nearest_s2d`` full-domain coverage via ``AETHER_KD_FAR_GATE=0``,
    :func:`override_kd_far_gate`, or ``Regridder(..., far_gate=False)``.
    """
    override = _KD_FAR_GATE_OVERRIDE.get()
    if override is not None:
        return bool(override)
    raw = os.environ.get("AETHER_KD_FAR_GATE", "1").strip().lower()
    if not raw:
        return True
    return raw not in {"0", "false", "off", "no"}


@contextmanager
def override_kd_far_gate(enabled: bool) -> Iterator[None]:
    """Temporarily force the curvilinear KD far-gate on or off."""
    token = _KD_FAR_GATE_OVERRIDE.set(bool(enabled))
    try:
        yield
    finally:
        _KD_FAR_GATE_OVERRIDE.reset(token)


_LON_ALIASES = ("lon", "longitude", "nav_lon")
_LAT_ALIASES = ("lat", "latitude", "nav_lat")


def _as_f64_contig(values: np.ndarray) -> np.ndarray:
    """C-contiguous float64 view when possible (no copy)."""
    arr = np.asarray(values)
    if arr.dtype == np.float64 and arr.flags["C_CONTIGUOUS"]:
        return arr
    return np.ascontiguousarray(arr, dtype=np.float64)


def _pick_coord(
    ds: xr.Dataset,
    *,
    name: Optional[str],
    aliases: Tuple[str, ...],
    cf_key: str,
) -> np.ndarray:
    """Resolve a lon/lat array from an explicit name, common aliases, or CF."""
    if name is not None:
        if name not in ds.coords and name not in ds:
            raise GridError(f"dataset has no coordinate/variable {name!r}")
        return _as_f64_contig(ds[name].values)
    for alias in aliases:
        if alias in ds.coords or alias in ds:
            return _as_f64_contig(ds[alias].values)
    try:
        return _as_f64_contig(ds.cf[cf_key].values)
    except Exception as exc:
        raise GridError("dataset must include lon/lat coordinates") from exc


def extract_lon_lat(
    ds: xr.Dataset,
    *,
    lon_name: Optional[str] = None,
    lat_name: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    lon = _pick_coord(ds, name=lon_name, aliases=_LON_ALIASES, cf_key="longitude")
    lat = _pick_coord(ds, name=lat_name, aliases=_LAT_ALIASES, cf_key="latitude")

    x_axis = y_axis = None
    if lon.ndim == 1 and lat.ndim == 1:
        x_axis = monotonic_lon_axis(lon)
        y_axis = np.asarray(lat, dtype=np.float64).reshape(-1)
        lon, lat = np.meshgrid(wrap_longitude(x_axis), y_axis, indexing="xy")
        return lon, lat, x_axis, y_axis

    if lon.shape != lat.shape:
        if lon.T.shape == lat.shape:
            lon = lon.T
        elif lat.T.shape == lon.shape:
            lat = lat.T
    if lon.shape != lat.shape:
        raise GridError(f"lon/lat shape mismatch: {lon.shape} vs {lat.shape}")
    return wrap_longitude(lon), lat, None, None


def monotonic_lon_axis(lon1d: np.ndarray) -> np.ndarray:
    """Return a monotonic lon axis in a 360° window (prefer 0…360 if needed)."""
    lon1d = np.asarray(lon1d, dtype=np.float64).reshape(-1)
    if lon1d.size < 2:
        return lon1d.copy()
    d = np.diff(lon1d)
    neg_jumps = np.where(d < -180.0)[0]
    if neg_jumps.size == 1:
        out = lon1d.copy()
        out[neg_jumps[0] + 1 :] += 360.0
        return out
    pos_jumps = np.where(d > 180.0)[0]
    if pos_jumps.size == 1:
        out = lon1d.copy()
        out[: pos_jumps[0] + 1] += 360.0
        return out
    return lon1d.copy()


def looks_rectilinear(lon: np.ndarray, lat: np.ndarray, atol: float = 1e-5) -> bool:
    if lon.ndim != 2:
        return False
    return bool(
        np.allclose(lon, lon[0:1, :], equal_nan=True, atol=atol)
        and np.allclose(lat, lat[:, 0:1], equal_nan=True, atol=atol)
    )


def _interp_index_extrap(query: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Fractional axis index with linear extrapolation outside the span.

    Regional ``ll_to_xy`` must return finite OOB indices (negative / ``> n-1``)
    so stencil ``extrap=nearest`` can ``rint``-clip onto the edge. ``UNDEF``
    still skips via the inside-box test, not via NaN locates.
    """
    xa = np.asarray(axis, dtype=np.float64).reshape(-1)
    q = np.asarray(query, dtype=np.float64)
    n = int(xa.size)
    if n == 0:
        return np.full(q.shape, np.nan, dtype=np.float64)
    idx = np.arange(n, dtype=np.float64)
    order = np.argsort(xa)
    xs = xa[order]
    ia = idx[order]
    out = np.interp(q, xs, ia, left=np.nan, right=np.nan)
    if n == 1:
        return np.where(np.isfinite(q), ia[0], out)
    left = np.isfinite(q) & (q < xs[0])
    right = np.isfinite(q) & (q > xs[-1])
    d0 = xs[1] - xs[0]
    d1 = xs[-1] - xs[-2]
    if d0 != 0.0:
        out = np.where(left, ia[0] + (q - xs[0]) / d0 * (ia[1] - ia[0]), out)
    else:
        out = np.where(left, ia[0], out)
    if d1 != 0.0:
        out = np.where(right, ia[-2] + (q - xs[-2]) / d1 * (ia[-1] - ia[-2]), out)
    else:
        out = np.where(right, ia[-1], out)
    return out


def rectilinear_ll_to_xy(
    lon: np.ndarray,
    lat: np.ndarray,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    *,
    periodic: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map lon/lat → fractional indices on rectilinear axes.

    Lon axes may be stored as ``0…360`` (CMC rlon) while queries use
    ``[-180, 180)``. We never wrap a monotonic axis in place (that creates a
    dateline jump and breaks ``np.interp``); instead we shift the *query* into
    the axis's own 360° window.
    """
    x_axis = np.asarray(x_axis, dtype=np.float64).reshape(-1)
    y_axis = np.asarray(y_axis, dtype=np.float64).reshape(-1)
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)

    span = float(np.nanmax(x_axis) - np.nanmin(x_axis)) if x_axis.size else 0.0
    dx = np.diff(x_axis)
    monotonic = bool(x_axis.size < 2 or np.all(dx >= -1e-9) or np.all(dx <= 1e-9))
    lon_periodic = periodic or span > LON_SPAN_GLOBAL_DEG

    if lon_periodic and monotonic:
        x0 = float(x_axis[0])
        n = int(x_axis.size)
        lon_q = np.mod(lon - x0, 360.0) + x0
        if n == 0:
            x = np.full(lon.shape, np.nan, dtype=np.float64)
        elif x_axis.size >= 2 and x_axis[-1] < x_axis[0]:
            order = np.argsort(x_axis)
            x = np.interp(
                lon_q,
                x_axis[order],
                np.arange(n, dtype=np.float64)[order],
            )
        else:
            x_ext = np.concatenate([x_axis, [x0 + 360.0]])
            idx_ext = np.arange(n + 1, dtype=np.float64)
            x = np.interp(lon_q, x_ext, idx_ext)
            x = np.where(np.isclose(x, float(n)) | (x >= n), 0.0, x)
    elif lon_periodic and not monotonic:
        n = int(x_axis.size)
        xa_u = np.rad2deg(np.unwrap(np.deg2rad(x_axis)))
        xa0 = float(xa_u[0])
        delta = np.mod(wrap_longitude(lon) - wrap_longitude(x_axis[0]), 360.0)
        lon_q = xa0 + delta
        xa_ext = np.concatenate([xa_u, [xa0 + 360.0]])
        idx_ext = np.arange(n + 1, dtype=np.float64)
        x = np.interp(lon_q, xa_ext, idx_ext)
        x = np.where(np.isclose(x, float(n)) | (x >= n), 0.0, x)
    else:
        # Regional: shift query by ±360 into the axis branch (CMC rlon 179…213
        # vs ll→rot in (−180,180]), then linearly extrapolate outside the span
        # (finite OOB indices; stencil UNDEF skips via the inside-box test).
        xmin = float(np.nanmin(x_axis))
        xmax = float(np.nanmax(x_axis))
        mid = 0.5 * (xmin + xmax)
        lon_q = lon - 360.0 * np.round((lon - mid) / 360.0)
        x = _interp_index_extrap(lon_q, x_axis)

    y = _interp_index_extrap(lat, y_axis)
    if y_axis.size:
        y = np.where(
            np.isfinite(lat) & np.isclose(lat, y_axis[0], atol=1e-6, equal_nan=False),
            0.0,
            y,
        )
        y = np.where(
            np.isfinite(lat) & np.isclose(lat, y_axis[-1], atol=1e-6, equal_nan=False),
            float(y_axis.size - 1),
            y,
        )
    return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)


def _lonlat_to_xyz(lo: np.ndarray, la: np.ndarray) -> np.ndarray:
    lo_r = np.deg2rad(np.asarray(lo, dtype=np.float64))
    la_r = np.deg2rad(np.asarray(la, dtype=np.float64))
    cl = np.cos(la_r)
    return np.column_stack([cl * np.cos(lo_r), cl * np.sin(lo_r), np.sin(la_r)])


def build_curvilinear_kdtree(
    lon_grid: np.ndarray, lat_grid: np.ndarray
):
    """Build a unit-sphere ``cKDTree`` for curvilinear nearest ``ll_to_xy``."""
    from scipy.spatial import cKDTree

    gxyz = _lonlat_to_xyz(lon_grid.ravel(), lat_grid.ravel())
    if int(gxyz.shape[0]) < 1:
        raise GridError("empty curvilinear mesh for nearest ll_to_xy")
    return cKDTree(gxyz), gxyz


def curvilinear_nearest_xy(
    lon_grid: np.ndarray,
    lat_grid: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    *,
    far_gate: Optional[bool] = None,
    tree=None,
    gxyz: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Nearest grid index; far queries return NaN when the far-gate is on.

    With ``far_gate`` True (default via :func:`kd_far_gate`), queries farther
    than ~1 source cell spacing get NaN indices. Pass ``far_gate=False`` (or
    disable via env / context) for xESMF ``nearest_s2d``-style full coverage.

    Equidistant donors (chord within :data:`KD_TIE_ABS_EPS` /
    :data:`KD_TIE_REL_EPS`) resolve to the **minimum flat source index**
    (raveled ``lon_grid``), matching the preferred xESMF/ESMF-oriented
    tie-break (#39).

    Pass a cached ``tree`` / ``gxyz`` (from :func:`build_curvilinear_kdtree`)
    to avoid rebuilding on every call (#40).
    """
    if tree is None or gxyz is None:
        tree, gxyz = build_curvilinear_kdtree(lon_grid, lat_grid)
    n_src = int(gxyz.shape[0])
    k = min(int(KD_TIE_K), n_src)
    dist, idx = tree.query(
        _lonlat_to_xyz(lon.ravel(), lat.ravel()), k=k, workers=kd_workers()
    )
    # SciPy returns 1-D arrays when k==1; normalize to (n_q, k).
    if k == 1:
        dist = np.asarray(dist, dtype=np.float64).reshape(-1, 1)
        idx = np.asarray(idx, dtype=np.int64).reshape(-1, 1)
    else:
        dist = np.asarray(dist, dtype=np.float64)
        idx = np.asarray(idx, dtype=np.int64)

    d_min = dist[:, 0]
    tol = np.maximum(KD_TIE_ABS_EPS, KD_TIE_REL_EPS * d_min)
    # Among neighbors within tol of the nearest, pick min flat source index.
    tied = dist <= (d_min[:, None] + tol[:, None])
    # Invalid / padded slots (inf dist) must not win.
    tied &= np.isfinite(dist)
    # Large sentinel so non-tied indices lose the amin.
    flat = np.where(tied, idx, np.iinfo(np.int64).max)
    chosen = np.min(flat, axis=1)

    ny, nx = lon_grid.shape
    jj = (chosen // nx).astype(np.float64)
    ii = (chosen % nx).astype(np.float64)

    use_gate = kd_far_gate() if far_gate is None else bool(far_gate)
    if use_gate:
        if nx >= 2:
            d_h = np.linalg.norm(
                gxyz.reshape(ny, nx, 3)[:, 1:] - gxyz.reshape(ny, nx, 3)[:, :-1],
                axis=-1,
            )
        else:
            d_h = np.array([0.0])
        if ny >= 2:
            d_v = np.linalg.norm(
                gxyz.reshape(ny, nx, 3)[1:] - gxyz.reshape(ny, nx, 3)[:-1],
                axis=-1,
            )
        else:
            d_v = np.array([0.0])
        spacing = np.concatenate(
            [
                np.asarray(d_h, dtype=np.float64).ravel(),
                np.asarray(d_v, dtype=np.float64).ravel(),
            ]
        )
        spacing = spacing[np.isfinite(spacing) & (spacing > 0)]
        max_d = (
            float(np.nanpercentile(spacing, KD_FAR_PERCENTILE) * KD_FAR_SPACING_FACTOR)
            if spacing.size
            else 0.0
        )
        if max_d > 0.0:
            # Use true nearest distance (column 0) for the far-gate.
            far = d_min > max_d
            ii = ii.copy()
            jj = jj.copy()
            ii[far] = np.nan
            jj[far] = np.nan
    return ii.reshape(lon.shape), jj.reshape(lat.shape)


def sample_axis_1d(axis: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Linear sample of a 1-D axis at fractional indices (extrapolates ±0.5)."""
    a = np.asarray(axis, dtype=np.float64).reshape(-1)
    t_a = np.asarray(t, dtype=np.float64)
    n = int(a.size)
    if n < 1:
        raise GridError("empty axis for xy_to_ll")

    def at(idx: np.ndarray) -> np.ndarray:
        i = np.asarray(idx, dtype=np.int64)
        out = np.empty(i.shape, dtype=np.float64)
        inside = (i >= 0) & (i < n)
        out[inside] = a[i[inside]]
        lo = i < 0
        hi = i >= n
        if n >= 2:
            d0 = a[1] - a[0]
            d1 = a[-1] - a[-2]
            out[lo] = a[0] + i[lo].astype(np.float64) * d0
            out[hi] = a[-1] + (i[hi] - (n - 1)).astype(np.float64) * d1
        else:
            out[lo | hi] = a[0]
        return out

    i0 = np.floor(t_a)
    f = t_a - i0
    return at(i0) * (1.0 - f) + at(i0 + 1.0) * f


def store_positional_axes(attrs: dict, ax, ay) -> dict:
    """Keep raw FST ``>>``/``^^`` arrays on Grid.attrs (not fingerprint keys)."""
    if ax is not None:
        attrs["ax"] = np.asarray(ax, dtype=np.float64).copy()
    if ay is not None:
        attrs["ay"] = np.asarray(ay, dtype=np.float64).copy()
    return attrs


_POS_X_ALIASES = (">>", "ax", "tic")
_POS_Y_ALIASES = ("^^", "ay", "tac")


def extract_fst_positional_axes(
    ds: xr.Dataset,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Pull FST ``>>``/``^^`` (or ``ax``/``ay``) axes when CF lon/lat are absent.

    boreal-io may leave positional records as data_vars without attaching CF
    ``lon``/``lat`` (IHG multi-grid Spooki fixtures). Returns 1-D axes when
    possible; 2-D meshes are returned as-is for O/X-style grids.
    """
    ax = ay = None
    for name in _POS_X_ALIASES:
        if name in ds.coords or name in ds:
            ax = np.asarray(ds[name].values, dtype=np.float64)
            break
    for name in _POS_Y_ALIASES:
        if name in ds.coords or name in ds:
            ay = np.asarray(ds[name].values, dtype=np.float64)
            break
    if ax is None or ay is None:
        return None, None
    # FST often stores >> as (1, ni) and ^^ as (nj, 1).
    if ax.ndim == 2 and 1 in ax.shape:
        ax = ax.reshape(-1)
    if ay.ndim == 2 and 1 in ay.shape:
        ay = ay.reshape(-1)
    return ax, ay


def extract_fst_axis_e_ig(
    ds: "xr.Dataset",
) -> Optional[Tuple[int, int, int, int]]:
    """E-grid ig1..ig4 from positional ``>>``/``^^`` tip-tac records.

    Spooki Z fields link to ``>>``/``^^`` via tip-tac ``ig1``/``ig2``. The axis
    records themselves are often ``grtyp='E'`` with pole igs — not geographic
    lon/lat. boreal-io may omit CF lon/lat and leave only the axes (#37 IHG).
    When open_fst drops ``>>``/``^^`` but keeps ``fst_meta_records``, poles are
    still recoverable from that JSON (#37 YinYang Z→U UV).
    """
    import json

    ig1 = ig2 = ig3 = ig4 = None
    axis_name = next((n for n in (">>", "^^") if n in ds or n in ds.coords), None)
    if axis_name is not None:
        pa = ds[axis_name].attrs
        grref = str(pa.get("fst_grtyp", pa.get("grtyp", ""))).strip().upper()
        if grref == "E":
            ig1 = pa.get("fst_ig1", pa.get("ig1"))
            ig2 = pa.get("fst_ig2", pa.get("ig2"))
            ig3 = pa.get("fst_ig3", pa.get("ig3"))
            ig4 = pa.get("fst_ig4", pa.get("ig4"))
    # boreal-io often puts ig3/ig4 only on Dataset fst_meta_records JSON; also
    # recover full E igs when >>/^^ variables were dropped after CF attach.
    if ig1 is None or ig2 is None or ig3 is None or ig4 is None:
        raw = ds.attrs.get("fst_meta_records")
        if isinstance(raw, str) and raw.strip().startswith("["):
            try:
                for rec in json.loads(raw):
                    nom = str(rec.get("nomvar", "")).strip()
                    if nom not in {">>", "^^"}:
                        continue
                    if str(rec.get("grtyp", "")).strip().upper() != "E":
                        continue
                    if ig1 is None:
                        ig1 = rec.get("ig1")
                    if ig2 is None:
                        ig2 = rec.get("ig2")
                    if ig3 is None:
                        ig3 = rec.get("ig3")
                    if ig4 is None:
                        ig4 = rec.get("ig4")
                    break
            except Exception:
                pass
    if ig1 is None or ig2 is None:
        return None
    return (
        int(ig1),
        int(ig2),
        int(0 if ig3 is None else ig3),
        int(0 if ig4 is None else ig4),
    )


# Back-compat aliases (underscore names used by tests / older imports).
_extract_lon_lat = extract_lon_lat
_monotonic_lon_axis = monotonic_lon_axis
_looks_rectilinear = looks_rectilinear
_rectilinear_ll_to_xy = rectilinear_ll_to_xy
_curvilinear_nearest_xy = curvilinear_nearest_xy
_kd_workers = kd_workers
_extract_fst_positional_axes = extract_fst_positional_axes
_extract_fst_axis_e_ig = extract_fst_axis_e_ig
