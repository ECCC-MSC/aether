"""Rectilinear conservative remapping (georef IR_CONSERVATIVE semantics).

Cell edges follow georef ``I±0.5`` / midpoint convention. Overlap weights are
``w = A_overlap / A_source`` on the sphere (degrees). ``normalized_conservative``
row-normalizes so each destination sums to 1 (area-weighted mean).

Full GPC/OGR polygon clip for arbitrary IV_* geometry is deferred; curvilinear
field remapping (Z/E/#/O/X) lives in ``conservative_curvilinear`` (convex clip).
This module handles grids with 1-D geographic ``x_axis`` / ``y_axis`` (L/A/B).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from aether.constants import DEG2RAD
from aether.errors import MethodError
from aether.grid import Grid
from aether.methods import Method

_DEG2RAD = DEG2RAD


def cell_edges_1d(centers: np.ndarray, *, clamp_lat: bool = False) -> np.ndarray:
    """Infer cell edges from cell-center coordinates (georef ±0.5 style).

    ``edges`` has length ``len(centers) + 1``. Interior edges are midpoints;
    exterior edges extrapolate the adjacent half-spacing.
    """
    c = np.asarray(centers, dtype=np.float64).reshape(-1)
    if c.size == 0:
        raise MethodError("empty axis for conservative cell edges")
    if c.size == 1:
        # Degenerate: ±0.5° half-width guess (tests should use ≥2 points)
        half = 0.5
        e = np.array([c[0] - half, c[0] + half], dtype=np.float64)
    else:
        e = np.empty(c.size + 1, dtype=np.float64)
        e[1:-1] = 0.5 * (c[:-1] + c[1:])
        e[0] = c[0] - 0.5 * (c[1] - c[0])
        e[-1] = c[-1] + 0.5 * (c[-1] - c[-2])
    if clamp_lat:
        e = np.clip(e, -90.0, 90.0)
    return e


def spherical_rect_area(lon0: float, lon1: float, lat0: float, lat1: float) -> float:
    """Relative spherical rectangle area ∝ Δλ (rad) * (sin φ_n − sin φ_s)."""
    dlon = (lon1 - lon0) * _DEG2RAD
    if dlon <= 0.0:
        return 0.0
    s0 = np.sin(lat0 * _DEG2RAD)
    s1 = np.sin(lat1 * _DEG2RAD)
    return float(dlon * (s1 - s0))


def _lon_overlap_segments(
    a0: float, a1: float, b0: float, b1: float, *, periodic: bool
) -> list[Tuple[float, float]]:
    """Return overlapping lon intervals (possibly split across the dateline)."""
    if not periodic:
        lo = max(a0, b0)
        hi = min(a1, b1)
        return [(lo, hi)] if hi > lo else []

    # Shift b into a window that can overlap a; also try ±360.
    segs: list[Tuple[float, float]] = []
    for shift in (-360.0, 0.0, 360.0):
        lo = max(a0, b0 + shift)
        hi = min(a1, b1 + shift)
        if hi > lo:
            segs.append((lo, hi))
    return segs


def rect_overlap_area(
    lon_a0: float,
    lon_a1: float,
    lat_a0: float,
    lat_a1: float,
    lon_b0: float,
    lon_b1: float,
    lat_b0: float,
    lat_b1: float,
    *,
    periodic: bool,
) -> float:
    """Spherical area of intersection of two lon–lat rectangles."""
    lat0 = max(lat_a0, lat_b0)
    lat1 = min(lat_a1, lat_b1)
    if lat1 <= lat0:
        return 0.0
    total = 0.0
    for lo, hi in _lon_overlap_segments(
        lon_a0, lon_a1, lon_b0, lon_b1, periodic=periodic
    ):
        total += spherical_rect_area(lo, hi, lat0, lat1)
    return total


def require_rectilinear_axes(grid: Grid, *, role: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return (x_axis, y_axis) or raise MethodError."""
    if grid.x_axis is None or grid.y_axis is None:
        raise MethodError(
            f"conservative remapping requires 1-D lon/lat axes on {role} grid",
            method="conservative",
            grtyp=grid.grtyp,
            shape=grid.shape,
        )
    x = np.asarray(grid.x_axis, dtype=np.float64).reshape(-1)
    y = np.asarray(grid.y_axis, dtype=np.float64).reshape(-1)
    if x.size != grid.nx or y.size != grid.ny:
        raise MethodError(
            f"{role} axis length mismatch with grid shape",
            method="conservative",
            grtyp=grid.grtyp,
            shape=grid.shape,
        )
    return x, y


def cell_areas_from_edges(
    lon_e: np.ndarray, lat_e: np.ndarray
) -> np.ndarray:
    """Per-cell spherical areas shaped ``(ny, nx)`` from edge arrays."""
    ny = lat_e.size - 1
    nx = lon_e.size - 1
    areas = np.empty((ny, nx), dtype=np.float64)
    for j in range(ny):
        s0 = np.sin(lat_e[j] * _DEG2RAD)
        s1 = np.sin(lat_e[j + 1] * _DEG2RAD)
        dsin = s1 - s0
        for i in range(nx):
            dlon = (lon_e[i + 1] - lon_e[i]) * _DEG2RAD
            areas[j, i] = dlon * dsin if dlon > 0.0 and dsin != 0.0 else 0.0
    return areas


def _ensure_monotonic_lon(lon1d: np.ndarray) -> np.ndarray:
    """Add +360° after wrap jumps so the axis is non-decreasing."""
    out = np.asarray(lon1d, dtype=np.float64).copy()
    if out.size < 2:
        return out
    for i in range(1, out.size):
        while out[i] < out[i - 1] - 1e-9:
            out[i] += 360.0
    return out


def _lon_cell_candidates(
    src_lon_e: np.ndarray,
    dlon0: float,
    dlon1: float,
    nx_s: int,
    *,
    periodic: bool,
) -> list[int]:
    """Source lon cell indices that can overlap ``[dlon0, dlon1]``.

    Lon edges may wrap (e.g. 170 → -180 after ``wrap_longitude``). We unwrap to
    a monotonic edge array for binary search, then try ±360° placements of the
    dest window (never a full ``range(nx_s)`` scan).
    """
    if nx_s < 1:
        return []

    e = np.asarray(src_lon_e, dtype=np.float64)
    if periodic or bool(np.any(np.diff(e) < -1e-9)):
        e = _ensure_monotonic_lon(e)
        use_shifts = True
    else:
        use_shifts = False

    def _window(a0: float, a1: float) -> range:
        # Dest cell may itself straddle a wrap in wrapped coords; ensure a0<=a1
        if a1 < a0:
            a0, a1 = a1, a0
        i0 = int(np.searchsorted(e, a0, side="right") - 1)
        i1 = int(np.searchsorted(e, a1, side="left"))
        i0 = max(i0, 0)
        i1 = min(i1, nx_s)
        if i0 >= i1:
            i0 = max(0, i0 - 1)
            i1 = min(nx_s, i1 + 1)
        return range(i0, i1)

    if not use_shifts:
        return list(_window(dlon0, dlon1))

    cands: set[int] = set()
    # Place dest into unwrap space. Also handle inverted wrapped dest edges by
    # searching both orderings under each shift.
    for shift in (-360.0, 0.0, 360.0):
        a0 = dlon0 + shift
        a1 = dlon1 + shift
        cands.update(_window(a0, a1))
        # Map into [e[0], e[0]+360) roughly
        for extra in (-360.0, 360.0):
            cands.update(_window(a0 + extra, a1 + extra))
    return sorted(cands)


def build_conservative_coo(
    src: Grid,
    dst: Grid,
    method: Method,
    *,
    extrap_value: float = np.nan,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Build COO row/col/weight for rectilinear conservative remapping.

    Returns ``(row, col, weight, meta_extra)``.
    """
    if method not in (Method.CONSERVATIVE, Method.NORMALIZED_CONSERVATIVE):
        raise MethodError(
            f"not a conservative method: {method}",
            method=str(method),
        )

    src_x, src_y = require_rectilinear_axes(src, role="src")
    dst_x, dst_y = require_rectilinear_axes(dst, role="dst")

    periodic = bool(src.lon_periodic()) or bool(dst.lon_periodic())
    # Unwrap wrapped lon axes before edges so midpoints stay ordered and
    # searchsorted candidate search is valid (ERA5 / A / B globals).
    if periodic or bool(np.any(np.diff(src_x) < -1e-9)):
        src_x = _ensure_monotonic_lon(src_x)
        periodic = True
    if periodic or bool(np.any(np.diff(dst_x) < -1e-9)):
        dst_x = _ensure_monotonic_lon(dst_x)
        periodic = True

    src_lon_e = cell_edges_1d(src_x, clamp_lat=False)
    src_lat_e = cell_edges_1d(src_y, clamp_lat=True)
    dst_lon_e = cell_edges_1d(dst_x, clamp_lat=False)
    dst_lat_e = cell_edges_1d(dst_y, clamp_lat=True)

    src_span = float(src_lon_e[-1] - src_lon_e[0])
    dst_span = float(dst_lon_e[-1] - dst_lon_e[0])
    if src_span >= 359.0 or dst_span >= 359.0:
        periodic = True

    src_areas = cell_areas_from_edges(src_lon_e, src_lat_e)
    nx_s, ny_s = src.nx, src.ny
    nx_d, ny_d = dst.nx, dst.ny

    rows: list[int] = []
    cols: list[int] = []
    wts: list[float] = []
    row_sums = np.zeros(dst.size, dtype=np.float64)

    for jd in range(ny_d):
        dlat0 = float(dst_lat_e[jd])
        dlat1 = float(dst_lat_e[jd + 1])
        j0 = int(np.searchsorted(src_lat_e, dlat0, side="right") - 1)
        j1 = int(np.searchsorted(src_lat_e, dlat1, side="left"))
        j0 = max(j0, 0)
        j1 = min(j1, ny_s)
        if j0 >= j1:
            j0 = max(0, j0 - 1)
            j1 = min(ny_s, j1 + 1)

        for id_ in range(nx_d):
            dlon0 = float(dst_lon_e[id_])
            dlon1 = float(dst_lon_e[id_ + 1])
            d_idx = jd * nx_d + id_
            i_cands = _lon_cell_candidates(
                src_lon_e, dlon0, dlon1, nx_s, periodic=periodic
            )

            for js in range(j0, j1):
                slat0 = float(src_lat_e[js])
                slat1 = float(src_lat_e[js + 1])
                for is_ in i_cands:
                    a_src = float(src_areas[js, is_])
                    if a_src <= 0.0:
                        continue
                    a_ov = rect_overlap_area(
                        dlon0,
                        dlon1,
                        dlat0,
                        dlat1,
                        float(src_lon_e[is_]),
                        float(src_lon_e[is_ + 1]),
                        slat0,
                        slat1,
                        periodic=periodic,
                    )
                    if a_ov <= 0.0:
                        continue
                    w = a_ov / a_src
                    rows.append(d_idx)
                    cols.append(js * nx_s + is_)
                    wts.append(w)
                    row_sums[d_idx] += w

    row = np.asarray(rows, dtype=np.int64)
    col = np.asarray(cols, dtype=np.int64)
    weight = np.asarray(wts, dtype=np.float64)

    if method is Method.NORMALIZED_CONSERVATIVE and weight.size:
        # Row-normalize; drop dests with zero coverage (leave empty → extrap on apply)
        scale = row_sums[row]
        ok = scale > 0.0
        row = row[ok]
        col = col[ok]
        weight = weight[ok] / scale[ok]

    meta_extra = {
        "backend": "numpy_conservative",
        "geometry": "rectilinear_spherical",
        "extrap_value": extrap_value,
    }
    return row, col, weight, meta_extra
