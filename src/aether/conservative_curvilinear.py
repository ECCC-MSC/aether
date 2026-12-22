"""Curvilinear / polygon conservative remapping (georef IR_CONSERVATIVE).

Grid-cell overlaps via convex polygon clip (Sutherland–Hodgman) + spherical
area. Rectilinear L/A/B keep the fast path in ``conservative.py``; this module
handles 2-D lon/lat meshes (Z/E/#/O/X) and generalizes both sides.

Weights: ``w = A_overlap / A_source``; ``normalized_conservative`` row-normalizes.
Do not vendor GPC (non-commercial); cells are treated as convex quads.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from aether.conservative import (
    build_conservative_coo,
    cell_edges_1d,
    require_rectilinear_axes,
)
from aether.constants import AREA_EPS, DEG2RAD
from aether.errors import MethodError
from aether.grid import Grid
from aether.methods import Method
from aether.rpn_grids import wrap_longitude

_DEG2RAD = DEG2RAD
_UNSUPPORTED_GRTYP = frozenset({"U", "Y", "T", "!", "M", "Q", "W", "R"})


# ---------------------------------------------------------------------------
# M0 — cell quads
# ---------------------------------------------------------------------------


def _unwrap_polyline(lon: np.ndarray) -> np.ndarray:
    """Make a 1-D lon path continuous (no ±180 jumps)."""
    x = wrap_longitude(np.asarray(lon, dtype=np.float64)).copy()
    if x.size <= 1:
        return x
    for i in range(1, x.size):
        while x[i] - x[i - 1] > 180.0:
            x[i] -= 360.0
        while x[i] - x[i - 1] < -180.0:
            x[i] += 360.0
    return x


def cell_corner_mesh(
    lon2d: np.ndarray, lat2d: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Build ``(ny+1, nx+1)`` corner lon/lat from cell-center ``(ny, nx)`` mesh.

    Interior corners average the four surrounding centers (after lon unwrap).
    Boundaries extrapolate half-spacings like ``cell_edges_1d``.
    """
    lon = wrap_longitude(np.asarray(lon2d, dtype=np.float64))
    lat = np.asarray(lat2d, dtype=np.float64)
    if lon.shape != lat.shape or lon.ndim != 2:
        raise MethodError(
            "cell_corner_mesh expects matching 2-D lon/lat",
            method="conservative",
        )
    ny, nx = lon.shape
    if ny < 1 or nx < 1:
        raise MethodError("empty mesh for cell corners", method="conservative")

    lon_u = lon.copy()
    for j in range(ny):
        lon_u[j, :] = _unwrap_polyline(lon_u[j, :])
    # Do not re-unwrap columns: wrap_longitude inside _unwrap_polyline would
    # collapse a continuous >180° row back across the dateline.

    clon = np.empty((ny + 1, nx + 1), dtype=np.float64)
    clat = np.empty((ny + 1, nx + 1), dtype=np.float64)

    # Interior junctions (4-center average)
    if ny >= 2 and nx >= 2:
        clon[1:-1, 1:-1] = 0.25 * (
            lon_u[:-1, :-1] + lon_u[:-1, 1:] + lon_u[1:, :-1] + lon_u[1:, 1:]
        )
        clat[1:-1, 1:-1] = 0.25 * (
            lat[:-1, :-1] + lat[:-1, 1:] + lat[1:, :-1] + lat[1:, 1:]
        )

    # Top / bottom edges (j=0 and j=ny), excluding outer corners
    if nx >= 2:
        clon[0, 1:-1] = 0.5 * (lon_u[0, :-1] + lon_u[0, 1:])
        clon[ny, 1:-1] = 0.5 * (lon_u[ny - 1, :-1] + lon_u[ny - 1, 1:])
        mid_lat_top = 0.5 * (lat[0, :-1] + lat[0, 1:])
        mid_lat_bot = 0.5 * (lat[ny - 1, :-1] + lat[ny - 1, 1:])
        if ny >= 2:
            mid_lat_top2 = 0.5 * (lat[1, :-1] + lat[1, 1:])
            mid_lat_bot2 = 0.5 * (lat[ny - 2, :-1] + lat[ny - 2, 1:])
            clat[0, 1:-1] = mid_lat_top + 0.5 * (mid_lat_top - mid_lat_top2)
            clat[ny, 1:-1] = mid_lat_bot + 0.5 * (mid_lat_bot - mid_lat_bot2)
        else:
            clat[0, 1:-1] = mid_lat_top - 0.5
            clat[ny, 1:-1] = mid_lat_bot + 0.5

    # Left / right edges (i=0 and i=nx), excluding outer corners
    if ny >= 2:
        clat[1:-1, 0] = 0.5 * (lat[:-1, 0] + lat[1:, 0])
        clat[1:-1, nx] = 0.5 * (lat[:-1, nx - 1] + lat[1:, nx - 1])
        mid_lon_l = 0.5 * (lon_u[:-1, 0] + lon_u[1:, 0])
        mid_lon_r = 0.5 * (lon_u[:-1, nx - 1] + lon_u[1:, nx - 1])
        if nx >= 2:
            mid_lon_l2 = 0.5 * (lon_u[:-1, 1] + lon_u[1:, 1])
            mid_lon_r2 = 0.5 * (lon_u[:-1, nx - 2] + lon_u[1:, nx - 2])
            clon[1:-1, 0] = mid_lon_l + 0.5 * (mid_lon_l - mid_lon_l2)
            clon[1:-1, nx] = mid_lon_r + 0.5 * (mid_lon_r - mid_lon_r2)
        else:
            clon[1:-1, 0] = mid_lon_l - 0.5
            clon[1:-1, nx] = mid_lon_r + 0.5

    # Four outer corners: half-step out from corner centers
    def _out(j: int, i: int, sj: int, si: int) -> Tuple[float, float]:
        lo = float(lon_u[j, i])
        la = float(lat[j, i])
        if nx >= 2:
            i2 = i + si if 0 <= i + si < nx else i - si
            lo = lo + 0.5 * (lo - float(lon_u[j, i2]))
        else:
            lo = lo + 0.5 * float(si)
        if ny >= 2:
            j2 = j + sj if 0 <= j + sj < ny else j - sj
            la = la + 0.5 * (la - float(lat[j2, i]))
        else:
            la = la + 0.5 * float(sj)
        return lo, la

    clon[0, 0], clat[0, 0] = _out(0, 0, -1, -1)
    clon[0, nx], clat[0, nx] = _out(0, nx - 1, -1, +1)
    clon[ny, 0], clat[ny, 0] = _out(ny - 1, 0, +1, -1)
    clon[ny, nx], clat[ny, nx] = _out(ny - 1, nx - 1, +1, +1)

    clat = np.clip(clat, -90.0, 90.0)
    return clon, clat


def unwrap_quad_lons(quad: np.ndarray) -> np.ndarray:
    """Unwrap a single quad ``(4, 2)`` lon/lat so lon is continuous."""
    q = np.asarray(quad, dtype=np.float64).copy()
    if q.shape != (4, 2):
        raise MethodError(f"quad must be (4, 2), got {q.shape}", method="conservative")
    q[:, 0] = _unwrap_polyline(q[:, 0])
    q[:, 1] = np.clip(q[:, 1], -90.0, 90.0)
    return q


def cell_quads(
    lon2d: np.ndarray, lat2d: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-center cell quads in CCW order.

    Returns
    -------
    quads : (ny*nx, 4, 2)
        lon/lat corners (unwrapped per quad). Degenerate cells have NaN.
    valid : (ny*nx,) bool
    """
    clon, clat = cell_corner_mesh(lon2d, lat2d)
    ny, nx = np.asarray(lon2d).shape
    quads = np.empty((ny * nx, 4, 2), dtype=np.float64)
    valid = np.ones(ny * nx, dtype=bool)
    for j in range(ny):
        for i in range(nx):
            k = j * nx + i
            # SW, SE, NE, NW (CCW)
            corners = np.array(
                [
                    [clon[j, i], clat[j, i]],
                    [clon[j, i + 1], clat[j, i + 1]],
                    [clon[j + 1, i + 1], clat[j + 1, i + 1]],
                    [clon[j + 1, i], clat[j + 1, i]],
                ],
                dtype=np.float64,
            )
            corners = unwrap_quad_lons(corners)
            # Degenerate: zero area or non-finite
            if not np.isfinite(corners).all():
                valid[k] = False
                quads[k] = np.nan
                continue
            area = abs(_planar_ring_area(corners))
            if area <= AREA_EPS:
                valid[k] = False
                quads[k] = np.nan
                continue
            # Ensure CCW for clipper
            if _planar_ring_area(corners) < 0:
                corners = corners[::-1]
            quads[k] = corners
    return quads, valid


def cell_quads_from_grid(grid: Grid) -> Tuple[np.ndarray, np.ndarray]:
    """Quads for ``grid``; rectilinear uses ``cell_edges_1d`` for L identity."""
    if grid.x_axis is not None and grid.y_axis is not None:
        x = np.asarray(grid.x_axis, dtype=np.float64).reshape(-1)
        y = np.asarray(grid.y_axis, dtype=np.float64).reshape(-1)
        if x.size == grid.nx and y.size == grid.ny:
            lon_e = cell_edges_1d(x, clamp_lat=False)
            lat_e = cell_edges_1d(y, clamp_lat=True)
            ny, nx = grid.ny, grid.nx
            quads = np.empty((ny * nx, 4, 2), dtype=np.float64)
            valid = np.ones(ny * nx, dtype=bool)
            for j in range(ny):
                for i in range(nx):
                    k = j * nx + i
                    q = np.array(
                        [
                            [lon_e[i], lat_e[j]],
                            [lon_e[i + 1], lat_e[j]],
                            [lon_e[i + 1], lat_e[j + 1]],
                            [lon_e[i], lat_e[j + 1]],
                        ],
                        dtype=np.float64,
                    )
                    q = unwrap_quad_lons(q)
                    if _planar_ring_area(q) < 0:
                        q = q[::-1]
                    quads[k] = q
            return quads, valid
    return cell_quads(grid.lon, grid.lat)


def _planar_ring_area(ring: np.ndarray) -> float:
    """Signed planar area in degree² (shoelace)."""
    x = ring[:, 0]
    y = ring[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


# ---------------------------------------------------------------------------
# M1 — clip + spherical area
# ---------------------------------------------------------------------------


def _cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))


def _inside(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> bool:
    """Point p left of directed edge a→b (CCW clip)."""
    return _cross(a, b, p) >= -1e-15


def _intersect(
    p1: np.ndarray, p2: np.ndarray, a: np.ndarray, b: np.ndarray
) -> np.ndarray:
    """Intersection of segment p1–p2 with infinite line a–b."""
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = a
    x4, y4 = b
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < AREA_EPS:
        return p2.copy()
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
    return np.array([x1 + t * (x2 - x1), y1 + t * (y2 - y1)], dtype=np.float64)


def sutherland_hodgman(
    subject: np.ndarray, clip: np.ndarray
) -> np.ndarray:
    """Convex polygon intersection; inputs ``(n, 2)`` CCW, unwrapped degrees."""
    subj = np.asarray(subject, dtype=np.float64)
    clip_poly = np.asarray(clip, dtype=np.float64)
    if subj.shape[0] < 3 or clip_poly.shape[0] < 3:
        return np.zeros((0, 2), dtype=np.float64)
    output = subj
    n_c = clip_poly.shape[0]
    for i in range(n_c):
        if output.shape[0] == 0:
            break
        a = clip_poly[i]
        b = clip_poly[(i + 1) % n_c]
        inp = output
        output_list: List[np.ndarray] = []
        s = inp[-1]
        for e in inp:
            if _inside(e, a, b):
                if not _inside(s, a, b):
                    output_list.append(_intersect(s, e, a, b))
                output_list.append(e.copy())
            elif _inside(s, a, b):
                output_list.append(_intersect(s, e, a, b))
            s = e
        if not output_list:
            output = np.zeros((0, 2), dtype=np.float64)
        else:
            output = np.vstack(output_list)
    return output


def spherical_polygon_area(ring_deg: np.ndarray) -> float:
    """Absolute spherical area (unit sphere) for a lon/lat ring (degrees).

    Chamberlain–Duquette / ESRI form — matches ``spherical_rect_area`` for
    axis-aligned rectangles: ``½ Σ Δλ (2 + sin φ_i + sin φ_{i+1})``.
    """
    ring = np.asarray(ring_deg, dtype=np.float64)
    if ring.shape[0] < 3:
        return 0.0
    lon = ring[:, 0] * _DEG2RAD
    lat = ring[:, 1] * _DEG2RAD
    n = lon.size
    total = 0.0
    for i in range(n):
        j = (i + 1) % n
        total += (lon[j] - lon[i]) * (2.0 + np.sin(lat[i]) + np.sin(lat[j]))
    return abs(float(total)) * 0.5


def polygon_overlap_area(a: np.ndarray, b: np.ndarray) -> float:
    """Spherical area of intersection of two unwrapped CCW quads."""
    qa = unwrap_quad_lons(np.asarray(a, dtype=np.float64))
    qb = unwrap_quad_lons(np.asarray(b, dtype=np.float64))
    # Align qb lon into qa's window
    mid_a = float(np.mean(qa[:, 0]))
    mid_b = float(np.mean(qb[:, 0]))
    shift = 0.0
    if mid_b - mid_a > 180.0:
        shift = -360.0
    elif mid_a - mid_b > 180.0:
        shift = 360.0
    qb2 = qb.copy()
    qb2[:, 0] += shift
    inter = sutherland_hodgman(qa, qb2)
    if inter.shape[0] < 3:
        return 0.0
    return spherical_polygon_area(inter)


# ---------------------------------------------------------------------------
# M2 — candidate search
# ---------------------------------------------------------------------------


def _quad_bbox(q: np.ndarray) -> Tuple[float, float, float, float]:
    return (
        float(np.min(q[:, 0])),
        float(np.max(q[:, 0])),
        float(np.min(q[:, 1])),
        float(np.max(q[:, 1])),
    )


def build_src_bboxes(
    quads: np.ndarray, valid: np.ndarray
) -> np.ndarray:
    """``(n, 4)`` = lon0, lon1, lat0, lat1 per src cell."""
    n = quads.shape[0]
    out = np.full((n, 4), np.nan, dtype=np.float64)
    for k in range(n):
        if not valid[k]:
            continue
        out[k] = _quad_bbox(quads[k])
    return out


def candidate_src_indices(
    dst_quad: np.ndarray,
    src_bboxes: np.ndarray,
    *,
    periodic: bool,
) -> np.ndarray:
    """Src flat indices whose bbox may overlap ``dst_quad``."""
    d0, d1, lat0, lat1 = _quad_bbox(dst_quad)
    hits: List[int] = []
    n = src_bboxes.shape[0]
    shifts = (-360.0, 0.0, 360.0) if periodic else (0.0,)
    for k in range(n):
        box = src_bboxes[k]
        if not np.isfinite(box).all():
            continue
        s0, s1, sl0, sl1 = box
        if sl1 < lat0 or sl0 > lat1:
            continue
        ok = False
        for sh in shifts:
            if not (s1 + sh < d0 or s0 + sh > d1):
                ok = True
                break
        if ok:
            hits.append(k)
    return np.asarray(hits, dtype=np.int64)


# ---------------------------------------------------------------------------
# Build COO
# ---------------------------------------------------------------------------


def _has_rectilinear_axes(grid: Grid) -> bool:
    try:
        require_rectilinear_axes(grid, role="tmp")
        return True
    except MethodError:
        return False


def _is_geographic_rectilinear(grid: Grid) -> bool:
    """True when 1-D axes are geographic lon/lat (L/A/B conservative fast path)."""
    g = str(grid.grtyp).strip().upper()
    if g not in {"L", "A", "B"}:
        return False
    return _has_rectilinear_axes(grid)


def _reject_unsupported(grid: Grid, *, role: str) -> None:
    g = str(grid.grtyp).strip().upper()
    if g in _UNSUPPORTED_GRTYP:
        raise MethodError(
            f"conservative polygon remap not supported for {role} grtyp {g!r}",
            method="conservative",
            grtyp=g,
        )


def build_polygon_conservative_coo(
    src: Grid,
    dst: Grid,
    method: Method,
    *,
    extrap_value: float = np.nan,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Polygon-overlap COO for curvilinear and mixed grids."""
    if method not in (
        Method.CONSERVATIVE,
        Method.NORMALIZED_CONSERVATIVE,
        Method.IV_CONSERVATIVE,
        Method.IV_NORMALIZED_CONSERVATIVE,
    ):
        raise MethodError(
            f"not a polygon-conservative method: {method}",
            method=str(method),
        )
    _reject_unsupported(src, role="src")
    _reject_unsupported(dst, role="dst")

    # Both geographic-rectilinear → fast path (same weights as today)
    if _is_geographic_rectilinear(src) and _is_geographic_rectilinear(dst):
        m = (
            Method.NORMALIZED_CONSERVATIVE
            if method
            in (Method.NORMALIZED_CONSERVATIVE, Method.IV_NORMALIZED_CONSERVATIVE)
            else Method.CONSERVATIVE
        )
        row, col, weight, meta = build_conservative_coo(
            src, dst, m, extrap_value=extrap_value
        )
        meta = dict(meta)
        meta["geometry"] = "rectilinear_spherical"
        return row, col, weight, meta

    # Prefer geographic 2-D lon/lat quads (ignore rotated E/Z axes as lon/lat)
    if _is_geographic_rectilinear(src):
        src_q, src_ok = cell_quads_from_grid(src)
    else:
        src_q, src_ok = cell_quads(np.asarray(src.lon), np.asarray(src.lat))
    if _is_geographic_rectilinear(dst):
        dst_q, dst_ok = cell_quads_from_grid(dst)
    else:
        dst_q, dst_ok = cell_quads(np.asarray(dst.lon), np.asarray(dst.lat))
    src_bb = build_src_bboxes(src_q, src_ok)
    src_area = np.zeros(src_q.shape[0], dtype=np.float64)
    for k in range(src_q.shape[0]):
        if src_ok[k]:
            src_area[k] = spherical_polygon_area(src_q[k])

    periodic = bool(src.lon_periodic() or dst.lon_periodic())
    # Heuristic: wide lon span
    if np.nanmax(src_bb[:, 1] - src_bb[:, 0]) > 300 or np.nanmax(
        np.asarray(dst.lon) - np.nanmin(np.asarray(dst.lon))
    ) > 300:
        periodic = True

    normalize = method in (
        Method.NORMALIZED_CONSERVATIVE,
        Method.IV_NORMALIZED_CONSERVATIVE,
    )

    # Mojo hot loop when available and dest is large (quads stay NumPy).
    try:
        from aether import _mojo

        if (
            _mojo.available()
            and dst_q.shape[0] >= 50_000
            and getattr(_mojo, "build_polygon_conservative", None) is not None
        ):
            row, col, weight = _mojo.build_polygon_conservative(
                src_q,
                dst_q,
                src_area,
                src_bb,
                dst_ok,
                periodic,
                normalize,
            )
            return (
                row,
                col,
                weight,
                {
                    "backend": "mojo_polygon_conservative",
                    "geometry": "curvilinear_spherical",
                    "extrap_value": extrap_value,
                },
            )
    except Exception:
        pass

    rows: List[int] = []
    cols: List[int] = []
    wts: List[float] = []
    row_sums = np.zeros(dst_q.shape[0], dtype=np.float64)

    for d in range(dst_q.shape[0]):
        if not dst_ok[d]:
            continue
        cands = candidate_src_indices(dst_q[d], src_bb, periodic=periodic)
        for s in cands:
            a_src = float(src_area[s])
            if a_src <= 0.0:
                continue
            a_ov = polygon_overlap_area(dst_q[d], src_q[s])
            if a_ov <= 0.0:
                continue
            w = a_ov / a_src
            rows.append(d)
            cols.append(int(s))
            wts.append(w)
            row_sums[d] += w

    row = np.asarray(rows, dtype=np.int64)
    col = np.asarray(cols, dtype=np.int64)
    weight = np.asarray(wts, dtype=np.float64)

    if normalize and weight.size:
        scale = row_sums[row]
        ok = scale > 0.0
        row = row[ok]
        col = col[ok]
        weight = weight[ok] / scale[ok]

    meta_extra = {
        "backend": "numpy_polygon_conservative",
        "geometry": "curvilinear_spherical",
        "extrap_value": extrap_value,
    }
    return row, col, weight, meta_extra
