"""Conservative remapping from M TIN (triangles) → structured dest cells.

Each source triangle is a polygon; overlap area with dest cells is split
equally across the three nodes (``w/3``), matching a cell→node distribution
spirit. Destination ``grtyp=M`` is not supported in this MVP.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from aether.conservative_curvilinear import (
    _is_geographic_rectilinear,
    _planar_ring_area,
    _unwrap_polyline,
    build_src_bboxes,
    candidate_src_indices,
    cell_quads,
    cell_quads_from_grid,
    spherical_polygon_area,
    sutherland_hodgman,
    unwrap_quad_lons,
)
from aether.constants import AREA_EPS
from aether.errors import MethodError
from aether.grid import Grid
from aether.methods import Method
from aether.rpn_grids import wrap_longitude


def _unwrap_ring_lons(ring: np.ndarray) -> np.ndarray:
    """Unwrap an n-gon ``(n, 2)`` lon/lat so lon is continuous (n ≥ 3)."""
    r = np.asarray(ring, dtype=np.float64).copy()
    if r.ndim != 2 or r.shape[0] < 3 or r.shape[1] != 2:
        raise MethodError(
            f"ring must be (n>=3, 2), got {r.shape}", method="conservative"
        )
    r[:, 0] = _unwrap_polyline(r[:, 0])
    r[:, 1] = np.clip(r[:, 1], -90.0, 90.0)
    return r


def _ensure_ccw_ring(ring: np.ndarray) -> np.ndarray:
    r = _unwrap_ring_lons(np.asarray(ring, dtype=np.float64))
    if _planar_ring_area(r) < 0:
        r = r[::-1].copy()
    return r


def _overlap_area_rings(a: np.ndarray, b: np.ndarray) -> float:
    """Spherical intersection area of two CCW lon/lat rings (n≥3)."""
    qa = _unwrap_ring_lons(np.asarray(a, dtype=np.float64))
    qb = _unwrap_ring_lons(np.asarray(b, dtype=np.float64))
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


def triangle_rings(
    node_lon: np.ndarray,
    node_lat: np.ndarray,
    idx: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build ``(n_tri, 3, 2)`` lon/lat rings + validity mask."""
    tri = np.asarray(idx, dtype=np.int64)
    n = tri.shape[0]
    rings = np.empty((n, 3, 2), dtype=np.float64)
    ok = np.ones(n, dtype=bool)
    lon = wrap_longitude(np.asarray(node_lon, dtype=np.float64)).ravel()
    lat = np.asarray(node_lat, dtype=np.float64).ravel()
    for t in range(n):
        i0, i1, i2 = int(tri[t, 0]), int(tri[t, 1]), int(tri[t, 2])
        ring = np.array(
            [
                [lon[i0], lat[i0]],
                [lon[i1], lat[i1]],
                [lon[i2], lat[i2]],
            ],
            dtype=np.float64,
        )
        if not np.isfinite(ring).all():
            ok[t] = False
            rings[t] = np.nan
            continue
        ring = _ensure_ccw_ring(ring)
        if abs(_planar_ring_area(ring)) <= AREA_EPS:
            ok[t] = False
            rings[t] = np.nan
            continue
        rings[t] = ring
    return rings, ok


def build_tin_conservative_coo(
    src: Grid,
    dst: Grid,
    method: Method,
    *,
    extrap_value: float = np.nan,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """M-source triangle overlap → dest cells; weights split to 3 nodes."""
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
    if str(src.grtyp).strip().upper() != "M":
        raise MethodError(
            "build_tin_conservative_coo requires src grtyp M",
            method=method.value,
            grtyp=str(src.grtyp),
        )
    if str(dst.grtyp).strip().upper() == "M":
        raise MethodError(
            "conservative remapping with dest grtyp M is not supported "
            "(use structured dest)",
            method=method.value,
            grtyp="M",
        )

    idx = src.attrs.get("idx")
    if idx is None:
        raise MethodError(
            "M-grid missing attrs['idx'] connectivity (n_tri, 3)",
            method=method.value,
            grtyp="M",
        )
    tri = np.asarray(idx, dtype=np.int64)
    if tri.ndim != 2 or tri.shape[1] != 3:
        raise MethodError(
            f"M-grid idx must be (n_tri, 3); got {tri.shape}",
            method=method.value,
            grtyp="M",
        )

    node_lon = np.asarray(src.lon, dtype=np.float64).ravel()
    node_lat = np.asarray(src.lat, dtype=np.float64).ravel()
    src_q, src_ok = triangle_rings(node_lon, node_lat, tri)
    # Pad to 4 verts for bbox helpers that expect quads: close the ring.
    src_q4 = np.empty((src_q.shape[0], 4, 2), dtype=np.float64)
    src_q4[:, :3, :] = src_q
    src_q4[:, 3, :] = src_q[:, 0, :]

    if _is_geographic_rectilinear(dst):
        dst_q, dst_ok = cell_quads_from_grid(dst)
    else:
        dst_q, dst_ok = cell_quads(np.asarray(dst.lon), np.asarray(dst.lat))

    src_bb = build_src_bboxes(src_q4, src_ok)
    src_area = np.zeros(src_q.shape[0], dtype=np.float64)
    for k in range(src_q.shape[0]):
        if src_ok[k]:
            src_area[k] = spherical_polygon_area(src_q[k])

    periodic = bool(src.lon_periodic() or dst.lon_periodic())
    normalize = method in (
        Method.NORMALIZED_CONSERVATIVE,
        Method.IV_NORMALIZED_CONSERVATIVE,
    )

    rows: List[int] = []
    cols: List[int] = []
    wts: List[float] = []
    row_sums = np.zeros(dst_q.shape[0], dtype=np.float64)

    for d in range(dst_q.shape[0]):
        if not dst_ok[d]:
            continue
        cands = candidate_src_indices(dst_q[d], src_bb, periodic=periodic)
        dst_ring = unwrap_quad_lons(dst_q[d])
        for s in cands:
            a_src = float(src_area[s])
            if a_src <= 0.0:
                continue
            a_ov = _overlap_area_rings(dst_ring, src_q[s])
            if a_ov <= 0.0:
                continue
            w_cell = a_ov / a_src
            w_node = w_cell / 3.0
            i0, i1, i2 = int(tri[s, 0]), int(tri[s, 1]), int(tri[s, 2])
            for node in (i0, i1, i2):
                rows.append(d)
                cols.append(node)
                wts.append(w_node)
            row_sums[d] += w_cell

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
        "backend": "numpy_tin_conservative",
        "geometry": "tin_triangle_spherical",
        "extrap_value": extrap_value,
        "node_split": "equal_third",
    }
    return row, col, weight, meta_extra
