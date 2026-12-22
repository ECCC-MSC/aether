"""ORCA/tripole (grtyp O) lon/lat ↔ index math — georef ``GeoRef_Type_O`` port.

Algorithm: k-nearest mesh seeds → ``WithinCell`` (barycentric) → ``Vertex_Map``
for fractional indices; ``VertexValS`` for XY→LL bilinear sample of 2D axes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np

from aether.bary import bary_inside
from aether.constants import O_KD_SUBSAMPLE_MIN, O_N_NEAR
from aether.grids._common import kd_workers
from aether.rpn_grids import wrap_longitude

_TINY = 1e-10
# Subsample large ORCA meshes (2D stride). step=2 keeps WithinCell hits on CI O;
# step≥3 needs neighborhood expand and is not used by default.


@dataclass(frozen=True)
class OKdTree:
    """Unit-sphere KD tree for O seeds, optionally on a 2D-strided subset."""

    tree: Any  # scipy.spatial.cKDTree
    flat_idx: Optional[np.ndarray] = None  # None → identity (full mesh)
    step: int = 1


def _o_kd_step(n_mesh: int) -> int:
    """Mesh stride for the seed KD tree (``AETHER_O_KD_STEP`` overrides)."""
    raw = os.environ.get("AETHER_O_KD_STEP", "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return 2 if n_mesh >= O_KD_SUBSAMPLE_MIN else 1


def _mesh_xyz(lon_g: np.ndarray, lat_g: np.ndarray) -> np.ndarray:
    lo_r = np.deg2rad(lon_g.ravel())
    la_r = np.deg2rad(lat_g.ravel())
    cl = np.cos(la_r)
    return np.column_stack([cl * np.cos(lo_r), cl * np.sin(lo_r), np.sin(la_r)])


# Shared implementation (georef Bary_Get / WithinCell).
_bary_inside = bary_inside


def within_cell(
    lon_q: float,
    lat_q: float,
    lon_c: np.ndarray,
    lat_c: np.ndarray,
) -> Tuple[bool, np.ndarray, np.ndarray]:
    """georef ``GeoRef_WithinCell`` on four corners (lon/lat each length 4).

    Returns ``(inside, pts_lon, pts_lat)`` with dateline-adjusted corner copies.
    """
    plon = np.asarray(lon_c, dtype=np.float64).copy()
    plat = np.asarray(lat_c, dtype=np.float64).copy()
    if lon_q > 90.0:
        plon = np.where(plon < 0.0, plon + 360.0, plon)
    elif lon_q < -90.0:
        plon = np.where(plon > 0.0, plon - 360.0, plon)
    t0 = _bary_inside(
        lon_q, lat_q, plon[0], plat[0], plon[1], plat[1], plon[2], plat[2]
    )
    t1 = _bary_inside(
        lon_q, lat_q, plon[0], plat[0], plon[2], plat[2], plon[3], plat[3]
    )
    return bool(t0 or t1), plon, plat


def vertex_map(
    plon: np.ndarray,
    plat: np.ndarray,
    lon_q: float,
    lat_q: float,
) -> Tuple[float, float]:
    """georef ``Vertex_Map`` — map query into unit cell local (lx, ly).

    Corner order: L0(0,0), L1(0,1), L2(1,1), L3(1,0).
    """
    p0x, p0y = float(plon[0]), float(plat[0])
    p1x, p1y = float(plon[1]), float(plat[1])
    p2x, p2y = float(plon[2]), float(plat[2])
    p3x, p3y = float(plon[3]), float(plat[3])
    if p0y == p1y:
        p0y -= 1e-5
    if p0x == p3x:
        p0x -= 1e-5

    wydy = (lat_q - p0y) / (p0y - p1y)
    y3dy = (p3y - p0y) / (p0y - p1y)
    y2dy = (p2y - p0y) / (p0y - p1y)
    wxdx = (lon_q - p0x) / (p0x - p3x)
    x1dx = (p1x - p0x) / (p0x - p3x)
    x2dx = (p2x - p0x) / (p0x - p3x)
    wxy = lon_q * lat_q
    xy0 = p0x * p0y
    xy1 = p1x * p1y
    xy2 = p2x * p2y
    xy3 = p3x * p3y

    ax = (lon_q - p0x) + (p1x - p0x) * wydy
    a3x = (p3x - p0x) + (p1x - p0x) * y3dy
    a2x = (p2x - p0x) + (p1x - p0x) * y2dy
    ay = (lat_q - p0y) + (p3y - p0y) * wxdx
    a1y = (p1y - p0y) + (p3y - p0y) * x1dx
    a2y = (p2y - p0y) + (p3y - p0y) * x2dx
    bx = wxy - xy0 + (xy1 - xy0) * wydy
    b3x = xy3 - xy0 + (xy1 - xy0) * y3dy
    b2x = xy2 - xy0 + (xy1 - xy0) * y2dy
    by = wxy - xy0 + (xy3 - xy0) * wxdx
    b1y = xy1 - xy0 + (xy3 - xy0) * x1dx
    b2y = xy2 - xy0 + (xy3 - xy0) * x2dx

    if a3x == 0.0 or a1y == 0.0:
        return float("nan"), float("nan")
    ax /= a3x
    ay /= a1y
    a2x /= a3x
    a2y /= a1y
    den_x = b2x - b3x * a2x
    den_y = b2y - b1y * a2y
    if den_x == 0.0 or den_y == 0.0:
        return float("nan"), float("nan")
    lx = ax + (1.0 - a2x) * (bx - b3x * ax) / den_x
    ly = ay + (1.0 - a2y) * (by - b1y * ay) / den_y
    return float(lx), float(ly)


def vertex_val_s(
    data: np.ndarray,
    x: float,
    y: float,
    *,
    geo: bool = True,
) -> float:
    """georef ``VertexValS`` bilinear sample of 2D ``(nj, ni)`` field."""
    data = np.asarray(data, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError("vertex_val_s expects 2D (nj, ni) data")
    nj, ni = data.shape
    if geo:
        x = float(np.clip(x, 0.0, float(ni - 1)))
        y = float(np.clip(y, 0.0, float(nj - 1)))
    if x > ni - 1 or y > nj - 1 or x < 0.0 or y < 0.0:
        return 0.0
    i = int(x)
    j = int(y)
    fx = x - i
    fy = y - j
    i1 = min(i + 1, ni - 1)
    j1 = min(j + 1, nj - 1)
    c0 = float(data[j, i])
    c1 = float(data[j, i1])
    c3 = float(data[j1, i])
    c2 = float(data[j1, i1])
    if fx > _TINY:
        if geo:
            d = c0 - c1
            if d >= 180.0:
                c1 += 360.0
            elif d < -180.0:
                c1 -= 360.0
            d = c3 - c2
            if d >= 180.0:
                c2 += 360.0
            elif d < -180.0:
                c2 -= 360.0
        c0 = c0 + (c1 - c0) * fx
        c3 = c3 + (c2 - c3) * fx
    if fy > _TINY:
        if geo:
            d = c0 - c3
            if d >= 180.0:
                c3 += 360.0
            elif d < -180.0:
                c3 -= 360.0
        c0 = c0 + (c3 - c0) * fy
    return c0


def nearest_seeds(
    lon_grid: np.ndarray,
    lat_grid: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    *,
    k: int = O_N_NEAR,
    tree=None,
) -> np.ndarray:
    """k nearest flat mesh indices (georef-style lon/lat distance with wrap).

    Uses a unit-sphere KD tree for the seed shortlist (same as aether
    curvilinear paths); order is distance-sorted like ``GeoRef_Nearest``.
    Pass a cached :class:`OKdTree` (or raw ``cKDTree``) to avoid rebuilds.
    """
    lon_g = wrap_longitude(np.asarray(lon_grid, dtype=np.float64))
    lat_g = np.asarray(lat_grid, dtype=np.float64)
    if lon_g.shape != lat_g.shape or lon_g.ndim != 2:
        raise ValueError("lon_grid/lat_grid must be matching 2D arrays")
    lon_q = wrap_longitude(np.asarray(lon, dtype=np.float64))
    lat_q = np.asarray(lat, dtype=np.float64)
    n = int(lon_q.size)
    k = max(1, min(int(k), lon_g.size))

    okd: Optional[OKdTree] = None
    raw_tree = tree
    if isinstance(tree, OKdTree):
        okd = tree
        raw_tree = tree.tree
    elif tree is None:
        okd = build_o_kdtree(lon_g, lat_g)
        raw_tree = okd.tree

    _dist, idx = raw_tree.query(
        _mesh_xyz(lon_q, lat_q), k=k, workers=kd_workers()
    )
    if k == 1:
        idx = idx.reshape(-1, 1)
    idx = np.asarray(idx, dtype=np.int64).reshape(n, k)
    if okd is not None and okd.flat_idx is not None:
        idx = okd.flat_idx[idx]
    return idx


def build_o_kdtree(
    lon_grid: np.ndarray,
    lat_grid: np.ndarray,
    *,
    step: Optional[int] = None,
) -> OKdTree:
    """Build the unit-sphere KD tree used by :func:`nearest_seeds`.

    Large meshes use a 2D-strided subset (default step 2) and SciPy
    ``balanced_tree=False`` / ``compact_nodes=False`` for faster construction.
    Seeds still map back to full-mesh flat indices for WithinCell.
    """
    from scipy.spatial import cKDTree

    lon_g = wrap_longitude(np.asarray(lon_grid, dtype=np.float64))
    lat_g = np.asarray(lat_grid, dtype=np.float64)
    if lon_g.shape != lat_g.shape or lon_g.ndim != 2:
        raise ValueError("lon_grid/lat_grid must be matching 2D arrays")
    ny, nx = lon_g.shape
    n_mesh = int(lon_g.size)
    if step is None:
        step = _o_kd_step(n_mesh)
    step = max(1, int(step))

    flat_idx: Optional[np.ndarray] = None
    if step > 1:
        lon_s = lon_g[::step, ::step]
        lat_s = lat_g[::step, ::step]
        jj, ii = np.mgrid[0 : lon_s.shape[0], 0 : lon_s.shape[1]]
        # Map subsample local (j,i) back to full-mesh flat indices.
        jj = jj * step
        ii = ii * step
        flat_idx = (jj * nx + ii).ravel().astype(np.int64)
        xyz = _mesh_xyz(lon_s, lat_s)
    else:
        xyz = _mesh_xyz(lon_g, lat_g)

    tree = cKDTree(xyz, balanced_tree=False, compact_nodes=False)
    return OKdTree(tree=tree, flat_idx=flat_idx, step=step)


def _cell_corners(
    lon_flat: np.ndarray,
    lat_flat: np.ndarray,
    nx: int,
    n_mesh: int,
    idx: int,
    dx: int,
    dy: int,
    *,
    ny: Optional[int] = None,
    bdy: Optional[Any] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Four flat indices for the quad at offset (dx, dy) from seed ``idx``."""
    # Matching GeoRef_LL2XY_O WithinCell argument order for each (dx, dy).
    # Relative (di, dj) from seed for corners L0..L3.
    if dx == -1 and dy == -1:
        rel = ((-1, -1), (-1, 0), (0, 0), (0, -1))
    elif dx == 0 and dy == -1:
        rel = ((0, -1), (0, 0), (1, 0), (1, -1))
    elif dx == -1 and dy == 0:
        rel = ((-1, 0), (-1, 1), (0, 1), (0, 0))
    else:  # dx == 0 and dy == 0
        rel = ((0, 0), (0, 1), (1, 1), (1, 0))

    i0 = int(idx) % int(nx)
    j0 = int(idx) // int(nx)
    ny_g = int(ny) if ny is not None else int(n_mesh // nx)
    use_bdy = bdy is not None and getattr(bdy, "active", False)
    ids: list[int] = []
    if use_bdy:
        from aether.ocean_bdy import ocean_neighbor

        for di, dj in rel:
            ii, jj = ocean_neighbor(i0, j0, di, dj, nx, ny_g, bdy)
            ids.append(jj * nx + ii)
    else:
        for di, dj in rel:
            ii, jj = i0 + di, j0 + dj
            flat = jj * nx + ii
            if ii < 0 or ii >= nx or jj < 0 or jj >= ny_g or flat < 0 or flat >= n_mesh:
                return None
            ids.append(flat)
    plon = np.array([lon_flat[i] for i in ids], dtype=np.float64)
    plat = np.array([lat_flat[i] for i in ids], dtype=np.float64)
    return plon, plat


def o_ll_to_xy_from_seeds(
    lon_grid: np.ndarray,
    lat_grid: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    seeds: np.ndarray,
    *,
    bdy: Optional[Any] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fractional indices from precomputed nearest flat indices ``(n, k)``."""
    lon_g = wrap_longitude(np.asarray(lon_grid, dtype=np.float64))
    lat_g = np.asarray(lat_grid, dtype=np.float64)
    if lon_g.ndim != 2 or lon_g.shape != lat_g.shape:
        raise ValueError("lon_grid/lat_grid must be matching 2D arrays")
    ny, nx = lon_g.shape
    lon_flat = lon_g.ravel()
    lat_flat = lat_g.ravel()
    n_mesh = int(lon_flat.size)

    lon_q = wrap_longitude(np.asarray(lon, dtype=np.float64))
    lat_q = np.asarray(lat, dtype=np.float64)
    out_shape = lon_q.shape
    lon_r = lon_q.ravel()
    lat_r = lat_q.ravel()
    n = int(lon_r.size)
    seeds_a = np.asarray(seeds, dtype=np.int64).reshape(n, -1)

    fx = np.full(n, np.nan, dtype=np.float64)
    fy = np.full(n, np.nan, dtype=np.float64)
    offsets = ((-1, -1), (0, -1), (-1, 0), (0, 0))

    for d in range(n):
        lq = float(lon_r[d])
        aq = float(lat_r[d])
        found = False
        for s in range(seeds_a.shape[1]):
            idx = int(seeds_a[d, s])
            if idx < 0 or idx >= n_mesh:
                continue
            for dx, dy in offsets:
                corners = _cell_corners(
                    lon_flat,
                    lat_flat,
                    nx,
                    n_mesh,
                    idx,
                    dx,
                    dy,
                    ny=ny,
                    bdy=bdy,
                )
                if corners is None:
                    continue
                plon0, plat0 = corners
                inside, plon, plat = within_cell(lq, aq, plon0, plat0)
                if not inside:
                    continue
                xx, yy = vertex_map(plon, plat, lq, aq)
                if not (np.isfinite(xx) and np.isfinite(yy)):
                    continue
                j = idx // nx
                i = idx - j * nx
                fx[d] = xx + float(i + dx)
                fy[d] = yy + float(j + dy)
                found = True
                break
            if found:
                break

    return fx.reshape(out_shape), fy.reshape(out_shape)


def o_ll_to_xy(
    lon_grid: np.ndarray,
    lat_grid: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    *,
    k: int = O_N_NEAR,
) -> Tuple[np.ndarray, np.ndarray]:
    """georef ``GeoRef_LL2XY_O`` — Lon/Lat → fractional grid indices."""
    seeds = nearest_seeds(lon_grid, lat_grid, lon, lat, k=k)
    return o_ll_to_xy_from_seeds(lon_grid, lat_grid, lon, lat, seeds)


def o_xy_to_ll(
    lon_grid: np.ndarray,
    lat_grid: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """georef ``GeoRef_XY2LL_O`` — fractional indices → Lon/Lat (vectorized)."""
    lon_g = wrap_longitude(np.asarray(lon_grid, dtype=np.float64))
    lat_g = np.asarray(lat_grid, dtype=np.float64)
    x_a = np.asarray(x, dtype=np.float64)
    y_a = np.asarray(y, dtype=np.float64)
    if x_a.shape != y_a.shape:
        raise ValueError("x/y shape mismatch")
    nj, ni = lon_g.shape
    x_c = np.clip(x_a, 0.0, float(ni - 1))
    y_c = np.clip(y_a, 0.0, float(nj - 1))
    i0 = np.floor(x_c).astype(np.int64)
    j0 = np.floor(y_c).astype(np.int64)
    fx = x_c - i0
    fy = y_c - j0
    i1 = np.minimum(i0 + 1, ni - 1)
    j1 = np.minimum(j0 + 1, nj - 1)

    def _sample(data: np.ndarray, *, geo_lon: bool) -> np.ndarray:
        c00 = data[j0, i0]
        c10 = data[j0, i1]
        c01 = data[j1, i0]
        c11 = data[j1, i1]
        if geo_lon:
            d = c00 - c10
            c10 = np.where(d >= 180.0, c10 + 360.0, c10)
            c10 = np.where(d < -180.0, c10 - 360.0, c10)
            d = c01 - c11
            c11 = np.where(d >= 180.0, c11 + 360.0, c11)
            c11 = np.where(d < -180.0, c11 - 360.0, c11)
        top = np.where(fx > _TINY, c00 + (c10 - c00) * fx, c00)
        bot = np.where(fx > _TINY, c01 + (c11 - c01) * fx, c01)
        if geo_lon:
            d = top - bot
            bot = np.where(d >= 180.0, bot + 360.0, bot)
            bot = np.where(d < -180.0, bot - 360.0, bot)
        return np.where(fy > _TINY, top + (bot - top) * fy, top)

    out_lon = _sample(lon_g, geo_lon=True)
    out_lat = _sample(lat_g, geo_lon=True)
    return wrap_longitude(out_lon), out_lat
