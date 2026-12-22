"""Ocean O/X mesh-local UV bases (cstintrp ``get_delta_xyz`` / ``di3d`` ``dj3d``).

Grid UU/VV are components along local i/j unit vectors on the unit sphere.
Convert to meteorological speed/direction via EN projection + LABG UV2WD.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import numpy as np

from aether.grids._o_math import _mesh_xyz
from aether.ocean_bdy import OceanBdy, ocean_neighbor
from aether.rpn_grids import wrap_longitude

if TYPE_CHECKING:
    from aether.grid import Grid

_EPS = 1e-14
_CACHE_KEY = "_dij_xyz"
_DIJ_AT_LL_CACHE = "_dij_at_ll_cache"


def _en_bases(lon: np.ndarray, lat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Geographic east / north unit vectors, shape ``(ny, nx, 3)``."""
    lon_r = np.deg2rad(np.asarray(lon, dtype=np.float64))
    lat_r = np.deg2rad(np.asarray(lat, dtype=np.float64))
    slat, clat = np.sin(lat_r), np.cos(lat_r)
    slon, clon = np.sin(lon_r), np.cos(lon_r)
    di = np.stack((-slon, clon, np.zeros_like(slon)), axis=-1)
    dj = np.stack((-slat * clon, -slat * slon, clat), axis=-1)
    return di, dj


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > _EPS, v / n, v)


def mesh_bases_dij(grid: "Grid") -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(di, dj)`` unit bases shaped ``(ny, nx, 3)``.

    Ports cstintrp ``get_delta_xyz``. Tiny or 1-D meshes fall back to EN.
    Cached on ``grid.attrs['_dij_xyz']`` as ``(fp, di, dj)``.
    """
    fp = grid.fingerprint()
    cached = grid.attrs.get(_CACHE_KEY)
    if cached is not None and cached[0] == fp:
        return cached[1], cached[2]

    lon = np.asarray(grid.lon, dtype=np.float64)
    lat = np.asarray(grid.lat, dtype=np.float64)
    ny, nx = int(grid.ny), int(grid.nx)

    if nx < 3 or ny < 3:
        di, dj = _en_bases(lon, lat)
        grid.attrs[_CACHE_KEY] = (fp, di, dj)
        return di, dj

    t3d = _mesh_xyz(lon, lat).reshape(ny, nx, 3)
    bdy = OceanBdy.from_attrs(grid.attrs)
    use_bdy = bdy.active

    # Face diffs along i: faces[j, k] between T(k-1) and T(k), k=0..nx (0-based)
    faces_i = np.zeros((ny, nx + 1, 3), dtype=np.float64)
    faces_i[:, 1:nx, :] = np.diff(t3d, axis=1)
    if use_bdy:
        for j in range(ny):
            i0, j0 = ocean_neighbor(0, j, -1, 0, nx, ny, bdy)
            faces_i[j, 0] = t3d[j, 0] - t3d[j0, i0]
            i1, j1 = ocean_neighbor(nx - 1, j, 1, 0, nx, ny, bdy)
            faces_i[j, nx] = t3d[j1, i1] - t3d[j, nx - 1]
    else:
        faces_i[:, 0] = 2.0 * faces_i[:, 1] - faces_i[:, 2]
        faces_i[:, nx] = 2.0 * faces_i[:, nx - 1] - faces_i[:, nx - 2]

    di = _normalize(0.5 * (faces_i[:, 1:, :] + faces_i[:, :-1, :]))

    faces_j = np.zeros((ny + 1, nx, 3), dtype=np.float64)
    faces_j[1:ny, :, :] = np.diff(t3d, axis=0)
    if use_bdy:
        for i in range(nx):
            i0, j0 = ocean_neighbor(i, 0, 0, -1, nx, ny, bdy)
            faces_j[0, i] = t3d[0, i] - t3d[j0, i0]
            i1, j1 = ocean_neighbor(i, ny - 1, 0, 1, nx, ny, bdy)
            faces_j[ny, i] = t3d[j1, i1] - t3d[ny - 1, i]
    else:
        faces_j[0] = 2.0 * faces_j[1] - faces_j[2]
        faces_j[ny] = 2.0 * faces_j[ny - 1] - faces_j[ny - 2]

    dj = 0.5 * (faces_j[1:, :, :] + faces_j[:-1, :, :])
    # Gram–Schmidt vs di
    proj = np.sum(dj * di, axis=-1, keepdims=True)
    dj = _normalize(dj - proj * di)

    grid.attrs[_CACHE_KEY] = (fp, di, dj)
    return di, dj


def sample_dij(
    di: np.ndarray,
    dj: np.ndarray,
    fx: np.ndarray,
    fy: np.ndarray,
    *,
    periodic_lon: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Bilinear sample of ``di``/``dj`` at fractional indices; re-normalize."""
    ny, nx = di.shape[:2]
    fx = np.asarray(fx, dtype=np.float64)
    fy = np.asarray(fy, dtype=np.float64)
    shape = fx.shape
    finite = np.isfinite(fx) & np.isfinite(fy)
    fx = np.where(finite, fx, 0.0)
    fy = np.where(finite, fy, 0.0)

    if periodic_lon:
        i0 = np.floor(fx).astype(np.int64)
        tx = fx - i0.astype(np.float64)
        i0 = np.mod(i0, nx)
        i1 = np.mod(i0 + 1, nx)
    else:
        fx_c = np.clip(fx, 0.0, max(nx - 1, 0) - 1e-12)
        i0 = np.floor(fx_c).astype(np.int64)
        tx = fx_c - i0.astype(np.float64)
        i0 = np.clip(i0, 0, max(nx - 2, 0))
        i1 = np.minimum(i0 + 1, nx - 1)

    fy_c = np.clip(fy, 0.0, max(ny - 1, 0) - 1e-12)
    j0 = np.floor(fy_c).astype(np.int64)
    ty = fy_c - j0.astype(np.float64)
    j0 = np.clip(j0, 0, max(ny - 2, 0))
    j1 = np.minimum(j0 + 1, ny - 1)

    w00 = (1.0 - tx) * (1.0 - ty)
    w10 = tx * (1.0 - ty)
    w01 = (1.0 - tx) * ty
    w11 = tx * ty

    def _blend(field: np.ndarray) -> np.ndarray:
        out = (
            field[j0, i0] * w00[..., None]
            + field[j1, i0] * w01[..., None]
            + field[j0, i1] * w10[..., None]
            + field[j1, i1] * w11[..., None]
        )
        return _normalize(out).reshape(shape + (3,))

    return _blend(di), _blend(dj)


def _is_grid_nodes(grid: "Grid", lat: np.ndarray, lon: np.ndarray) -> bool:
    """True when ``lat``/``lon`` are this grid's cell-centre nodes."""
    glat = np.asarray(grid.lat, dtype=np.float64)
    glon = np.asarray(grid.lon, dtype=np.float64)
    lat_a = np.asarray(lat, dtype=np.float64)
    lon_a = np.asarray(lon, dtype=np.float64)
    if lat_a.shape != glat.shape or lon_a.shape != glon.shape:
        return False
    if np.shares_memory(lat_a, glat) and np.shares_memory(lon_a, glon):
        return True
    if not np.array_equal(lat_a, glat):
        return False
    return np.array_equal(wrap_longitude(lon_a), wrap_longitude(glon))


def _foreign_ll_cache_key(lat: np.ndarray, lon: np.ndarray) -> tuple:
    """Cheap fingerprint for a dest lon/lat mesh (avoid full-field stats)."""
    lat_a = np.asarray(lat, dtype=np.float64)
    lon_a = np.asarray(lon, dtype=np.float64)
    n = int(lat_a.size)
    if n == 0:
        return (lat_a.shape, 0)
    flat_la = lat_a.ravel()
    flat_lo = lon_a.ravel()
    mid = n // 2
    return (
        lat_a.shape,
        n,
        float(flat_la[0]),
        float(flat_la[mid]),
        float(flat_la[-1]),
        float(flat_lo[0]),
        float(flat_lo[mid]),
        float(flat_lo[-1]),
    )


def _dij_at_ll(
    grid: "Grid", lat: np.ndarray, lon: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample mesh bases at geographic points (via ``ll_to_xy``).

    When ``lat``/``lon`` are the grid's own nodes, return cell-centre bases
    and skip O-grid locate. Foreign dest meshes cache sampled ``(di, dj)`` on
    ``grid.attrs`` keyed by dest fingerprint + shape so warm O UV applies
    (e.g. O025→eORCA12) skip the ~15M locate.
    """
    di, dj = mesh_bases_dij(grid)
    lon = wrap_longitude(np.asarray(lon, dtype=np.float64))
    lat = np.asarray(lat, dtype=np.float64)
    if _is_grid_nodes(grid, lat, lon):
        return di, dj

    dest_key = _foreign_ll_cache_key(lat, lon)
    src_fp = grid.fingerprint()
    cached = grid.attrs.get(_DIJ_AT_LL_CACHE)
    if (
        cached is not None
        and cached[0] == src_fp
        and cached[1] == dest_key
        and cached[2].shape == lat.shape + (3,)
    ):
        return cached[2], cached[3]

    fx, fy = grid.ll_to_xy(lon, lat)
    periodic = bool(grid.lon_periodic()) or OceanBdy.from_attrs(grid.attrs).webdy
    di_s, dj_s = sample_dij(di, dj, fx, fy, periodic_lon=periodic)
    grid.attrs[_DIJ_AT_LL_CACHE] = (src_fp, dest_key, di_s, dj_s)
    return di_s, dj_s


def o_uv2wd(
    grid: "Grid",
    uu: np.ndarray,
    vv: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    *,
    di: Optional[np.ndarray] = None,
    dj: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """O/X grid UU/VV → meteorological speed / direction.

    Pass pre-sampled ``di``/``dj`` (same shape as ``lat``/``lon``) to skip
    locate when compacting finite dest samples against a warm full-mesh cache.
    """
    from aether.uv import _labg_uv2wd, _xyz_to_uv

    uu = np.asarray(uu, dtype=np.float64)
    vv = np.asarray(vv, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    lon = wrap_longitude(np.asarray(lon, dtype=np.float64))
    if di is None or dj is None:
        di, dj = _dij_at_ll(grid, lat, lon)
    else:
        di = np.asarray(di, dtype=np.float64)
        dj = np.asarray(dj, dtype=np.float64)
    # Mojo compact path when samples are 1-D (warm finite gather).
    if uu.ndim == 1 and di.ndim == 2 and di.shape[-1] == 3:
        try:
            from aether import _mojo

            if _mojo.available() and hasattr(_mojo, "o_uv2wd_compact"):
                return _mojo.o_uv2wd_compact(uu, vv, lon, lat, di, dj)
        except Exception:  # noqa: BLE001 — NumPy fallback
            pass
    xyz = uu[..., None] * di + vv[..., None] * dj
    ue, vn = _xyz_to_uv(xyz, lon, lat)
    return _labg_uv2wd(ue, vn)


def o_wd2uv(
    grid: "Grid",
    spd: np.ndarray,
    direction: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    *,
    di: Optional[np.ndarray] = None,
    dj: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Meteorological speed / direction → O/X grid UU/VV.

    Pass pre-sampled ``di``/``dj`` to avoid re-locate on compact samples.
    """
    from aether.uv import _labg_wd2uv, _uv_to_xyz

    spd = np.asarray(spd, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    lon = wrap_longitude(np.asarray(lon, dtype=np.float64))
    if di is None or dj is None:
        di, dj = _dij_at_ll(grid, lat, lon)
    else:
        di = np.asarray(di, dtype=np.float64)
        dj = np.asarray(dj, dtype=np.float64)
    if spd.ndim == 1 and di.ndim == 2 and di.shape[-1] == 3:
        try:
            from aether import _mojo

            if _mojo.available() and hasattr(_mojo, "o_wd2uv_compact"):
                return _mojo.o_wd2uv_compact(spd, direction, lon, lat, di, dj)
        except Exception:  # noqa: BLE001 — NumPy fallback
            pass
    ue, vn = _labg_wd2uv(spd, direction)
    xyz = _uv_to_xyz(ue, vn, lon, lat)
    uu = np.sum(xyz * di, axis=-1)
    vv = np.sum(xyz * dj, axis=-1)
    return uu, vv
