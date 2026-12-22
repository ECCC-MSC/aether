"""Vertical transect: geodesic (default) or Bresenham cell walk."""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np
import xarray as xr

from aether._field2d import (
    EARTH_RADIUS_M,
    grid_from_field,
    grtyp,
    horizontal_dims,
)
from aether.build import apply_weights
from aether.errors import GridError
from aether.grid import Grid
from aether.methods import Extrap, Method
from aether.vectorized import build_stencil_vectorized
from aether.weights import Weights

_VERTICAL_DIMS: Tuple[str, ...] = ("vertical", "level", "lev", "hybrid", "pres")
_EARTH_RADIUS_M = EARTH_RADIUS_M
_Shape = Union[Tuple[int, int], Sequence[int]]


def bresenham_line(
    i0: int,
    j0: int,
    i1: int,
    j1: int,
    *,
    shape: Optional[_Shape] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Integer column/row indices along the grid line, inclusive endpoints.

    ``i`` is the x-like column (``nx``), ``j`` is the y-like row (``ny``) —
    the same convention as MapLibre picks and :meth:`Grid.ll_to_xy`.
    8-connected. ``shape=(ny, nx)`` drops cells outside the mesh.
    """
    i0 = int(i0)
    j0 = int(j0)
    i1 = int(i1)
    j1 = int(j1)
    di = abs(i1 - i0)
    dj = abs(j1 - j0)
    si = 1 if i0 < i1 else -1
    sj = 1 if j0 < j1 else -1
    err = di - dj
    i = i0
    j = j0
    cols: list[int] = []
    rows: list[int] = []
    while True:
        cols.append(i)
        rows.append(j)
        if i == i1 and j == j1:
            break
        e2 = err * 2
        if e2 > -dj:
            err -= dj
            i += si
        if e2 < di:
            err += di
            j += sj
    i_out = np.asarray(cols, dtype=np.int64)
    j_out = np.asarray(rows, dtype=np.int64)
    if shape is None:
        return i_out, j_out
    if len(shape) != 2:
        raise GridError("shape must be (ny, nx)", shape=tuple(shape))
    ny, nx = int(shape[0]), int(shape[1])
    ok = (i_out >= 0) & (i_out < nx) & (j_out >= 0) & (j_out < ny)
    i_out = i_out[ok]
    j_out = j_out[ok]
    if i_out.size < 1:
        raise GridError(
            "Bresenham line is entirely off-grid",
            shape=(ny, nx),
        )
    return i_out, j_out


def _as_index(value: Any, *, name: str) -> int:
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size != 1 or not np.isfinite(arr[0]):
        raise GridError(f"{name} must be a finite index")
    return int(np.rint(arr[0]))


def _as_float(value: Any, *, name: str) -> float:
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size != 1 or not np.isfinite(arr[0]):
        raise GridError(f"{name} must be a finite number")
    return float(arr[0])


def _horizontal_dims(da: xr.DataArray) -> Tuple[str, str]:
    return horizontal_dims(da)


def _vertical_dim(da: xr.DataArray, explicit: Optional[str]) -> str:
    if explicit is not None:
        name = str(explicit)
        if name not in da.dims:
            raise GridError(
                "requested vertical dim is missing",
                shape=tuple(da.dims),
            )
        if int(da.sizes[name]) <= 1:
            raise GridError(
                "no multi-level vertical axis",
                shape=tuple(int(da.sizes[d]) for d in da.dims),
            )
        return name
    for name in _VERTICAL_DIMS:
        if name in da.dims and int(da.sizes[name]) > 1:
            return name
    raise GridError(
        "no multi-level vertical axis",
        shape=tuple(int(da.sizes[d]) for d in da.dims),
    )


def _grtyp(da: xr.DataArray) -> str:
    return grtyp(da)


def _has_stacked_u(da: xr.DataArray) -> bool:
    names = set(da.coords)
    names.update(da.attrs.get("coordinates", "").split())
    return "rotated_pole_yin" in names and "rotated_pole_yang" in names


def _refuse_topology(da: xr.DataArray, ny: int, *, method: str) -> None:
    grtyp = _grtyp(da)
    if _has_stacked_u(da) or grtyp == "U":
        raise GridError(
            "transect refuses stacked Yin-Yang U; open one panel (subgrid='yin')",
            grtyp="U",
        )
    if grtyp in {"RG", "M"}:
        raise GridError(
            "transect is structured 2-D index space only",
            grtyp=grtyp,
        )
    if grtyp == "O" and method != "geodesic":
        raise GridError(
            "Bresenham transect refuses O (tripole fold); use method='geodesic'",
            grtyp="O",
        )
    if grtyp == "Y" and ny <= 1:
        raise GridError(
            "transect refuses 1-D Y point lists",
            grtyp="Y",
            shape=(ny,),
        )


def _in_grid(i: int, j: int, ny: int, nx: int, *, name: str) -> None:
    if i < 0 or i >= nx or j < 0 or j >= ny:
        raise GridError(
            f"{name} is off-grid",
            shape=(ny, nx),
        )


def _grid_from_field(da: xr.DataArray) -> Grid:
    return grid_from_field(da)


def _lonlat_to_xyz(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    lon_r = np.deg2rad(np.asarray(lon, dtype=np.float64))
    lat_r = np.deg2rad(np.asarray(lat, dtype=np.float64))
    cl = np.cos(lat_r)
    return np.stack((cl * np.cos(lon_r), cl * np.sin(lon_r), np.sin(lat_r)), axis=-1)


def _xyz_to_lonlat(xyz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    x = xyz[..., 0]
    y = xyz[..., 1]
    z = xyz[..., 2]
    hyp = np.hypot(x, y)
    nrm = np.sqrt(x * x + y * y + z * z)
    lon = np.rad2deg(np.arctan2(y, x))
    lat = np.rad2deg(np.arctan2(z, hyp))
    ok = nrm > 0.0
    lon = np.where(ok, lon, np.nan)
    lat = np.where(ok, lat, np.nan)
    lon = (lon + 180.0) % 360.0 - 180.0
    return lon, lat


def great_circle_lonlat(
    lon0: float,
    lat0: float,
    lon1: float,
    lat1: float,
    n: int,
    *,
    radius_m: float = _EARTH_RADIUS_M,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equal-arc samples on the sphere, inclusive endpoints.

    Returns ``(lon, lat, distance_m)`` length ``n`` (``n >= 2``).
    """
    n = int(n)
    if n < 2:
        raise GridError("great-circle transect needs n >= 2")
    a = _lonlat_to_xyz(np.asarray(lon0), np.asarray(lat0)).reshape(-1)
    b = _lonlat_to_xyz(np.asarray(lon1), np.asarray(lat1)).reshape(-1)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-15 or nb < 1e-15:
        raise GridError("great-circle endpoints must be finite lon/lat")
    a = a / na
    b = b / nb
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    omega = float(np.arccos(dot))
    t = np.linspace(0.0, 1.0, n)
    if omega < 1e-12:
        xyz = np.repeat(a[None, :], n, axis=0)
        dist = np.zeros(n, dtype=np.float64)
    else:
        so = np.sin(omega)
        xyz = (
            np.sin((1.0 - t)[:, None] * omega) * a + np.sin(t[:, None] * omega) * b
        ) / so
        xyz = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
        dist = t * omega * float(radius_m)
    lon, lat = _xyz_to_lonlat(xyz)
    return lon.astype(np.float64), lat.astype(np.float64), dist


def _haversine_m(lon0: float, lat0: float, lon1: float, lat1: float) -> float:
    a = _lonlat_to_xyz(lon0, lat0).reshape(-1)
    b = _lonlat_to_xyz(lon1, lat1).reshape(-1)
    a = a / max(float(np.linalg.norm(a)), 1e-15)
    b = b / max(float(np.linalg.norm(b)), 1e-15)
    omega = float(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0)))
    return omega * _EARTH_RADIUS_M


def _default_n(
    grid: Grid,
    lon0: float,
    lat0: float,
    lon1: float,
    lat1: float,
    nx: int,
    ny: int,
) -> int:
    arc = _haversine_m(lon0, lat0, lon1, lat1)
    i0 = min(0.5, max(nx - 1.0, 0.0))
    j0 = min(0.5, max(ny - 1.0, 0.0))
    i1 = min(i0 + 1.0, max(nx - 1.0, 0.0))
    j1 = min(j0 + 1.0, max(ny - 1.0, 0.0))
    lon_a, lat_a = grid.xy_to_ll(np.array([i0]), np.array([j0]))
    lon_b, lat_b = grid.xy_to_ll(np.array([i1]), np.array([j0]))
    lon_c, lat_c = grid.xy_to_ll(np.array([i0]), np.array([j1]))
    ds_i = _haversine_m(
        float(np.ravel(lon_a)[0]),
        float(np.ravel(lat_a)[0]),
        float(np.ravel(lon_b)[0]),
        float(np.ravel(lat_b)[0]),
    )
    ds_j = _haversine_m(
        float(np.ravel(lon_a)[0]),
        float(np.ravel(lat_a)[0]),
        float(np.ravel(lon_c)[0]),
        float(np.ravel(lat_c)[0]),
    )
    spaced = [x for x in (ds_i, ds_j) if x > 1.0]
    ds = min(spaced) if spaced else max(ds_i, ds_j, 1.0)
    cap = max(int(nx), int(ny), 2)
    n = int(np.ceil(arc / ds)) + 1 if ds > 0 else cap
    return int(np.clip(n, 2, cap))


def _endpoints(
    da: xr.DataArray,
    *,
    i0: Optional[Any],
    j0: Optional[Any],
    i1: Optional[Any],
    j1: Optional[Any],
    lon0: Optional[Any],
    lat0: Optional[Any],
    lon1: Optional[Any],
    lat1: Optional[Any],
    ny: int,
    nx: int,
) -> Tuple[float, float, float, float, Grid, Optional[Tuple[int, int, int, int]]]:
    have_ij = all(v is not None for v in (i0, j0, i1, j1))
    have_ll = all(v is not None for v in (lon0, lat0, lon1, lat1))
    if have_ij == have_ll:
        raise GridError("pass i0,j0,i1,j1 or lon0,lat0,lon1,lat1 (not both)")
    grid = _grid_from_field(da)
    ij: Optional[Tuple[int, int, int, int]] = None
    if have_ij:
        ia = _as_index(i0, name="i0")
        ja = _as_index(j0, name="j0")
        ib = _as_index(i1, name="i1")
        jb = _as_index(j1, name="j1")
        _in_grid(ia, ja, ny, nx, name="start")
        _in_grid(ib, jb, ny, nx, name="end")
        lon, lat = grid.xy_to_ll(
            np.array([ia, ib], dtype=np.float64),
            np.array([ja, jb], dtype=np.float64),
        )
        lon = np.asarray(lon, dtype=np.float64).reshape(-1)
        lat = np.asarray(lat, dtype=np.float64).reshape(-1)
        ij = (ia, ja, ib, jb)
        return float(lon[0]), float(lat[0]), float(lon[1]), float(lat[1]), grid, ij
    lo0 = _as_float(lon0, name="lon0")
    la0 = _as_float(lat0, name="lat0")
    lo1 = _as_float(lon1, name="lon1")
    la1 = _as_float(lat1, name="lat1")
    fx, fy = grid.ll_to_xy(
        np.array([lo0, lo1], dtype=np.float64),
        np.array([la0, la1], dtype=np.float64),
    )
    fx = np.asarray(fx, dtype=np.float64).reshape(-1)
    fy = np.asarray(fy, dtype=np.float64).reshape(-1)
    if fx.size != 2 or fy.size != 2 or not np.all(np.isfinite(fx)) or not np.all(
        np.isfinite(fy)
    ):
        raise GridError("lon/lat did not map to finite grid indices", grtyp=grid.grtyp)
    _in_grid(int(np.rint(fx[0])), int(np.rint(fy[0])), ny, nx, name="start")
    _in_grid(int(np.rint(fx[1])), int(np.rint(fy[1])), ny, nx, name="end")
    ij = (
        int(np.rint(fx[0])),
        int(np.rint(fy[0])),
        int(np.rint(fx[1])),
        int(np.rint(fy[1])),
    )
    return lo0, la0, lo1, la1, grid, ij


def _sample_bilinear(
    da: xr.DataArray,
    grid: Grid,
    lon: np.ndarray,
    lat: np.ndarray,
    x_dim: str,
    y_dim: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    fx, fy = grid.ll_to_xy(lon, lat)
    fx = np.ascontiguousarray(np.asarray(fx, dtype=np.float64).reshape(-1))
    fy = np.ascontiguousarray(np.asarray(fy, dtype=np.float64).reshape(-1))
    ny = int(da.sizes[y_dim])
    nx = int(da.sizes[x_dim])
    n_along = int(fx.size)
    rows, cols, wts = build_stencil_vectorized(
        fx,
        fy,
        nx,
        ny,
        Method.LINEAR,
        Extrap.UNDEF,
        periodic_lon=bool(grid.lon_periodic()),
    )
    weights = Weights(
        row=rows,
        col=cols,
        weight=wts,
        n_src=ny * nx,
        n_dst=n_along,
        method="linear",
    )
    da_t = da.transpose(..., y_dim, x_dim)
    field = np.ascontiguousarray(da_t.values)
    sampled = apply_weights(field, weights, out_shape=(n_along,), extrap_value=np.nan)
    return sampled, fx, fy


def _geodesic_transect(
    da: xr.DataArray,
    *,
    lon0: float,
    lat0: float,
    lon1: float,
    lat1: float,
    grid: Grid,
    x_dim: str,
    y_dim: str,
    n: Optional[int],
) -> xr.DataArray:
    ny = int(da.sizes[y_dim])
    nx = int(da.sizes[x_dim])
    n_use = int(n) if n is not None else _default_n(grid, lon0, lat0, lon1, lat1, nx, ny)
    if n_use < 2:
        raise GridError("great-circle transect needs n >= 2")
    lon, lat, dist = great_circle_lonlat(lon0, lat0, lon1, lat1, n_use)
    sampled, fx, fy = _sample_bilinear(da, grid, lon, lat, x_dim, y_dim)
    da_t = da.transpose(..., y_dim, x_dim)
    leading = [d for d in da_t.dims if d not in (y_dim, x_dim)]
    out = xr.DataArray(
        sampled,
        dims=tuple(leading) + ("along",),
        name=da.name,
        attrs=dict(da.attrs),
    )
    for dim in leading:
        if dim in da.coords:
            out = out.assign_coords({dim: da.coords[dim]})
    return out.assign_coords(
        {
            "i": ("along", fx),
            "j": ("along", fy),
            "lon": ("along", lon),
            "lat": ("along", lat),
            "distance_m": ("along", dist),
        }
    )


def _bresenham_transect(
    da: xr.DataArray,
    *,
    i0: int,
    j0: int,
    i1: int,
    j1: int,
    grid: Grid,
    x_dim: str,
    y_dim: str,
    ny: int,
    nx: int,
) -> xr.DataArray:
    i_idx, j_idx = bresenham_line(i0, j0, i1, j1, shape=(ny, nx))
    out = da.isel(
        {
            y_dim: xr.DataArray(j_idx, dims="along"),
            x_dim: xr.DataArray(i_idx, dims="along"),
        }
    )
    coords: dict[str, Any] = {
        "i": ("along", np.asarray(i_idx, dtype=np.float64)),
        "j": ("along", np.asarray(j_idx, dtype=np.float64)),
    }
    lon, lat = grid.xy_to_ll(
        i_idx.astype(np.float64),
        j_idx.astype(np.float64),
    )
    lon = np.asarray(lon, dtype=np.float64).reshape(-1)
    lat = np.asarray(lat, dtype=np.float64).reshape(-1)
    dist = np.zeros(i_idx.size, dtype=np.float64)
    for k in range(1, i_idx.size):
        dist[k] = dist[k - 1] + _haversine_m(
            float(lon[k - 1]), float(lat[k - 1]), float(lon[k]), float(lat[k])
        )
    coords["lon"] = ("along", lon)
    coords["lat"] = ("along", lat)
    coords["distance_m"] = ("along", dist)
    return out.assign_coords(coords)


def transect(
    da: xr.DataArray,
    *,
    i0: Optional[Any] = None,
    j0: Optional[Any] = None,
    i1: Optional[Any] = None,
    j1: Optional[Any] = None,
    lon0: Optional[Any] = None,
    lat0: Optional[Any] = None,
    lon1: Optional[Any] = None,
    lat1: Optional[Any] = None,
    x_dim: Optional[str] = None,
    y_dim: Optional[str] = None,
    vertical_dim: Optional[str] = None,
    method: str = "geodesic",
    n: Optional[int] = None,
) -> xr.DataArray:
    """Extract ``da`` along a path between two map points, all vertical levels.

    Default ``method='geodesic'``: spherical great circle, then bilinear in the
    grid's native ``(i, j)`` via :meth:`Grid.ll_to_xy`. ``method='bresenham'``
    walks integer cells with no interpolation.

    Pass ``i0,j0,i1,j1`` (column, row) **or** ``lon0,lat0,lon1,lat1`` (MapLibre
    lngLat, not :func:`transform_points` ``(lat, lon)``).

    Returns leftover dims plus ``along``. Coords: ``i``, ``j``, ``lon``,
    ``lat``, ``distance_m``.
    """
    if not isinstance(da, xr.DataArray):
        raise GridError("transect expects a DataArray")
    kind = str(method).strip().lower()
    if kind not in {"geodesic", "bresenham"}:
        raise GridError(
            "transect method must be 'geodesic' or 'bresenham'",
            method=str(method),
        )
    if x_dim is None or y_dim is None:
        hx, hy = _horizontal_dims(da)
        x_dim = x_dim or hx
        y_dim = y_dim or hy
    if x_dim not in da.dims or y_dim not in da.dims:
        raise GridError(
            "horizontal dims missing",
            shape=tuple(da.dims),
        )
    _vertical_dim(da, vertical_dim)
    ny = int(da.sizes[y_dim])
    nx = int(da.sizes[x_dim])
    _refuse_topology(da, ny, method=kind)
    lo0, la0, lo1, la1, grid, ij = _endpoints(
        da,
        i0=i0,
        j0=j0,
        i1=i1,
        j1=j1,
        lon0=lon0,
        lat0=lat0,
        lon1=lon1,
        lat1=lat1,
        ny=ny,
        nx=nx,
    )
    if kind == "bresenham":
        if ij is None:
            raise GridError("Bresenham transect needs grid indices")
        return _bresenham_transect(
            da,
            i0=ij[0],
            j0=ij[1],
            i1=ij[2],
            j1=ij[3],
            grid=grid,
            x_dim=x_dim,
            y_dim=y_dim,
            ny=ny,
            nx=nx,
        )
    return _geodesic_transect(
        da,
        lon0=lo0,
        lat0=la0,
        lon1=lo1,
        lat1=la1,
        grid=grid,
        x_dim=x_dim,
        y_dim=y_dim,
        n=n,
    )
