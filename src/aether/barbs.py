"""Wind barbs in native (i, j); geography from Grid.xy_to_ll.

Geometry is a NumPy port of matplotlib ``Barbs._find_tails`` / ``_make_barbs``.
Vertices are unit-staff polygons (length=1); the map client scales to pixels.
Optional Mojo ``barbs_batch`` emits the same CSR verts (default backend).
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Union

import numpy as np
import xarray as xr

from aether._field2d import field_yx, finite_mask, grid_from_field, horizontal_dims
from aether.errors import GridError

logger = logging.getLogger(__name__)

# WMO knot: 1 kt = 1852 m / 3600 s. Exact ratio, not 1/0.514444
# (aether-spec d_p3_knot: the rounded factor crosses the 7.5 kt half-barb).
_KT_PER_MS = 3600.0 / 1852.0
_KNOT_UNITS = frozenset({"kt", "kts", "knot", "knots"})
_MS_UNITS = frozenset({"m/s", "ms-1", "m.s-1", "mps"})
_POLE_KEYS = ("xlat1", "xlon1", "xlat2", "xlon2", "grref", "panel_pole")
# matplotlib.patches.CirclePolygon default resolution (closed path → n+1 verts).
_CIRCLE_RES = 20


def _empty() -> xr.Dataset:
    z64 = np.zeros(0, dtype=np.float64)
    z32 = np.zeros(0, dtype=np.int32)
    z8 = np.zeros(0, dtype=np.uint8)
    return xr.Dataset(
        {
            "lon": ("n", z64.copy()),
            "lat": ("n", z64.copy()),
            "i": ("n", z32.copy()),
            "j": ("n", z32.copy()),
            "u": ("n", z64.copy()),
            "v": ("n", z64.copy()),
            "speed": ("n", z64.copy()),
            "n_flags": ("n", z32.copy()),
            "n_barbs": ("n", z32.copy()),
            "half": ("n", z8.copy()),
            "empty": ("n", z8.copy()),
            "flip": ("n", z8.copy()),
            "offsets": ("n_off", np.zeros(1, dtype=np.int32)),
            "x": ("n_vert", z64.copy()),
            "y": ("n_vert", z64.copy()),
        }
    )


def _find_tails(
    mag: np.ndarray,
    rounding: bool = True,
    half: float = 5,
    full: float = 10,
    flag: float = 50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """matplotlib ``Barbs._find_tails`` (half=5, full=10, flag=50 knots)."""
    mag = np.asarray(mag, dtype=np.float64)
    if rounding:
        mag = half * np.around(mag / half)
    n_flags, mag = np.divmod(mag, flag)
    n_barb, mag = np.divmod(mag, full)
    half_flag = mag >= half
    empty_flag = ~(half_flag | (n_flags > 0) | (n_barb > 0))
    return n_flags.astype(int), n_barb.astype(int), half_flag, empty_flag


def _empty_circle(empty_rad: float, fill_empty: bool) -> np.ndarray:
    n = _CIRCLE_RES
    theta = (2.0 * np.pi / n) * np.arange(n + 1, dtype=np.float64) + np.pi / 2.0
    circ = np.column_stack((empty_rad * np.cos(theta), empty_rad * np.sin(theta)))
    if fill_empty:
        return circ
    return np.concatenate((circ, circ[::-1]), axis=0)


def _make_barbs(
    u: np.ndarray,
    v: np.ndarray,
    nflags: np.ndarray,
    nbarbs: np.ndarray,
    half_barb: np.ndarray,
    empty_flag: np.ndarray,
    *,
    length: float = 1.0,
    pivot: Union[str, float] = "tip",
    sizes: Optional[dict] = None,
    fill_empty: bool = False,
    flip: Optional[np.ndarray] = None,
) -> list[np.ndarray]:
    """matplotlib ``Barbs._make_barbs``; default sizes, unit staff when length=1."""
    u = np.asarray(u, dtype=np.float64).reshape(-1)
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    n = int(u.size)
    nflags = np.asarray(nflags).reshape(-1)
    nbarbs = np.asarray(nbarbs).reshape(-1)
    half_barb = np.asarray(half_barb).reshape(-1).astype(bool)
    empty_flag = np.asarray(empty_flag).reshape(-1).astype(bool)
    if flip is None:
        flip_a = np.zeros(n, dtype=bool)
    else:
        flip_a = np.broadcast_to(np.asarray(flip).reshape(-1).astype(bool), (n,)).copy()
    sizes = sizes or {}
    spacing = length * float(sizes.get("spacing", 0.125))
    full_height = length * float(sizes.get("height", 0.4))
    full_width = length * float(sizes.get("width", 0.25))
    empty_rad = length * float(sizes.get("emptybarb", 0.15))
    try:
        endy = float(pivot)
    except (TypeError, ValueError):
        key = str(pivot).lower()
        if key == "tip":
            endy = 0.0
        elif key == "middle":
            endy = -length / 2.0
        else:
            raise GridError(f"unknown barb pivot {pivot!r}") from None
    endx = 0.0
    empty_barb = _empty_circle(empty_rad, fill_empty)
    barb_list: list[np.ndarray] = []
    for k in range(n):
        if bool(empty_flag[k]):
            barb_list.append(empty_barb.copy())
            continue
        poly: list[tuple[float, float]] = [(endx, endy)]
        offset = length
        barb_height = -full_height if bool(flip_a[k]) else full_height
        nf = int(nflags[k])
        nb = int(nbarbs[k])
        for _ in range(nf):
            if offset != length:
                offset += spacing / 2.0
            poly.extend(
                (
                    (endx, endy + offset),
                    (endx + barb_height, endy - full_width / 2.0 + offset),
                    (endx, endy - full_width + offset),
                )
            )
            offset -= full_width + spacing
        for _ in range(nb):
            poly.extend(
                (
                    (endx, endy + offset),
                    (endx + barb_height, endy + offset + full_width / 2.0),
                    (endx, endy + offset),
                )
            )
            offset -= spacing
        if bool(half_barb[k]):
            if offset == length:
                poly.append((endx, endy + offset))
                offset -= 1.5 * spacing
            poly.extend(
                (
                    (endx, endy + offset),
                    (endx + barb_height / 2.0, endy + offset + full_width / 4.0),
                    (endx, endy + offset),
                )
            )
        pts = np.asarray(poly, dtype=np.float64)
        ang = -(np.arctan2(v[k], u[k]) + np.pi / 2.0)
        c = np.cos(-ang)
        s = np.sin(-ang)
        rot = np.column_stack((c * pts[:, 0] - s * pts[:, 1], s * pts[:, 0] + c * pts[:, 1]))
        barb_list.append(rot)
    return barb_list


def _pack_verts(
    barb_list: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(barb_list)
    offsets = np.zeros(n + 1, dtype=np.int32)
    for k, verts in enumerate(barb_list):
        offsets[k + 1] = offsets[k] + int(verts.shape[0])
    if n == 0 or int(offsets[-1]) == 0:
        return offsets, np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    xy = np.concatenate(barb_list, axis=0)
    return offsets, np.asarray(xy[:, 0], dtype=np.float64), np.asarray(xy[:, 1], dtype=np.float64)


def barbs_batch_numpy(
    u: np.ndarray,
    v: np.ndarray,
    flip: np.ndarray,
    *,
    rounding: bool = True,
    pivot: Union[str, float] = "tip",
    fill_empty: bool = False,
    length: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """NumPy CSR emit: tails + unit-staff (or ``length``) polygon verts."""
    u = np.asarray(u, dtype=np.float64).reshape(-1)
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    n = int(u.size)
    if n == 0:
        z32 = np.zeros(0, dtype=np.int32)
        z8 = np.zeros(0, dtype=np.uint8)
        return (
            z32,
            z32.copy(),
            z8,
            z8.copy(),
            np.zeros(1, dtype=np.int32),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
        )
    flip_a = np.broadcast_to(np.asarray(flip).reshape(-1).astype(bool), (n,))
    mag = np.hypot(u, v)
    n_flags, n_barbs, half, empty = _find_tails(mag, rounding=rounding)
    verts = _make_barbs(
        u,
        v,
        n_flags,
        n_barbs,
        half,
        empty,
        length=length,
        pivot=pivot,
        fill_empty=fill_empty,
        flip=flip_a[:n],
    )
    offsets, x, y = _pack_verts(verts)
    return (
        np.asarray(n_flags, dtype=np.int32),
        np.asarray(n_barbs, dtype=np.int32),
        np.asarray(half, dtype=np.uint8),
        np.asarray(empty, dtype=np.uint8),
        offsets,
        x,
        y,
    )


def _barbs_backend() -> str:
    choice = os.environ.get("AETHER_BARBS_BACKEND", "mojo").strip().lower()
    if choice in {"numpy", "mojo"}:
        return choice
    if choice in {"", "auto"}:
        return "mojo"
    logger.debug("Unknown AETHER_BARBS_BACKEND=%r; using NumPy", choice)
    return "numpy"


def _barbs_batch(
    u: np.ndarray,
    v: np.ndarray,
    flip: np.ndarray,
    *,
    rounding: bool = True,
    pivot: Union[str, float] = "tip",
    fill_empty: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mojo_ok = (
        rounding is True
        and fill_empty is False
        and (pivot == "tip" or (isinstance(pivot, str) and pivot.lower() == "tip"))
    )
    want = _barbs_backend()
    if want == "mojo" and mojo_ok:
        try:
            from aether import _mojo

            mod = _mojo._load() if _mojo.available() else None
            if mod is not None and hasattr(mod, "barbs_batch"):
                return _mojo.barbs_batch(u, v, flip)
            logger.debug("AETHER_BARBS_BACKEND=mojo but kernel unavailable; NumPy")
        except Exception as exc:  # noqa: BLE001 — fall back to NumPy
            logger.debug("Mojo barbs_batch failed (%s); using NumPy", exc)
    return barbs_batch_numpy(
        u, v, flip, rounding=rounding, pivot=pivot, fill_empty=fill_empty, length=1.0
    )


def _norm_units(raw: object) -> str:
    s = str(raw).strip().lower().replace("**", "")
    return "".join(s.split())


def _knot_scale(units: Optional[object]) -> float:
    if units is None or str(units).strip() == "":
        raise GridError("wind field needs units (kt/knots or m/s)")
    u = _norm_units(units)
    if u in _KNOT_UNITS:
        return 1.0
    if u in _MS_UNITS:
        return _KT_PER_MS
    raise GridError(f"unsupported wind units {units!r}")


def _units_of(da: xr.DataArray) -> Optional[object]:
    u = da.attrs.get("units")
    if u is None:
        u = da.encoding.get("units")
    return u


def _lonlat2d(grid, ny: int, nx: int) -> tuple[np.ndarray, np.ndarray]:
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
    return lon2d, lat2d


def _attach_pole_attrs(grid, da: xr.DataArray) -> None:
    for k in _POLE_KEYS:
        if k in da.attrs and k not in grid.attrs:
            grid.attrs[k] = da.attrs[k]


def _geo_en(
    grid,
    uu: np.ndarray,
    vv: Optional[np.ndarray],
    *,
    lat: np.ndarray,
    lon: np.ndarray,
    from_speed_dir: bool,
) -> tuple[np.ndarray, np.ndarray]:
    from aether import grids
    from aether.uv import grid_uv_to_en, wd2uv

    if from_speed_dir:
        g_l = grids.latlon(
            np.asarray(lon, dtype=np.float64).reshape(-1)[:1],
            np.asarray(lat, dtype=np.float64).reshape(-1)[:1],
        )
        return wd2uv(g_l, uu, vv, lat, lon)
    return grid_uv_to_en(grid, uu, vv, lat, lon)


def _dataset(
    lon: np.ndarray,
    lat: np.ndarray,
    i: np.ndarray,
    j: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    speed: np.ndarray,
    n_flags: np.ndarray,
    n_barbs: np.ndarray,
    half: np.ndarray,
    empty: np.ndarray,
    flip: np.ndarray,
    offsets: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> xr.Dataset:
    return xr.Dataset(
        {
            "lon": ("n", np.asarray(lon, dtype=np.float64)),
            "lat": ("n", np.asarray(lat, dtype=np.float64)),
            "i": ("n", np.asarray(i, dtype=np.int32)),
            "j": ("n", np.asarray(j, dtype=np.int32)),
            "u": ("n", np.asarray(u, dtype=np.float64)),
            "v": ("n", np.asarray(v, dtype=np.float64)),
            "speed": ("n", np.asarray(speed, dtype=np.float64)),
            "n_flags": ("n", np.asarray(n_flags, dtype=np.int32)),
            "n_barbs": ("n", np.asarray(n_barbs, dtype=np.int32)),
            "half": ("n", np.asarray(half, dtype=np.uint8)),
            "empty": ("n", np.asarray(empty, dtype=np.uint8)),
            "flip": ("n", np.asarray(flip, dtype=np.uint8)),
            "offsets": ("n_off", np.asarray(offsets, dtype=np.int32)),
            "x": ("n_vert", np.asarray(x, dtype=np.float64)),
            "y": ("n_vert", np.asarray(y, dtype=np.float64)),
        }
    )


def barbs(
    *,
    uu: Optional[xr.DataArray] = None,
    vv: Optional[xr.DataArray] = None,
    speed: Optional[xr.DataArray] = None,
    direction: Optional[xr.DataArray] = None,
    x_dim: Optional[str] = None,
    y_dim: Optional[str] = None,
    stride: int = 8,
    flip: Union[bool, str] = "auto",
    pivot: Union[str, float] = "tip",
    rounding: bool = True,
    fill_empty: bool = False,
) -> xr.Dataset:
    """Encode wind barbs on a 2-D native-grid slice.

    Pass exactly one pair: grid-relative ``uu``/``vv`` (GDPS CMC) or meteorological
    ``speed``/``direction`` (FROM degrees, VOF). Magnitude and geographic EN
    components are converted to knots from DataArray ``units`` before tail
    encoding. Empty / all-invalid fields return ``n=0`` (no exception).
    """
    has_uv = uu is not None or vv is not None
    has_sd = speed is not None or direction is not None
    if has_uv and has_sd:
        raise GridError("barbs expects exactly one pair: uu/vv or speed/direction")
    if has_uv:
        if uu is None or vv is None:
            raise GridError("barbs uu/vv requires both DataArrays")
        if not isinstance(uu, xr.DataArray) or not isinstance(vv, xr.DataArray):
            raise GridError("barbs expects DataArrays")
        primary, secondary = uu, vv
        from_speed_dir = False
    elif has_sd:
        if speed is None or direction is None:
            raise GridError("barbs speed/direction requires both DataArrays")
        if not isinstance(speed, xr.DataArray) or not isinstance(direction, xr.DataArray):
            raise GridError("barbs expects DataArrays")
        primary, secondary = speed, direction
        from_speed_dir = True
    else:
        raise GridError("barbs expects exactly one pair: uu/vv or speed/direction")

    x_dim, y_dim = horizontal_dims(primary, x_dim, y_dim)
    if x_dim not in secondary.dims or y_dim not in secondary.dims:
        raise GridError(
            "paired wind fields must share horizontal dims",
            shape=tuple(secondary.dims),
        )
    a = field_yx(primary, x_dim, y_dim)
    b = field_yx(secondary, x_dim, y_dim)
    if a.shape != b.shape:
        raise GridError("paired wind fields must have the same shape", shape=a.shape)
    ny, nx = int(a.shape[0]), int(a.shape[1])
    if ny < 1 or nx < 1:
        return _empty()
    scale = _knot_scale(_units_of(primary))
    grid = grid_from_field(primary)
    _attach_pole_attrs(grid, primary)
    lon2d, lat2d = _lonlat2d(grid, ny, nx)
    u_en, v_en = _geo_en(grid, a, b, lat=lat2d, lon=lon2d, from_speed_dir=from_speed_dir)
    u_en = np.asarray(u_en, dtype=np.float64).reshape(ny, nx) * scale
    v_en = np.asarray(v_en, dtype=np.float64).reshape(ny, nx) * scale

    s = max(int(stride), 1)
    u_s = u_en[::s, ::s]
    v_s = v_en[::s, ::s]
    a_s = a[::s, ::s]
    b_s = b[::s, ::s]
    i_idx = np.arange(0, nx, s, dtype=np.int32)
    j_idx = np.arange(0, ny, s, dtype=np.int32)
    ii, jj = np.meshgrid(i_idx, j_idx, indexing="xy")
    ok = finite_mask(u_s) & finite_mask(v_s) & finite_mask(a_s) & finite_mask(b_s)
    if not np.any(ok):
        return _empty()
    i_ok = ii[ok].astype(np.int32, copy=False)
    j_ok = jj[ok].astype(np.int32, copy=False)
    u_ok = np.asarray(u_s[ok], dtype=np.float64).reshape(-1)
    v_ok = np.asarray(v_s[ok], dtype=np.float64).reshape(-1)
    lon, lat = grid.xy_to_ll(
        i_ok.astype(np.float64, copy=False), j_ok.astype(np.float64, copy=False)
    )
    lon = np.asarray(lon, dtype=np.float64).reshape(-1)
    lat = np.asarray(lat, dtype=np.float64).reshape(-1)
    geo_ok = np.isfinite(lon) & np.isfinite(lat)
    if not np.all(geo_ok):
        i_ok, j_ok = i_ok[geo_ok], j_ok[geo_ok]
        u_ok, v_ok = u_ok[geo_ok], v_ok[geo_ok]
        lon, lat = lon[geo_ok], lat[geo_ok]
    if i_ok.size == 0:
        return _empty()

    if isinstance(flip, str) and flip.strip().lower() == "auto":
        flip_a = (lat < 0.0).astype(np.uint8)
    elif isinstance(flip, (bool, np.bool_)):
        flip_a = np.full(i_ok.size, 1 if bool(flip) else 0, dtype=np.uint8)
    else:
        raise GridError(f"flip must be bool or 'auto', got {flip!r}")

    n_flags, n_barbs, half, empty, offsets, x, y = _barbs_batch(
        u_ok,
        v_ok,
        flip_a,
        rounding=bool(rounding),
        pivot=pivot,
        fill_empty=bool(fill_empty),
    )
    speed_kt = np.hypot(u_ok, v_ok)
    return _dataset(
        lon,
        lat,
        i_ok,
        j_ok,
        u_ok,
        v_ok,
        speed_kt,
        n_flags,
        n_barbs,
        half,
        empty,
        flip_a,
        offsets,
        x,
        y,
    )
