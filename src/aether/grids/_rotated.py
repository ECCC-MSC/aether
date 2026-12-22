"""Shared rotated E/Z/# ll_to_xy helper."""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import numpy as np

from aether.constants import LON_SPAN_GLOBAL_DEG
from aether.grids._common import rectilinear_ll_to_xy
from aether.rpn_grids import geographic_to_rotated_egrid, wrap_longitude

if TYPE_CHECKING:
    from aether.grid import Grid


def rlon_librmn_branch(rlon: np.ndarray) -> np.ndarray:
    """Map rotated lon to ``[0, 360)`` (SPI ``GeoRef_RotateXY`` / ``ez_gfxyfll``)."""
    rlon = np.asarray(rlon, dtype=np.float64)
    return np.where(rlon < 0.0, rlon + 360.0, rlon)


def e_analytic_spacing(ni: int, nj: int) -> Tuple[float, float, float]:
    """librmn ``ez_ll2ergd`` / georef ``GeoRef_LL2XY_E`` spacing.

    Returns ``(dellon, dellat, xlat0)`` with ``xlon0 = 0``.
    """
    ni_i = int(ni)
    nj_i = int(nj)
    if ni_i < 2 or nj_i < 1:
        raise ValueError(f"E analytic spacing needs ni≥2, nj≥1; got ni={ni}, nj={nj}")
    dellon = 360.0 / float(ni_i - 1)
    dellat = 180.0 / float(nj_i)
    xlat0 = -90.0 + 0.5 * dellat
    return dellon, dellat, xlat0


def e_analytic_axes(ni: int, nj: int) -> Tuple[np.ndarray, np.ndarray]:
    """Positional ``ax``/``ay`` matching pure-E analytic centres."""
    dellon, dellat, xlat0 = e_analytic_spacing(ni, nj)
    ax = np.arange(int(ni), dtype=np.float64) * dellon
    ay = xlat0 + np.arange(int(nj), dtype=np.float64) * dellat
    return ax, ay


def uses_analytic_e(grid: "Grid") -> bool:
    """True for pure-E analytic projectors; False for regional ``>>``/``^^`` E.

    Prefer explicit attrs from ``EHandler.from_rpn``. Otherwise compare axes to
    ``e_analytic_axes(ni, nj)`` so hand-built pure-E fixtures still match #17.
    """
    if bool(grid.attrs.get("e_positional")):
        return False
    if bool(grid.attrs.get("e_analytic")):
        return True
    if grid.x_axis is None or grid.y_axis is None:
        return True
    ni, nj = int(grid.nx), int(grid.ny)
    if ni < 2 or nj < 1:
        return True
    ax_e, ay_e = e_analytic_axes(ni, nj)
    ax = np.asarray(grid.x_axis, dtype=np.float64).reshape(-1)
    ay = np.asarray(grid.y_axis, dtype=np.float64).reshape(-1)
    if ax.size != ni or ay.size != nj:
        return False
    return bool(
        np.allclose(ax, ax_e, rtol=0.0, atol=1e-5)
        and np.allclose(ay, ay_e, rtol=0.0, atol=1e-5)
    )


def analytic_e_ll_to_xy(
    xlat1: float,
    xlon1: float,
    xlat2: float,
    xlon2: float,
    lon: np.ndarray,
    lat: np.ndarray,
    ni: int,
    nj: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """0-based fractional indices matching librmn ``gdxyfll`` on grtyp E."""
    dellon, dellat, xlat0 = e_analytic_spacing(ni, nj)
    rlat, rlon = geographic_to_rotated_egrid(xlat1, xlon1, xlat2, xlon2, lat, lon)
    rlon = rlon_librmn_branch(rlon)
    x = (rlon - 0.0) / dellon
    y = (rlat - xlat0) / dellat
    return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)


def analytic_e_xy_to_ll(
    xlat1: float,
    xlon1: float,
    xlat2: float,
    xlon2: float,
    x: np.ndarray,
    y: np.ndarray,
    ni: int,
    nj: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """0-based fractional indices → lon/lat (librmn ``gdllfxy`` E inverse)."""
    from aether.rpn_grids import rotated_egrid_to_lonlat

    dellon, dellat, xlat0 = e_analytic_spacing(ni, nj)
    x_a = np.asarray(x, dtype=np.float64)
    y_a = np.asarray(y, dtype=np.float64)
    rlon = x_a * dellon
    rlat = y_a * dellat + xlat0
    squeeze0 = False
    if rlon.ndim == 1 and rlat.ndim == 1 and rlon.shape == rlat.shape:
        rlon = rlon[None, :]
        rlat = rlat[None, :]
        squeeze0 = True
    lat, lon = rotated_egrid_to_lonlat(xlat1, xlon1, xlat2, xlon2, rlat, rlon)
    if squeeze0:
        lon, lat = lon[0], lat[0]
    return wrap_longitude(lon), lat


def ez_cherche_axis_index(val: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """0-based fractional index: librmn ``ez_cherche`` + ``ez_ll2igd`` linear.

    ``ez_cherche`` binary-searches an ascending tic/tac, then ``ez_ll2igd``
    (``RELATIF``) clamps the interval start to ``[1, n-1]`` (1-based) and
    linearly interpolates — including **off both ends**. Equivalent 0-based::

        i = clip(searchsorted(axis, val, side='right') - 1, 0, n - 2)
        x = i + (val - axis[i]) / (axis[i + 1] - axis[i])

    Non-finite queries stay NaN. ``axis`` must be monotonic ascending (CMC
    ``>>``/``^^``). Do not use ``np.interp(..., left=nan)`` here (#22).
    """
    axis_1d = np.asarray(axis, dtype=np.float64).reshape(-1)
    v = np.asarray(val, dtype=np.float64)
    n = int(axis_1d.size)
    if n < 2:
        out = np.zeros(v.shape, dtype=np.float64) if n == 1 else np.full(v.shape, np.nan)
        return np.where(np.isfinite(v), out, np.nan)
    i = np.searchsorted(axis_1d, v, side="right") - 1
    i = np.clip(i, 0, n - 2)
    left = axis_1d[i]
    denom = axis_1d[i + 1] - left
    frac = np.divide(
        v - left,
        denom,
        out=np.zeros(v.shape, dtype=np.float64),
        where=np.abs(denom) > 0.0,
    )
    x = i.astype(np.float64, copy=False) + frac
    return np.where(np.isfinite(v), x, np.nan)


def rotated_egrid_ll_to_xy(
    grid: "Grid", lon: np.ndarray, lat: np.ndarray
) -> Tuple[np.ndarray, np.ndarray] | None:
    """Return fractional indices if pole attrs + axes present; else None.

    Rotated lon is mapped to ``[0, 360)`` (librmn/SPI) before axis interp.
    Lon periodicity follows the rotated ``x_axis`` span (same gate as L):
    regional Z/# do **not** use global wrap/clamp. Queries are ±360-aligned into
    the axis branch (CMC ``rlon`` past 180°). Regional (non-periodic) axes use
    ``ez_cherche`` linear extrapolation (#22), not ``left=nan``.
    """
    if grid.x_axis is None or grid.y_axis is None:
        return None
    if not all(k in grid.attrs for k in ("xlat1", "xlon1", "xlat2", "xlon2")):
        return None
    rlat, rlon = geographic_to_rotated_egrid(
        grid.attrs["xlat1"],
        grid.attrs["xlon1"],
        grid.attrs["xlat2"],
        grid.attrs["xlon2"],
        lat,
        lon,
    )
    rlon = rlon_librmn_branch(rlon)
    span = float(np.nanmax(grid.x_axis) - np.nanmin(grid.x_axis))
    periodic = span > LON_SPAN_GLOBAL_DEG
    if periodic:
        return rectilinear_ll_to_xy(
            rlon, rlat, grid.x_axis, grid.y_axis, periodic=True
        )
    x_axis = np.asarray(grid.x_axis, dtype=np.float64).reshape(-1)
    y_axis = np.asarray(grid.y_axis, dtype=np.float64).reshape(-1)
    xmin = float(np.nanmin(x_axis))
    xmax = float(np.nanmax(x_axis))
    mid = 0.5 * (xmin + xmax)
    lon_q = rlon - 360.0 * np.round((rlon - mid) / 360.0)
    x = ez_cherche_axis_index(lon_q, x_axis)
    y = ez_cherche_axis_index(rlat, y_axis)
    return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)


def rotated_egrid_xy_to_ll(
    grid: "Grid", x: np.ndarray, y: np.ndarray
) -> Tuple[np.ndarray, np.ndarray] | None:
    """Fractional indices → lon/lat via tic/tac interp then E/Z rotation."""
    from aether.grids._common import sample_axis_1d
    from aether.rpn_grids import rotated_egrid_to_lonlat

    if grid.x_axis is None or grid.y_axis is None:
        return None
    rlon = sample_axis_1d(grid.x_axis, np.asarray(x, dtype=np.float64))
    rlat = sample_axis_1d(grid.y_axis, np.asarray(y, dtype=np.float64))
    # rotated_egrid_to_lonlat meshes two 1-D axes; keep paired query shapes.
    squeeze0 = False
    if rlon.ndim == 1 and rlat.ndim == 1:
        rlon = rlon[None, :]
        rlat = rlat[None, :]
        squeeze0 = True
    if all(k in grid.attrs for k in ("xlat1", "xlon1", "xlat2", "xlon2")):
        lat, lon = rotated_egrid_to_lonlat(
            grid.attrs["xlat1"],
            grid.attrs["xlon1"],
            grid.attrs["xlat2"],
            grid.attrs["xlon2"],
            rlat,
            rlon,
        )
    else:
        lon, lat = wrap_longitude(rlon), rlat
        if squeeze0:
            return lon[0], lat[0]
        return lon, lat
    if squeeze0:
        lon, lat = lon[0], lat[0]
    return wrap_longitude(lon), lat
