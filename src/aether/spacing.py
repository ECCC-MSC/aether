"""Neighbour grid-point distances (metres) via haversine on ``xy_to_ll``.

Earth radius: polar-stereo (N/S) uses ``attrs["ps_earth_radius"]`` or
``6.371e6`` (librmn / ``rpn_grids._PS_EARTH_RADIUS``). All other types use
``6371000.0`` (GeoRef ``EARTHRADIUS`` / RPN ezscint). Distances are
great-circle metres, not ``d60 * hypot``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple, Union

import numpy as np

from aether.errors import GridError
from aether.rpn_grids import _PS_EARTH_RADIUS

if TYPE_CHECKING:
    from aether.grid import Grid

# GeoRef.h EARTHRADIUS / RPN ezscint default for non-PS grids (#37 Theme 5).
_RMN19_EARTH_RADIUS_M = 6371000.0

_DIFF_TYPES = frozenset({"centered", "forward", "backward"})
_AXES = frozenset({"x", "y"})


def earth_radius_m(grid: "Grid") -> float:
    gt = str(grid.grtyp).strip().upper()
    if gt in ("N", "S"):
        return float(grid.attrs.get("ps_earth_radius", _PS_EARTH_RADIUS))
    return _RMN19_EARTH_RADIUS_M


def _haversine_m(
    lon0: np.ndarray,
    lat0: np.ndarray,
    lon1: np.ndarray,
    lat1: np.ndarray,
    radius: float,
) -> np.ndarray:
    """Vectorized haversine; Δlon wrapped to ±180°."""
    dlon = np.asarray(lon1, dtype=np.float64) - np.asarray(lon0, dtype=np.float64)
    dlon = (dlon + 180.0) % 360.0 - 180.0
    lat0r = np.deg2rad(lat0)
    lat1r = np.deg2rad(lat1)
    dlat = lat1r - lat0r
    a = (
        np.sin(dlat * 0.5) ** 2
        + np.cos(lat0r) * np.cos(lat1r) * np.sin(np.deg2rad(dlon) * 0.5) ** 2
    )
    a = np.clip(a, 0.0, 1.0)
    return (2.0 * float(radius)) * np.arcsin(np.sqrt(a))


def _norm_diff(difference_type: str) -> str:
    key = str(difference_type).strip().lower()
    if key not in _DIFF_TYPES:
        raise GridError(f"unknown spacing difference_type: {difference_type!r}")
    return key


def _norm_axis(axis: Optional[str]) -> Optional[str]:
    if axis is None:
        return None
    key = str(axis).strip().lower()
    if key not in _AXES:
        raise GridError(f"unknown spacing axis: {axis!r}")
    return key


def _pair_dist(
    grid: "Grid",
    i0: np.ndarray,
    j0: np.ndarray,
    i1: np.ndarray,
    j1: np.ndarray,
    radius: float,
) -> np.ndarray:
    lon0, lat0 = grid.xy_to_ll(i0.astype(np.float64), j0.astype(np.float64))
    lon1, lat1 = grid.xy_to_ll(i1.astype(np.float64), j1.astype(np.float64))
    return _haversine_m(lon0, lat0, lon1, lat1, radius)


def _axis_neighbours(
    n: int,
    kind: str,
    periodic: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (i0, i1, scale) along one axis of length ``n``.

    ``scale`` is 0.5 for two-sided centered, 1.0 for one-sided / forward / backward.
    """
    i = np.arange(n, dtype=np.int64)
    if n <= 1:
        z = np.zeros(n, dtype=np.int64)
        return z, z, np.ones(n, dtype=np.float64)

    if kind == "forward":
        i0 = i.copy()
        i1 = i + 1
        if periodic:
            i1 = np.mod(i1, n)
        else:
            last = i == n - 1
            i0 = np.where(last, i - 1, i0)
            i1 = np.where(last, i, i1)
        return i0, i1, np.ones(n, dtype=np.float64)

    if kind == "backward":
        i0 = i - 1
        i1 = i.copy()
        if periodic:
            i0 = np.mod(i0, n)
        else:
            first = i == 0
            i0 = np.where(first, i, i0)
            i1 = np.where(first, i + 1, i1)
        return i0, i1, np.ones(n, dtype=np.float64)

    # centered: 0.5 * dist(i-1, i+1); edges one-sided (not halved)
    i0 = i - 1
    i1 = i + 1
    scale = np.full(n, 0.5, dtype=np.float64)
    if periodic:
        i0 = np.mod(i0, n)
        i1 = np.mod(i1, n)
        return i0, i1, scale
    first = i == 0
    last = i == n - 1
    i0 = np.where(first, i, i0)
    i1 = np.where(first, i + 1, i1)
    i0 = np.where(last, i - 1, i0)
    i1 = np.where(last, i, i1)
    scale = np.where(first | last, 1.0, scale)
    return i0, i1, scale


def _spacing_1d(
    grid: "Grid",
    *,
    axis: str,
    kind: str,
    radius: float,
) -> np.ndarray:
    ny, nx = grid.ny, grid.nx
    xx = np.broadcast_to(np.arange(nx, dtype=np.int64), (ny, nx)).copy()
    yy = np.broadcast_to(np.arange(ny, dtype=np.int64)[:, None], (ny, nx)).copy()
    if axis == "x":
        i0_1d, i1_1d, scale_1d = _axis_neighbours(nx, kind, grid.lon_periodic())
        i0 = np.broadcast_to(i0_1d, (ny, nx))
        i1 = np.broadcast_to(i1_1d, (ny, nx))
        scale = np.broadcast_to(scale_1d, (ny, nx))
        dist = _pair_dist(grid, i0, yy, i1, yy, radius)
        return dist * scale
    j0_1d, j1_1d, scale_1d = _axis_neighbours(ny, kind, False)
    j0 = np.broadcast_to(j0_1d[:, None], (ny, nx))
    j1 = np.broadcast_to(j1_1d[:, None], (ny, nx))
    scale = np.broadcast_to(scale_1d[:, None], (ny, nx))
    dist = _pair_dist(grid, xx, j0, xx, j1, radius)
    return dist * scale


def _spacing_u_panels(
    grid: "Grid",
    *,
    axis: Optional[str],
    kind: str,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Yin-Yang ``U``: spacing per panel so the stitch row is not a neighbour (#37).

    Panels are bare ``grtyp='Y'`` meshes over the **stored** geographic lon/lat.
    Do not rebuild via analytic ``E`` (``uses_analytic_e`` + poles) — that ignores
    regional ``>>``/``^^`` axes and can be O(10°) / O(10 km) wrong. Do not use
    :func:`y_panel_from_u` either: its rotated ``x_axis``/``y_axis`` make
    ``xy_to_ll`` return rlon/rlat, not geographic degrees.
    """
    from aether.grid import Grid

    yin_ny = int(grid.attrs["yin_ny"])
    if yin_ny <= 0 or yin_ny >= int(grid.ny):
        raise GridError(
            f"TYPE_U spacing needs 0 < yin_ny < ny; got yin_ny={yin_ny} ny={grid.ny}",
            grtyp="U",
        )
    # Stored geographic lon/lat only — no pole attrs, no rotated axes.
    yin = Grid(grid.lon[:yin_ny], grid.lat[:yin_ny], grtyp="Y", attrs={})
    yang = Grid(grid.lon[yin_ny:], grid.lat[yin_ny:], grtyp="Y", attrs={})
    if axis == "x":
        return np.concatenate(
            [
                grid_spacing(yin, axis="x", difference_type=kind),
                grid_spacing(yang, axis="x", difference_type=kind),
            ],
            axis=0,
        )
    if axis == "y":
        return np.concatenate(
            [
                grid_spacing(yin, axis="y", difference_type=kind),
                grid_spacing(yang, axis="y", difference_type=kind),
            ],
            axis=0,
        )
    dx_y, dy_y = grid_spacing(yin, difference_type=kind)
    dx_a, dy_a = grid_spacing(yang, difference_type=kind)
    return (
        np.concatenate([dx_y, dx_a], axis=0),
        np.concatenate([dy_y, dy_a], axis=0),
    )


def grid_spacing(
    grid: "Grid",
    axis: Optional[str] = None,
    *,
    difference_type: str = "centered",
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Neighbour spacing in metres, shape ``(ny, nx)`` float64.

    ``axis`` is ``"x"`` / ``"y"`` (aliases ``X`` / ``Y``) or ``None`` for
    ``(dx, dy)``. ``difference_type`` is ``centered`` / ``forward`` / ``backward``
    (case-insensitive aliases ``CENTERED`` / ``FORWARD`` / ``BACKWARD``).

    Yin-Yang ``U`` panels are spaced separately (no haversine across the stitch).
    """
    kind = _norm_diff(difference_type)
    ax = _norm_axis(axis)
    if (
        str(grid.grtyp).strip().upper() == "U"
        and grid.attrs.get("yin_ny") is not None
        and 0 < int(grid.attrs["yin_ny"]) < int(grid.ny)
    ):
        return _spacing_u_panels(grid, axis=ax, kind=kind)
    radius = earth_radius_m(grid)
    if ax == "x":
        return _spacing_1d(grid, axis="x", kind=kind, radius=radius)
    if ax == "y":
        return _spacing_1d(grid, axis="y", kind=kind, radius=radius)
    dx = _spacing_1d(grid, axis="x", kind=kind, radius=radius)
    dy = _spacing_1d(grid, axis="y", kind=kind, radius=radius)
    return dx, dy
