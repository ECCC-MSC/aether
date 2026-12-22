"""Point location helpers — geographic / grid-index transforms (not field remap)."""

from __future__ import annotations

from typing import Any, List, Literal, Optional, Sequence, Tuple, Union, overload

import numpy as np

from aether.errors import GridError
from aether.grid import Grid

_Coords = Literal["latlon", "ij"]
_PairSeq = Sequence[Sequence[float]]
_PointsIn = Union[_PairSeq, np.ndarray, Sequence[float]]


def _as_grid(obj: Any, *, name: str) -> Grid:
    if not isinstance(obj, Grid):
        raise GridError(f"{name} must be a Grid, got {type(obj).__name__}")
    return obj


def _normalize_latlon_or_ji(
    a: Any,
    b: Optional[Any],
    *,
    form: str,
) -> Tuple[np.ndarray, np.ndarray, str, Any]:
    """Return ``(first, second, form_tag, template)`` as float64 1-d arrays.

    ``form`` is ``pairs`` | ``two_seq`` | ``nx2``.
    For ``latlon`` mode, first=lat / second=lon; for ``ij``, first=j / second=i.
    """
    if form == "two_seq":
        if b is None:
            raise GridError("two-sequence form requires both coordinate arrays")
        y = np.asarray(a, dtype=np.float64).reshape(-1)
        x = np.asarray(b, dtype=np.float64).reshape(-1)
        if y.shape != x.shape:
            raise GridError(
                "coordinate array length mismatch",
                shape=(y.shape, x.shape),
            )
        template = (a, b)
        return y, x, "two_seq", template

    arr = np.asarray(a)
    if isinstance(a, np.ndarray) and arr.ndim == 2 and arr.shape[1] == 2:
        y = np.asarray(arr[:, 0], dtype=np.float64).reshape(-1)
        x = np.asarray(arr[:, 1], dtype=np.float64).reshape(-1)
        return y, x, "nx2", a

    # Sequence of pairs
    try:
        seq = list(a)
    except TypeError as exc:
        raise GridError(
            "points must be a sequence of (lat, lon) pairs, two 1-d arrays, "
            "or an (n, 2) ndarray",
        ) from exc
    if not seq:
        return (
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            "pairs",
            a,
        )
    first = seq[0]
    if np.isscalar(first) or (
        isinstance(first, (str, bytes))
    ):
        raise GridError(
            "points must be a sequence of (lat, lon) pairs, two 1-d arrays, "
            "or an (n, 2) ndarray",
        )
    try:
        pairs = [tuple(np.asarray(p, dtype=np.float64).reshape(-1)) for p in seq]
    except (TypeError, ValueError) as exc:
        raise GridError(
            "each point must be a length-2 (lat, lon) or (j, i) pair",
        ) from exc
    if any(len(p) != 2 for p in pairs):
        raise GridError("each point must be a length-2 (lat, lon) or (j, i) pair")
    y = np.array([p[0] for p in pairs], dtype=np.float64)
    x = np.array([p[1] for p in pairs], dtype=np.float64)
    return y, x, "pairs", a


def _pack_ji(
    j: np.ndarray,
    i: np.ndarray,
    *,
    form: str,
    template: Any,
) -> Any:
    """Pack ``(j, i)`` into the same container shape/type as the input."""
    if form == "nx2":
        out = np.column_stack([j, i]).astype(np.float64, copy=False)
        return out

    if form == "two_seq":
        a0, a1 = template
        if isinstance(a0, np.ndarray) or isinstance(a1, np.ndarray):
            return (
                np.asarray(j, dtype=np.float64),
                np.asarray(i, dtype=np.float64),
            )
        return (j.tolist(), i.tolist())

    # pairs — preserve list vs tuple container; pairs themselves as tuples
    pairs: List[Tuple[float, float]] = [
        (float(jj), float(ii)) for jj, ii in zip(j.tolist(), i.tolist())
    ]
    if isinstance(template, tuple):
        return tuple(pairs)
    return pairs


def _sample_lonlat_at_ji(
    grid: Grid, j: np.ndarray, i: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Bilinear sample geographic lon/lat at fractional (j, i) on ``grid``."""
    from scipy.ndimage import map_coordinates

    lon2d = np.asarray(grid.lon, dtype=np.float64)
    lat2d = np.asarray(grid.lat, dtype=np.float64)
    if lon2d.ndim != 2 or lat2d.ndim != 2:
        raise GridError(
            "src grid lon/lat must be 2-d for coords='ij'",
            grtyp=str(grid.grtyp),
            shape=lon2d.shape,
        )
    # map_coordinates expects (row, col) = (j, i)
    coords = np.vstack([j, i])
    lat = map_coordinates(lat2d, coords, order=1, mode="nearest")
    lon = map_coordinates(lon2d, coords, order=1, mode="nearest")
    return lon, lat


@overload
def transform_points(
    points: _PointsIn,
    src: Any,
    dst: Any,
    /,
    *,
    coords: _Coords = "latlon",
) -> Any: ...


@overload
def transform_points(
    lats: Any,
    lons: Any,
    src: Any,
    dst: Any,
    /,
    *,
    coords: _Coords = "latlon",
) -> Any: ...


def transform_points(
    points: _PointsIn,
    src: Any,
    dst: Any = None,
    fourth: Any = None,
    /,
    *,
    coords: _Coords = "latlon",
) -> Any:
    """Map point locations onto ``dst`` fractional indices; preserve input shape.

    Pair order is **(lat, lon)** on input (``coords='latlon'``) and **(j, i)**
    on output (row / y-like, column / x-like).

    Forms::

        transform_points([(lat, lon), ...], src, dst)
        transform_points(lats, lons, src, dst)
        transform_points(np.column_stack([lats, lons]), src, dst)

    Parameters
    ----------
    coords :
        ``'latlon'`` (default) — input is geographic ``(lat, lon)``; ``src`` is
        type-checked but unused for the math.
        ``'ij'`` — input is fractional ``(j, i)`` on ``src``; sample lon/lat
        then map onto ``dst``.
    """
    mode = str(coords).strip().lower()
    if mode not in {"latlon", "ij"}:
        raise GridError(
            "coords must be 'latlon' or 'ij'",
            method=str(coords),
        )

    if fourth is not None:
        # transform_points(lats, lons, src, dst)
        y_in, x_in, form, template = _normalize_latlon_or_ji(
            points, src, form="two_seq"
        )
        src_g = _as_grid(dst, name="src")
        dst_g = _as_grid(fourth, name="dst")
    elif dst is not None:
        # transform_points(points, src, dst)
        y_in, x_in, form, template = _normalize_latlon_or_ji(
            points, None, form="pairs"
        )
        src_g = _as_grid(src, name="src")
        dst_g = _as_grid(dst, name="dst")
    else:
        raise GridError(
            "transform_points(points, src, dst) or "
            "transform_points(lats, lons, src, dst)"
        )

    if mode == "latlon":
        lat = y_in
        lon = x_in
    else:
        j_src = y_in
        i_src = x_in
        lon, lat = _sample_lonlat_at_ji(src_g, j_src, i_src)

    i_dst, j_dst = dst_g.ll_to_xy(lon, lat)
    i_dst = np.asarray(i_dst, dtype=np.float64).reshape(-1)
    j_dst = np.asarray(j_dst, dtype=np.float64).reshape(-1)
    return _pack_ji(j_dst, i_dst, form=form, template=template)
