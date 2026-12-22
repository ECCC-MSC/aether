"""ECMWF reduced Gaussian geometry (classic ``N{N}`` / octahedral ``O{N}``).

Latitudes are Gaussian quadrature nodes (``2N`` parallels). Longitude count
per parallel is the ``pl`` (points-per-latitude) array. Point order matches
GRIB / IFS: north→south, each row starting at lon ``0`` with spacing
``360/pl[j]``.

Classic ``pl`` half-tables come from ECMWF Atlas (Apache-2.0); octahedral
``pl`` uses the standard ``20 + 4*j`` formula.
"""

from __future__ import annotations

from typing import Literal, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.polynomial.legendre import leggauss

from aether.errors import GridError
from aether.grids._classic_pl import CLASSIC_PL_HALF

Kind = Literal["N", "O"]


def octahedral_pl_half(n: int) -> np.ndarray:
    """Octahedral points-per-latitude from north pole to equator (length ``n``)."""
    n = int(n)
    if n < 1:
        raise GridError(f"octahedral N must be >= 1; got {n}")
    return (20 + 4 * np.arange(n, dtype=np.int64)).astype(np.int64)


def classic_pl_half(n: int) -> np.ndarray:
    """Classic reduced-GG half ``pl`` (pole→equator) for tabulated ``N``."""
    n = int(n)
    half = CLASSIC_PL_HALF.get(n)
    if half is None:
        known = ", ".join(str(k) for k in sorted(CLASSIC_PL_HALF))
        raise GridError(
            f"classic reduced-GG N{n} pl table not embedded; known N: {known}. "
            "Pass an explicit pl= array (length 2N, north→south).",
            grtyp="RG",
        )
    return np.asarray(half, dtype=np.int64)


def mirror_pl_half(half: Sequence[int]) -> np.ndarray:
    """``half`` (pole→equator, length N) → full ``pl`` (north→south, length 2N)."""
    h = np.asarray(half, dtype=np.int64).reshape(-1)
    if h.size < 1:
        raise GridError("pl half-table must be non-empty", grtyp="RG")
    if np.any(h < 1):
        raise GridError("pl entries must be >= 1", grtyp="RG")
    return np.concatenate([h, h[::-1]])


def pl_for_grid(
    kind: Kind,
    n: int,
    *,
    pl: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Return full north→south ``pl`` of length ``2N``."""
    if pl is not None:
        arr = np.asarray(pl, dtype=np.int64).reshape(-1)
        if arr.size != 2 * int(n):
            raise GridError(
                f"pl length {arr.size} != 2N={2 * int(n)}",
                grtyp="RG",
            )
        if np.any(arr < 1):
            raise GridError("pl entries must be >= 1", grtyp="RG")
        return arr
    kind_u = str(kind).strip().upper()
    if kind_u == "O":
        return mirror_pl_half(octahedral_pl_half(n))
    if kind_u == "N":
        return mirror_pl_half(classic_pl_half(n))
    raise GridError(f"reduced-GG kind must be 'N' or 'O'; got {kind!r}", grtyp="RG")


def gaussian_latitudes_north_to_south(n: int) -> np.ndarray:
    """``2N`` Gaussian latitudes in degrees, north→south (matches GRIB ``pl``)."""
    n = int(n)
    if n < 1:
        raise GridError(f"Gaussian N must be >= 1; got {n}", grtyp="RG")
    mu, _w = leggauss(2 * n)
    # mu increases south→north; reverse for GRIB north→south ordering.
    return np.degrees(np.arcsin(mu[::-1])).astype(np.float64)


def row_offsets(pl: np.ndarray) -> np.ndarray:
    """Exclusive prefix sums; ``offsets[j]`` is flat index of row ``j`` start."""
    pl_a = np.asarray(pl, dtype=np.int64).reshape(-1)
    off = np.empty(pl_a.size + 1, dtype=np.int64)
    off[0] = 0
    np.cumsum(pl_a, out=off[1:])
    return off


def reduced_gg_lonlat(
    kind: Kind,
    n: int,
    *,
    pl: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build flat lon/lat nodes plus ``pl`` and row offsets.

    Returns
    -------
    lon, lat : (n_points,) float64
    pl : (2N,) int64
    offsets : (2N+1,) int64 exclusive prefix sums
    """
    pl_a = pl_for_grid(kind, n, pl=pl)
    lat1d = gaussian_latitudes_north_to_south(n)
    if lat1d.size != pl_a.size:
        raise GridError(
            f"lat count {lat1d.size} != pl length {pl_a.size}",
            grtyp="RG",
        )
    offsets = row_offsets(pl_a)
    n_pts = int(offsets[-1])
    lon = np.empty(n_pts, dtype=np.float64)
    lat = np.empty(n_pts, dtype=np.float64)
    for j, nj in enumerate(pl_a):
        i0 = int(offsets[j])
        i1 = int(offsets[j + 1])
        dlon = 360.0 / float(nj)
        lon[i0:i1] = dlon * np.arange(int(nj), dtype=np.float64)
        lat[i0:i1] = lat1d[j]
    # m3_row_lon_o2_r0: GRIB/IFS longitudes stay in [0, 360). 180 is not -180.
    return lon, lat, pl_a, offsets


def parse_reduced_gg_name(name: str) -> Tuple[Kind, int]:
    """Parse ``'N320'`` / ``'O96'`` / ``'n48'`` into ``(kind, N)``."""
    s = str(name).strip()
    if len(s) < 2:
        raise GridError(f"invalid reduced-GG name: {name!r}", grtyp="RG")
    kind_c = s[0].upper()
    if kind_c not in {"N", "O"}:
        raise GridError(
            f"reduced-GG name must start with N or O; got {name!r}",
            grtyp="RG",
        )
    try:
        n = int(s[1:])
    except ValueError as exc:
        raise GridError(f"invalid reduced-GG name: {name!r}", grtyp="RG") from exc
    if n < 1:
        raise GridError(f"invalid reduced-GG N in {name!r}", grtyp="RG")
    return kind_c, n  # type: ignore[return-value]


def build_reduced_gg_grid(
    name_or_kind: Union[str, Kind],
    n: Optional[int] = None,
    *,
    pl: Optional[Sequence[int]] = None,
):
    """Construct an aether ``Grid`` (grtyp ``RG``) for a reduced Gaussian mesh."""
    from aether.grid import Grid

    if n is None:
        kind, n_val = parse_reduced_gg_name(str(name_or_kind))
    else:
        kind = str(name_or_kind).strip().upper()  # type: ignore[assignment]
        if kind not in {"N", "O"}:
            raise GridError(
                f"reduced-GG kind must be 'N' or 'O'; got {name_or_kind!r}",
                grtyp="RG",
            )
        n_val = int(n)

    lon, lat, pl_a, offsets = reduced_gg_lonlat(kind, n_val, pl=pl)
    n_pts = int(lon.size)
    attrs = {
        "kind": kind,
        "N": int(n_val),
        "pl": pl_a,
        "offsets": offsets,
        "ni": n_pts,
        "nj": 1,
        "grid": f"{kind}{n_val}",
    }
    return Grid(
        lon.reshape(1, -1),
        lat.reshape(1, -1),
        grtyp="RG",
        attrs=attrs,
    )
