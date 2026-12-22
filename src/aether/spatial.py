"""Spooki SpatialWeightedAveraging — neighbourhood weighted mean on a Grid.

POINTS: index-space ``hypot(di, dj)``. KM: librmn ``c_ez_calcdist`` (spherical
law of cosines, R=6370997 m). Mojo hot path; NumPy reference for tests / fallback.
"""

from __future__ import annotations

import math
import os
from typing import Optional, Tuple

import numpy as np

from aether.errors import GridError
from aether.grid import Grid
from aether.grids._common import lon_seam_repeated

_KERNEL = frozenset({"uniform", "gaussian"})
_DX_EPS_M = 1.0e-6
# librmn ``c_ez_calcdist`` / Spooki ``ezCalcDist`` earth radius (metres).
_EZ_EARTH_RADIUS_M = 6370997.0


def _ez_calcdist_m(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
) -> float:
    """librmn ``c_ez_calcdist`` great-circle distance in metres.

    Args are degrees; inputs are cast to float32 to match Spooki's float
    lat/lon vectors. Formula: ``R * acos(cos φ1 cos φ2 cos(Δλ) + sin φ1 sin φ2)``
    with ``R = 6370997``.
    """
    lat1 = float(np.float32(lat1))
    lon1 = float(np.float32(lon1))
    lat2 = float(np.float32(lat2))
    lon2 = float(np.float32(lon2))
    deg = math.pi / 180.0
    rlat1 = lat1 * deg
    rlat2 = lat2 * deg
    rlon1 = lon1 * deg
    rlon2 = lon2 * deg
    c = (
        math.cos(rlat1) * math.cos(rlat2) * math.cos(rlon1 - rlon2)
        + math.sin(rlat1) * math.sin(rlat2)
    )
    if c > 1.0:
        c = 1.0
    elif c < -1.0:
        c = -1.0
    # Spooki stores the result as float metres before /1000 → km.
    return float(np.float32(_EZ_EARTH_RADIUS_M * math.acos(c)))


def _backend() -> str:
    raw = os.environ.get("AETHER_SPATIAL_BACKEND", "auto").strip().lower()
    if raw in {"auto", "mojo", "numpy"}:
        return raw
    return "auto"


def _norm_dist(distance_type: str) -> str:
    key = str(distance_type).strip().lower()
    aliases = {"points": "points", "km": "km", "point": "points"}
    out = aliases.get(key)
    if out is None:
        raise GridError(f"unknown distance_type: {distance_type!r}")
    return out


def _norm_kernel(kernel_type: str) -> str:
    key = str(kernel_type).strip().lower()
    if key not in _KERNEL:
        raise GridError(f"unknown kernel_type: {kernel_type!r}")
    return key


def _index_radius_points(search_radius: float) -> int:
    return max(0, int(math.ceil(float(search_radius))))


def _spooki_rayon_pts(grid: Grid, search_radius_km: float) -> int:
    """Spooki KM index half-width: ``round(r_km / dy0_km)`` (first-column Δy).

    Spooki sets a single square gather / edge margin from ``ezCalcDist`` between
    ``(j=0,i=0)`` and ``(j=1,i=0)``, then filters with ``ezCalcDist <= r_km``.
    """
    ny, nx = int(grid.ny), int(grid.nx)
    if ny < 2 or nx < 1:
        return max(1, min(ny, nx))
    dy0_m = _ez_calcdist_m(
        float(grid.lat[0, 0]),
        float(grid.lon[0, 0]),
        float(grid.lat[1, 0]),
        float(grid.lon[1, 0]),
    )
    dy0_km = dy0_m / 1000.0
    if not math.isfinite(dy0_km) or dy0_km <= 0.0:
        return max(1, min(ny, nx))
    rp = int(round(float(search_radius_km) / dy0_km))
    return max(1, min(rp, max(nx, ny)))


def _index_radius_km(
    grid: Grid, search_radius_km: float
) -> tuple[int, int]:
    """Square KM gather half-widths (Spooki ``rayonPts``)."""
    rp = _spooki_rayon_pts(grid, search_radius_km)
    return rp, rp


def _index_radius_km_rows(
    grid: Grid, search_radius_km: float
) -> tuple[np.ndarray, int]:
    """Constant per-row ``ri`` + ``rj`` matching Spooki square ``rayonPts``."""
    rp = _spooki_rayon_pts(grid, search_radius_km)
    ny = int(grid.ny)
    ri_row = np.full(ny, rp, dtype=np.int32)
    return ri_row, rp


def _edge_margins_points(search_radius: float) -> Tuple[int, int]:
    r = _index_radius_points(search_radius)
    return r, r


def _edge_margins_km(
    grid: Grid,
    search_radius_km: float,
) -> Tuple[int, int]:
    """Spooki ``excludeEdges`` KM margin = same ``rayonPts`` as gather."""
    rp = _spooki_rayon_pts(grid, search_radius_km)
    return rp, rp


def _km_within_radius(d_km: float, r_km: float) -> bool:
    """Spooki KM membership: compare in float32 km."""
    return float(np.float32(d_km)) <= float(np.float32(r_km))


def _edge_incomplete(
    j: int,
    i: int,
    *,
    ny: int,
    nx: int,
    ri_edge: int,
    rj_edge: int,
    wrap_x: bool = False,
) -> bool:
    """Spooki ``skipThisPoint`` — L/R/top/bottom vs ``rayonPts``.

    Spooki applies left/right exclusion even on global grids (no ``isGlobal``
    guard in ``skipThisPoint``). ``wrap_x`` is kept for API compatibility only.
    """
    del wrap_x  # Spooki always excludes L/R when excludeEdges is set
    rp = max(int(ri_edge), int(rj_edge))
    pt = int(j) * int(nx) + int(i)
    if pt <= rp * int(nx):
        return True
    if pt >= (int(ny) - rp) * int(nx):
        return True
    return int(i) < rp or int(i) >= int(nx) - rp


def _spooki_oob_columns(i: int, rayon_pts: int, nx: int) -> tuple[int, int]:
    """Spooki ``getOutOfBoundColumns``."""
    out_idx = int(rayon_pts) + 1
    left = 0 if i - out_idx < 0 else i - out_idx
    right = nx - 1 if i + out_idx > nx - 1 else i + out_idx
    return left, right


def _spooki_num_considered(j: int, ny: int, rayon_pts: int) -> int:
    """Spooki ``getNumberOfConsideredPoints`` (row-edge truncation only)."""
    row_index = int(j) + 1  # Spooki 1-based row from flat quot+1
    missing_below = row_index - 1 - int(rayon_pts)
    missing_b = abs(missing_below) if missing_below < 0 else 0
    missing_above = row_index + int(rayon_pts)
    missing_a = missing_above - int(ny) if missing_above > int(ny) else 0
    side = 2 * int(rayon_pts) + 1
    return side * side - (missing_b + missing_a) * side


def _spooki_remap_left_wrap(
    points: list[list[int]],
    *,
    num_considered: int,
    computed: int,
    nx: int,
) -> list[list[int]]:
    """Spooki ``outOfBoundLeftPoints`` repair (right-edge overflow)."""
    if not points:
        return points
    n_missing = int(num_considered) - int(computed) - len(points)
    if n_missing > 0:
        kept = [p[:] for p in reversed(points)][:n_missing]
        for info in points:
            info[0] -= nx
            info[2] -= 1
        points.extend(kept)
    elif n_missing < 0:
        # Spooki only pops here — no index shift (C++ asymmetry vs right).
        for _ in range(-n_missing):
            if points:
                points.pop()
    else:
        for info in points:
            info[0] -= nx
            info[2] -= 1
    return points


def _spooki_remap_right_wrap(
    points: list[list[int]],
    *,
    num_considered: int,
    computed: int,
    nx: int,
) -> list[list[int]]:
    """Spooki ``outOfBoundRightPoints`` repair (left-edge overflow)."""
    if not points:
        return points
    n_missing = int(num_considered) - int(computed) - len(points)
    if n_missing < 0:
        for info in points:
            info[0] += nx
            info[2] += 1
        for _ in range(-n_missing):
            if points:
                points.pop()
    elif n_missing > 0:
        kept = [p[:] for p in points][:n_missing]
        for info in points:
            info[0] += nx
            info[2] += 1
        points.extend(kept)
    else:
        for info in points:
            info[0] += nx
            info[2] += 1
    return points


def _spooki_neighbours(
    j: int,
    i: int,
    *,
    ny: int,
    nx: int,
    rayon_pts: int,
    wrap_x: bool,
    repeated_lon: bool,
) -> list[tuple[int, int, int, int]]:
    """Spooki ``computeRadiusZone`` neighbour list ``(jj, ii, pi, pj)``.

    Flat-index window walk + global wrap remapping from
    ``SpatialWeightedAveraging.cpp`` (not a simple ``(i+di)%nx``).
    """
    rp = int(rayon_pts)
    pt = int(j) * int(nx) + int(i)
    left_b, right_b = _spooki_oob_columns(i, rp, nx)
    num_considered = _spooki_num_considered(j, ny, rp)
    matrix_size = int(ny) * int(nx)
    left_pts: list[list[int]] = []
    right_pts: list[list[int]] = []
    direct: list[tuple[int, int, int]] = []
    computed = 0
    max_rayon = 2 * rp
    for joff in range(max_rayon + 1):
        pj = joff - rp
        for ioff in range(max_rayon + 1):
            pi = ioff - rp
            cpi = pt + pj * nx + pi
            if cpi < 0 or cpi >= matrix_size:
                continue
            col = cpi % nx
            if not wrap_x and (col < left_b or col > right_b):
                continue
            if wrap_x and col < left_b:
                left_pts.append([cpi, pi, pj])
                continue
            if wrap_x and col > right_b:
                right_pts.append([cpi, pi, pj])
                continue
            direct.append((cpi, pi, pj))
            computed += 1

    if wrap_x:
        # Match Spooki order: left list first, then right list.
        left_pts = _spooki_remap_left_wrap(
            left_pts,
            num_considered=num_considered,
            computed=computed,
            nx=nx,
        )
        right_pts = _spooki_remap_right_wrap(
            right_pts,
            num_considered=num_considered,
            computed=computed,
            nx=nx,
        )
        if repeated_lon:
            for info in right_pts:
                info[0] -= 1
            for info in left_pts:
                info[0] += 1

    out: list[tuple[int, int, int, int]] = []
    for cpi, pi, pj in direct:
        out.append((cpi // nx, cpi % nx, pi, pj))
    # Spooki computes right wraps then left wraps.
    for cpi, pi, pj in right_pts:
        if 0 <= cpi < matrix_size:
            out.append((cpi // nx, cpi % nx, pi, pj))
    for cpi, pi, pj in left_pts:
        if 0 <= cpi < matrix_size:
            out.append((cpi // nx, cpi % nx, pi, pj))
    return out


def _gate_abs_ok(v0: float, v1: float, thr: float) -> bool:
    """Spooki ``fabs(a-b) <= thr`` — NaN diffs fail the comparison."""
    if not (math.isfinite(v0) and math.isfinite(v1)):
        return False
    return abs(v1 - v0) <= thr


def _validate_gate(
    name: str,
    arr: Optional[np.ndarray],
    thr: Optional[float],
    ny: int,
    nx: int,
) -> Optional[np.ndarray]:
    if thr is not None and arr is None:
        raise GridError(f"{name} threshold set but {name} array is None")
    if arr is None:
        return None
    a = np.asarray(arr, dtype=np.float64)
    if a.shape != (ny, nx):
        raise GridError(
            f"{name} shape {a.shape} != grid ({ny}, {nx})"
        )
    return np.ascontiguousarray(a)


def _spatial_weighted_average_numpy(
    grid: Grid,
    field: np.ndarray,
    *,
    search_radius: float,
    distance_type: str,
    kernel_type: str,
    smoothing_parameter: float,
    exclude_edges: bool,
    wrap_x: bool,
    me: Optional[np.ndarray],
    mg: Optional[np.ndarray],
    slx: Optional[np.ndarray],
    alt_diff_max: Optional[float],
    land_frac_diff_max: Optional[float],
    slope_index_diff_max: Optional[float],
    min_value: Optional[float],
    max_value: Optional[float],
    fill_value: float,
) -> np.ndarray:
    """NumPy path mirroring Spooki ``RadiusZone::computeRadiusZone``."""
    ny, nx = int(grid.ny), int(grid.nx)
    lead = field.shape[:-2]
    nlev = int(np.prod(lead)) if lead else 1
    flat = np.ascontiguousarray(field, dtype=np.float64).reshape(nlev, ny, nx)
    out = np.empty_like(flat)

    dist_km = distance_type == "km"
    gauss = kernel_type == "gaussian"
    h = float(smoothing_parameter)
    if gauss and h <= 0.0:
        raise GridError("smoothing_parameter must be > 0 for gaussian")
    h2 = h * h

    lon_arr = lat_arr = None
    if dist_km or wrap_x:
        # Float32 precision matches Spooki's float lat/lon vectors.
        lon_arr = np.ascontiguousarray(
            np.asarray(grid.lon, dtype=np.float32), dtype=np.float64
        )
        lat_arr = np.ascontiguousarray(
            np.asarray(grid.lat, dtype=np.float32), dtype=np.float64
        )
    repeated_lon = bool(wrap_x and lon_seam_repeated(grid.lon))

    if dist_km:
        ri_row, rj = _index_radius_km_rows(grid, search_radius)
        if lon_arr is None:
            lon_arr = np.ascontiguousarray(
                np.asarray(grid.lon, dtype=np.float32), dtype=np.float64
            )
            lat_arr = np.ascontiguousarray(
                np.asarray(grid.lat, dtype=np.float32), dtype=np.float64
            )
        r_lim = float(search_radius)
        ri_edge_pts, rj_edge_pts = _edge_margins_km(grid, search_radius)
    else:
        ri_row = None
        rj = _index_radius_points(search_radius)
        r_lim = float(search_radius)
        ri_edge_pts, rj_edge_pts = _edge_margins_points(search_radius)

    for j in range(ny):
        # Spooki uses one square ``rayonPts`` (KM: from dy0; POINTS: search_radius).
        ri_j = int(ri_row[j]) if dist_km and ri_row is not None else int(rj)
        rp = ri_j  # square window; KM also filters by ezCalcDist <= r_km
        for i in range(nx):
            if exclude_edges and _edge_incomplete(
                j,
                i,
                ny=ny,
                nx=nx,
                ri_edge=ri_edge_pts,
                rj_edge=rj_edge_pts,
            ):
                out[:, j, i] = fill_value
                continue

            me0 = float(me[j, i]) if me is not None else 0.0
            mg0 = float(mg[j, i]) if mg is not None else 0.0
            slx0 = float(slx[j, i]) if slx is not None else 0.0

            if wrap_x:
                neighbour_iter = _spooki_neighbours(
                    j,
                    i,
                    ny=ny,
                    nx=nx,
                    rayon_pts=rp,
                    wrap_x=True,
                    repeated_lon=repeated_lon,
                )
            else:
                neighbour_iter = None  # inline window below

            for lev in range(nlev):
                wsum = 0.0
                fsum = 0.0

                def _accumulate(jj: int, ii: int, pi: int, pj: int) -> None:
                    nonlocal wsum, fsum
                    if dist_km:
                        assert lon_arr is not None and lat_arr is not None
                        d = (
                            _ez_calcdist_m(
                                lat_arr[j, i],
                                lon_arr[j, i],
                                lat_arr[jj, ii],
                                lon_arr[jj, ii],
                            )
                            / 1000.0
                        )
                    else:
                        d = math.hypot(float(pi), float(pj))
                    if dist_km:
                        if not _km_within_radius(d, r_lim):
                            return
                    elif d > r_lim:
                        return
                    if alt_diff_max is not None and me is not None:
                        if not _gate_abs_ok(
                            me0, float(me[jj, ii]), float(alt_diff_max)
                        ):
                            return
                    if land_frac_diff_max is not None and mg is not None:
                        if not _gate_abs_ok(
                            mg0, float(mg[jj, ii]), float(land_frac_diff_max)
                        ):
                            return
                    if slope_index_diff_max is not None and slx is not None:
                        if not _gate_abs_ok(
                            slx0,
                            float(slx[jj, ii]),
                            float(slope_index_diff_max),
                        ):
                            return
                    v = float(flat[lev, jj, ii])
                    if not math.isfinite(v):
                        return
                    if min_value is not None and v < float(min_value):
                        return
                    if max_value is not None and v > float(max_value):
                        return
                    # Spooki accumulates in float; match float32 rounding.
                    if gauss:
                        w = float(
                            np.float32(math.exp((-0.5 * d * d) / h2))
                        )
                    else:
                        w = 1.0
                    wsum = float(np.float32(wsum + w))
                    fsum = float(np.float32(fsum + w * float(np.float32(v))))

                if neighbour_iter is not None:
                    for jj, ii, pi, pj in neighbour_iter:
                        _accumulate(jj, ii, pi, pj)
                else:
                    for pj in range(-rp, rp + 1):
                        jj = j + pj
                        if jj < 0 or jj >= ny:
                            continue
                        for pi in range(-rp, rp + 1):
                            ii = i + pi
                            if ii < 0 or ii >= nx:
                                continue
                            _accumulate(jj, ii, pi, pj)

                # Spooki: if Smax == 0, keep original field value (not fill).
                if wsum == 0.0:
                    out[lev, j, i] = flat[lev, j, i]
                else:
                    out[lev, j, i] = fsum / wsum

    return out.reshape(field.shape)


def _spatial_weighted_average_mojo(
    grid: Grid,
    field: np.ndarray,
    *,
    search_radius: float,
    distance_type: str,
    kernel_type: str,
    smoothing_parameter: float,
    exclude_edges: bool,
    wrap_x: bool,
    me: Optional[np.ndarray],
    mg: Optional[np.ndarray],
    slx: Optional[np.ndarray],
    alt_diff_max: Optional[float],
    land_frac_diff_max: Optional[float],
    slope_index_diff_max: Optional[float],
    min_value: Optional[float],
    max_value: Optional[float],
    fill_value: float,
) -> np.ndarray:
    from aether import _mojo

    ny, nx = int(grid.ny), int(grid.nx)
    lead = field.shape[:-2]
    nlev = int(np.prod(lead)) if lead else 1
    flat_in = np.ascontiguousarray(field, dtype=np.float64).reshape(
        nlev, ny * nx
    )
    flat_out = np.empty_like(flat_in)

    dist_km = distance_type == "km"
    if dist_km:
        ri_row, rj = _index_radius_km_rows(grid, search_radius)
        ri = int(np.max(ri_row))
        lon = np.ascontiguousarray(
            np.asarray(grid.lon, dtype=np.float32), dtype=np.float64
        ).reshape(-1)
        lat = np.ascontiguousarray(
            np.asarray(grid.lat, dtype=np.float32), dtype=np.float64
        ).reshape(-1)
        dx, dy = grid.spacing()
        dx_a = np.ascontiguousarray(dx, dtype=np.float64).reshape(-1)
        dy_a = np.ascontiguousarray(dy, dtype=np.float64).reshape(-1)
        ri_row_a = np.ascontiguousarray(ri_row, dtype=np.int64).reshape(-1)
        radius_m = float(_EZ_EARTH_RADIUS_M)
        ri_edge, rj_edge = _edge_margins_km(grid, search_radius)
    else:
        ri = rj = _index_radius_points(search_radius)
        if wrap_x:
            lon = np.ascontiguousarray(grid.lon, dtype=np.float64).reshape(-1)
            lat = np.ascontiguousarray(grid.lat, dtype=np.float64).reshape(-1)
        else:
            lon = np.zeros(1, dtype=np.float64)
            lat = np.zeros(1, dtype=np.float64)
        dx_a = np.zeros(1, dtype=np.float64)
        dy_a = np.zeros(1, dtype=np.float64)
        ri_row_a = np.zeros(1, dtype=np.int64)
        radius_m = 0.0
        ri_edge, rj_edge = _edge_margins_points(search_radius)

    me_a = (
        np.ascontiguousarray(me, dtype=np.float64).reshape(-1)
        if me is not None
        else np.zeros(1, dtype=np.float64)
    )
    mg_a = (
        np.ascontiguousarray(mg, dtype=np.float64).reshape(-1)
        if mg is not None
        else np.zeros(1, dtype=np.float64)
    )
    slx_a = (
        np.ascontiguousarray(slx, dtype=np.float64).reshape(-1)
        if slx is not None
        else np.zeros(1, dtype=np.float64)
    )

    def _thr(v: Optional[float]) -> float:
        return float(v) if v is not None else float("nan")

    # Spooki defaults when min/max unset (SpatialWeightedAveraging.cpp algo()).
    min_v = float(min_value) if min_value is not None else -9999999.0
    max_v = float(max_value) if max_value is not None else 9999999.0

    r_meta = (
        float(np.float32(search_radius)) if dist_km else float(search_radius)
    )

    meta = (
        ny,
        nx,
        nlev,
        r_meta,
        float(smoothing_parameter),
        1 if dist_km else 0,
        1 if kernel_type == "gaussian" else 0,
        1 if wrap_x else 0,
        1 if exclude_edges else 0,
        float(fill_value),
        radius_m,
        1 if (me is not None and alt_diff_max is not None) else 0,
        1 if (mg is not None and land_frac_diff_max is not None) else 0,
        1 if (slx is not None and slope_index_diff_max is not None) else 0,
        _thr(alt_diff_max),
        _thr(land_frac_diff_max),
        _thr(slope_index_diff_max),
        int(ri),
        int(rj),
        int(ri_edge),
        int(rj_edge),
        1 if (wrap_x and lon_seam_repeated(grid.lon)) else 0,
        min_v,
        max_v,
    )
    _mojo.spatial_weighted_average(
        flat_in,
        flat_out,
        (lon, lat, dx_a, dy_a, ri_row_a),
        (me_a, mg_a, slx_a),
        meta,
    )
    return flat_out.reshape(field.shape)


def spatial_weighted_average(
    grid: Grid,
    field: np.ndarray,
    *,
    search_radius: float,
    distance_type: str = "points",
    kernel_type: str = "gaussian",
    smoothing_parameter: float = 1.0,
    exclude_edges: bool = False,
    force_global: bool = False,
    me: Optional[np.ndarray] = None,
    mg: Optional[np.ndarray] = None,
    slx: Optional[np.ndarray] = None,
    alt_diff_max: Optional[float] = None,
    land_frac_diff_max: Optional[float] = None,
    slope_index_diff_max: Optional[float] = None,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
    fill_value: float = float("nan"),
) -> np.ndarray:
    """Spooki SpatialWeightedAveraging — neighbourhood weighted mean.

    For each cell ``(j, i)``, neighbours with ``d ≤ search_radius`` contribute
    UNIFORM (``w=1``) or GAUSSIAN (``w=exp(-0.5*(d/h)**2)``) weights; result is
    ``Σ(w·F)/Σw`` (self included). See GitLab issues #32 / #33.
    """
    if not isinstance(grid, Grid):
        raise GridError("spatial_weighted_average expects a Grid")
    if float(search_radius) <= 0.0:
        raise GridError("search_radius must be > 0")

    dist = _norm_dist(distance_type)
    kern = _norm_kernel(kernel_type)
    ny, nx = int(grid.ny), int(grid.nx)
    arr = np.asarray(field)
    if arr.ndim < 2 or arr.shape[-2:] != (ny, nx):
        raise GridError(
            f"field trailing shape {arr.shape[-2:] if arr.ndim >= 2 else arr.shape} "
            f"!= grid ({ny}, {nx})"
        )

    me_a = _validate_gate("me", me, alt_diff_max, ny, nx)
    mg_a = _validate_gate("mg", mg, land_frac_diff_max, ny, nx)
    slx_a = _validate_gate("slx", slx, slope_index_diff_max, ny, nx)

    wrap_x = bool(grid.lon_periodic()) or bool(force_global)
    choice = _backend()
    kwargs = dict(
        search_radius=float(search_radius),
        distance_type=dist,
        kernel_type=kern,
        smoothing_parameter=float(smoothing_parameter),
        exclude_edges=bool(exclude_edges),
        wrap_x=wrap_x,
        me=me_a,
        mg=mg_a,
        slx=slx_a,
        alt_diff_max=alt_diff_max,
        land_frac_diff_max=land_frac_diff_max,
        slope_index_diff_max=slope_index_diff_max,
        min_value=min_value,
        max_value=max_value,
        fill_value=float(fill_value),
    )

    # Spooki-faithful wrap/Smax path is the NumPy port of computeRadiusZone.
    # Mojo still approximates wrap with modulo; prefer NumPy when wrap is on
    # so goldens track SpatialWeightedAveraging.cpp.
    if wrap_x and choice == "auto":
        choice = "numpy"

    out: np.ndarray
    if choice in {"mojo", "auto"}:
        try:
            from aether import _mojo

            if _mojo.available() and getattr(
                _mojo, "spatial_weighted_average", None
            ) is not None:
                out = _spatial_weighted_average_mojo(grid, arr, **kwargs)
            elif choice == "mojo":
                raise RuntimeError("Mojo spatial_weighted_average unavailable")
            else:
                out = _spatial_weighted_average_numpy(grid, arr, **kwargs)
        except Exception:
            if choice == "mojo":
                raise
            out = _spatial_weighted_average_numpy(grid, arr, **kwargs)
    else:
        out = _spatial_weighted_average_numpy(grid, arr, **kwargs)
    return out
