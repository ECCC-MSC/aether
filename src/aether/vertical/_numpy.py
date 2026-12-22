"""NumPy reference for librmn Interp1D / Extrap1D (FindPos + interps + extraps).

Arrays are C-contiguous ``(n_ij, n_lev)`` float64 — levels contiguous per column.
Fortran Interp1D uses the same logical shape with 1-based ``posn``.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from aether.errors import ExtrapAbort, MethodError


def _as_ij_lev(a: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(a, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 1-D or 2-D (n_ij, n_lev); got shape {arr.shape}")
    return np.ascontiguousarray(arr)


def _broadcast_src(v_src: np.ndarray, n_ij: int) -> np.ndarray:
    if v_src.shape[0] == 1 and n_ij > 1:
        return np.broadcast_to(v_src, (n_ij, v_src.shape[1])).copy()
    if v_src.shape[0] != n_ij:
        raise ValueError(
            f"n_ij mismatch: v_src has {v_src.shape[0]} columns, expected {n_ij}"
        )
    return v_src


def _ascending_findpos(v_src: np.ndarray) -> bool:
    """FindPos direction: ascending iff v[0,1] > v[0,0]."""
    return bool(v_src[0, 1] > v_src[0, 0])


def _edge_indices(v_src: np.ndarray) -> Tuple[int, int]:
    """Linear/cubic clamp edges: ascending iff v[0,0] < v[0,1]."""
    n_src = v_src.shape[1]
    if bool(v_src[0, 0] < v_src[0, 1]):
        return 0, n_src - 1
    return n_src - 1, 0


def _prepare(
    v_src: np.ndarray,
    state_src: np.ndarray,
    v_dst: np.ndarray,
    posn: Optional[np.ndarray],
    *,
    min_levels: int,
    name: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, int]:
    v_dst = _as_ij_lev(v_dst, "v_dst")
    n_ij, n_dst = v_dst.shape
    v_src = _broadcast_src(_as_ij_lev(v_src, "v_src"), n_ij)
    state_src = _broadcast_src(_as_ij_lev(state_src, "state_src"), n_ij)
    if state_src.shape[1] != v_src.shape[1]:
        raise ValueError(
            f"state_src levels {state_src.shape[1]} != v_src levels {v_src.shape[1]}"
        )
    n_src = v_src.shape[1]
    if n_src < min_levels:
        raise ValueError(f"{name} requires n_src >= {min_levels}; got {n_src}")
    if posn is None:
        posn = find_pos_numpy(v_src, v_dst)
    else:
        posn = np.ascontiguousarray(np.asarray(posn, dtype=np.int64))
        if posn.shape != (n_ij, n_dst):
            raise ValueError(f"posn shape {posn.shape} != {(n_ij, n_dst)}")
    return v_src, state_src, v_dst, posn, n_ij, n_src, n_dst


def _clamp_state(
    vals: np.ndarray,
    dest: np.ndarray,
    v_src: np.ndarray,
    state_src: np.ndarray,
    rows: np.ndarray,
    smallest: int,
    largest: int,
    extrap_enable_down: bool,
    extrap_enable_up: bool,
) -> np.ndarray:
    below = (not extrap_enable_down) & (dest < v_src[rows, smallest])
    above = (not extrap_enable_up) & (dest > v_src[rows, largest]) & (~below)
    vals = np.where(below, state_src[rows, smallest], vals)
    vals = np.where(above, state_src[rows, largest], vals)
    return vals


def find_pos_numpy(v_src: np.ndarray, v_dst: np.ndarray) -> np.ndarray:
    """Return 0-based lower source index for each dest level (librmn FindPos)."""
    v_dst = _as_ij_lev(v_dst, "v_dst")
    n_ij, n_dst = v_dst.shape
    v_src = _broadcast_src(_as_ij_lev(v_src, "v_src"), n_ij)
    n_src = v_src.shape[1]
    if n_src < 2:
        raise ValueError(f"FindPos requires n_src >= 2; got {n_src}")

    ascending = _ascending_findpos(v_src)
    posn = np.empty((n_ij, n_dst), dtype=np.int64)

    for t in range(n_dst):
        index_real = np.full(n_ij, 0.5 * (n_src + 1), dtype=np.float64)
        uncertainty = 0.5 * (n_src - 1)
        while uncertainty > 0.95:
            uncertainty *= 0.5
            index_int = index_real.astype(np.int64)
            j = index_int - 1
            dest = v_dst[:, t]
            v_j = v_src[np.arange(n_ij), j]
            v_jp1 = v_src[np.arange(n_ij), j + 1]
            if ascending:
                index_real = np.where(dest >= v_j, index_real + uncertainty, index_real)
                index_real = np.where(
                    dest <= v_jp1, index_real - uncertainty, index_real
                )
            else:
                index_real = np.where(dest >= v_j, index_real - uncertainty, index_real)
                index_real = np.where(
                    dest <= v_jp1, index_real + uncertainty, index_real
                )
        posn[:, t] = index_real.astype(np.int64) - 1

    return posn


def interp_linear_numpy(
    v_src: np.ndarray,
    state_src: np.ndarray,
    v_dst: np.ndarray,
    posn: Optional[np.ndarray] = None,
    *,
    extrap_enable_down: bool = False,
    extrap_enable_up: bool = False,
) -> np.ndarray:
    """Linear remapping with optional clamp (librmn Interp1D_Linear)."""
    v_src, state_src, v_dst, posn, n_ij, n_src, n_dst = _prepare(
        v_src, state_src, v_dst, posn, min_levels=2, name="Interp1D_Linear"
    )
    smallest, largest = _edge_indices(v_src)
    out = np.empty((n_ij, n_dst), dtype=np.float64)
    rows = np.arange(n_ij)
    for t in range(n_dst):
        p = posn[:, t]
        lev1 = v_src[rows, p]
        s1 = state_src[rows, p]
        lev2 = v_src[rows, p + 1]
        s2 = state_src[rows, p + 1]
        slope = (s2 - s1) / (lev2 - lev1)
        dest = v_dst[:, t]
        vals = slope * (dest - lev1) + s1
        out[:, t] = _clamp_state(
            vals,
            dest,
            v_src,
            state_src,
            rows,
            smallest,
            largest,
            extrap_enable_down,
            extrap_enable_up,
        )
    return out


def interp_nearest_numpy(
    v_src: np.ndarray,
    state_src: np.ndarray,
    v_dst: np.ndarray,
    posn: Optional[np.ndarray] = None,
    *,
    extrap_enable_down: bool = False,
    extrap_enable_up: bool = False,
) -> np.ndarray:
    """Nearest-neighbour (librmn Interp1D_NearestNeighbour). Clamp is a no-op.

    Distance compare is float64 with strict ``<`` (aether-spec ``i2_nearest_tie``).
    An exact tie keeps the upper sample. The old float32 ``<=`` matched Spooki
    IV/51 and the lower sample; stock ``Interp1D_NearestNeighbour_X8`` does not.
    """
    _ = extrap_enable_down, extrap_enable_up
    v_src, state_src, v_dst, posn, n_ij, _n_src, n_dst = _prepare(
        v_src,
        state_src,
        v_dst,
        posn,
        min_levels=2,
        name="Interp1D_NearestNeighbour",
    )
    out = np.empty((n_ij, n_dst), dtype=np.float64)
    rows = np.arange(n_ij)
    for t in range(n_dst):
        p = posn[:, t]
        level_below = v_src[rows, p]
        level_above = v_src[rows, p + 1]
        dest = v_dst[:, t]
        below = np.abs(dest - level_below) < np.abs(dest - level_above)
        out[:, t] = np.where(below, state_src[rows, p], state_src[rows, p + 1])
    return out


def interp_cubic_lagrange_numpy(
    v_src: np.ndarray,
    state_src: np.ndarray,
    v_dst: np.ndarray,
    posn: Optional[np.ndarray] = None,
    *,
    extrap_enable_down: bool = False,
    extrap_enable_up: bool = False,
) -> np.ndarray:
    """Cubic Lagrange (librmn Interp1D_CubicLagrange). Requires ≥4 levels."""
    v_src, state_src, v_dst, posn, n_ij, n_src, n_dst = _prepare(
        v_src,
        state_src,
        v_dst,
        posn,
        min_levels=4,
        name="Interp1D_CubicLagrange",
    )
    smallest, largest = _edge_indices(v_src)
    out = np.empty((n_ij, n_dst), dtype=np.float64)
    rows = np.arange(n_ij)
    for t in range(n_dst):
        # Fortran 1-based: firstLevel = max(min(posn-1, N-3), 1)
        # 0-based: first = max(min(posn, N-4), 0)
        first = np.maximum(np.minimum(posn[:, t], n_src - 4), 0)
        x1 = v_src[rows, first]
        x2 = v_src[rows, first + 1]
        x3 = v_src[rows, first + 2]
        x4 = v_src[rows, first + 3]
        z1 = state_src[rows, first]
        z2 = state_src[rows, first + 1]
        z3 = state_src[rows, first + 2]
        z4 = state_src[rows, first + 3]
        cx1 = 1.0 / (x2 - x1)
        cx2 = 1.0 / (x3 - x1)
        cx3 = 1.0 / (x3 - x2)
        cx4 = 1.0 / (x4 - x1)
        cx5 = 1.0 / (x4 - x2)
        cx6 = 1.0 / (x4 - x3)
        a1 = z1
        a2 = cx1 * (z2 - z1)
        a3 = cx2 * (cx3 * (z3 - z2) - cx1 * (z2 - z1))
        a4 = cx4 * (
            cx5 * (cx6 * (z4 - z3) - cx3 * (z3 - z2))
            - cx2 * (cx3 * (z3 - z2) - cx1 * (z2 - z1))
        )
        xt = v_dst[:, t]
        vals = a1 + (xt - x1) * (a2 + (xt - x2) * (a3 + a4 * (xt - x3)))
        out[:, t] = _clamp_state(
            vals,
            xt,
            v_src,
            state_src,
            rows,
            smallest,
            largest,
            extrap_enable_down,
            extrap_enable_up,
        )
    return out


def interp_cubic_with_derivs_numpy(
    v_src: np.ndarray,
    state_src: np.ndarray,
    state_deriv_src: np.ndarray,
    v_dst: np.ndarray,
    posn: Optional[np.ndarray] = None,
    *,
    extrap_enable_down: bool = False,
    extrap_enable_up: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Cubic with derivatives (librmn Interp1D_CubicWithDerivs).

    Returns ``(state_out, deriv_out)``.
    """
    v_src, state_src, v_dst, posn, n_ij, n_src, n_dst = _prepare(
        v_src,
        state_src,
        v_dst,
        posn,
        min_levels=2,
        name="Interp1D_CubicWithDerivs",
    )
    state_deriv_src = _broadcast_src(
        _as_ij_lev(state_deriv_src, "state_deriv_src"), n_ij
    )
    if state_deriv_src.shape[1] != n_src:
        raise ValueError("state_deriv_src level count mismatch")
    smallest, largest = _edge_indices(v_src)
    out = np.empty((n_ij, n_dst), dtype=np.float64)
    dout = np.empty((n_ij, n_dst), dtype=np.float64)
    rows = np.arange(n_ij)
    for t in range(n_dst):
        p = posn[:, t]
        level_below = v_src[rows, p]
        level_above = v_src[rows, p + 1]
        level_centre = 0.5 * (level_below + level_above)
        sb0 = state_src[rows, p]
        sa0 = state_src[rows, p + 1]
        sb1 = state_deriv_src[rows, p]
        sa1 = state_deriv_src[rows, p + 1]
        delta_l_in2 = level_above - level_below
        over2 = 1.0 / delta_l_in2
        delta_l_tar = v_dst[:, t] - level_centre
        diff_delta = 0.125 * delta_l_in2 * delta_l_in2 - 0.5 * delta_l_tar * delta_l_tar
        sc0 = 0.5 * (sa0 + sb0)
        sc1 = (sa0 - sb0) * over2
        sc2 = (sa1 - sb1) * over2
        sc3 = ((sa1 - sc1) - (sc1 - sb1)) * over2 * over2
        st2 = sc2 + 2.0 * delta_l_tar * sc3
        st1 = sc1 + delta_l_tar * st2
        st0 = sc0 + delta_l_tar * sc1
        vals = st0 - diff_delta * st2
        dvals = st1 - 2.0 * diff_delta * sc3
        dest = v_dst[:, t]
        below = (not extrap_enable_down) & (dest < v_src[rows, smallest])
        above = (not extrap_enable_up) & (dest > v_src[rows, largest]) & (~below)
        vals = np.where(below, state_src[rows, smallest], vals)
        vals = np.where(above, state_src[rows, largest], vals)
        dvals = np.where(below, state_deriv_src[rows, smallest], dvals)
        dvals = np.where(above, state_deriv_src[rows, largest], dvals)
        out[:, t] = vals
        dout[:, t] = dvals
    return out, dout


_EXTRAP_ALIASES = {
    "clamped": "clamped",
    "lapserate": "lapserate",
    "fixed": "fixed",
    "abort": "abort",
    "surface": "surface",
    "surfacewind": "surfacewind",
    "nearest": "clamped",
    "nearestneighbour": "clamped",
    "nearestneighbor": "clamped",
}


def normalize_extrap_mode(extrap: str) -> str:
    """Map ezinterpv-style extraptype to a canonical mode string."""
    raw = str(extrap).strip().lower().replace("-", "").replace("_", "")
    mode = _EXTRAP_ALIASES.get(raw)
    if mode is None:
        raise MethodError(
            "unsupported vertical extrap",
            method=extrap,
        )
    return mode


def _extrap_edge_meta(v_src: np.ndarray) -> Tuple[int, int, int, int]:
    """Return (indexLowest, indexHighest, lowestPossiblePosn, highestPossiblePosn).

    0-based indices matching librmn Extrap1D_*_Body.inc (Fortran 1-based − 1).
    """
    n_src = v_src.shape[1]
    if bool(v_src[0, 1] > v_src[0, 0]):
        return 0, n_src - 1, 0, n_src - 2
    return n_src - 1, 0, n_src - 2, 0


def apply_extrap_numpy(
    v_src: np.ndarray,
    state_src: np.ndarray,
    v_dst: np.ndarray,
    posn: np.ndarray,
    state_dst: np.ndarray,
    *,
    mode: str,
    guide_down: float = 0.0,
    guide_up: float = 0.0,
    extrap_enable_down: bool = True,
    extrap_enable_up: bool = True,
) -> np.ndarray:
    """Post-pass Extrap1D (lapserate / fixed / abort). ``clamped`` is a no-op.

    Mutates a copy of ``state_dst`` for exterior points only (ezinterpv Visint
    pipeline: clamped interp then Extrap with enables true).
    """
    mode_n = normalize_extrap_mode(mode)
    if mode_n == "clamped":
        return np.ascontiguousarray(np.asarray(state_dst, dtype=np.float64))
    if mode_n in ("surface", "surfacewind"):
        raise MethodError(
            "surface/surfacewind need height cubes and surface-layer fields; "
            "use VerticalInterpolator.videfset_surface",
            method=mode,
        )

    v_dst = _as_ij_lev(v_dst, "v_dst")
    n_ij, n_dst = v_dst.shape
    v_src = _broadcast_src(_as_ij_lev(v_src, "v_src"), n_ij)
    state_src = _broadcast_src(_as_ij_lev(state_src, "state_src"), n_ij)
    if state_src.shape[1] != v_src.shape[1]:
        raise ValueError("state_src / v_src level count mismatch")
    posn = np.ascontiguousarray(np.asarray(posn, dtype=np.int64))
    if posn.shape != (n_ij, n_dst):
        raise ValueError(f"posn shape {posn.shape} != {(n_ij, n_dst)}")
    out = np.ascontiguousarray(np.asarray(state_dst, dtype=np.float64)).copy()
    if out.shape != (n_ij, n_dst):
        raise ValueError(f"state_dst shape {out.shape} != {(n_ij, n_dst)}")

    idx_lo, idx_hi, pos_lo, pos_hi = _extrap_edge_meta(v_src)
    g_down = float(guide_down)
    g_up = float(guide_up)

    for t in range(n_dst):
        for i in range(n_ij):
            p = int(posn[i, t])
            dest = float(v_dst[i, t])
            if extrap_enable_down and p == pos_lo and dest < float(v_src[i, idx_lo]):
                if mode_n == "abort":
                    raise ExtrapAbort(
                        "vertical extrapolation below lowest source level",
                        method="abort",
                    )
                if mode_n == "lapserate":
                    v_edge = float(v_src[i, idx_lo])
                    out[i, t] = float(state_src[i, idx_lo]) + g_down * (
                        dest - v_edge
                    )
                elif mode_n == "fixed":
                    out[i, t] = g_down
            elif extrap_enable_up and p == pos_hi and dest > float(v_src[i, idx_hi]):
                if mode_n == "abort":
                    raise ExtrapAbort(
                        "vertical extrapolation above highest source level",
                        method="abort",
                    )
                if mode_n == "lapserate":
                    v_edge = float(v_src[i, idx_hi])
                    out[i, t] = float(state_src[i, idx_hi]) + g_up * (
                        dest - v_edge
                    )
                elif mode_n == "fixed":
                    out[i, t] = g_up
    return out
