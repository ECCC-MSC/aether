"""Extrap1D_Surface / SurfaceWind + Visint surface orchestration (M6).

Algorithms from ``inspiration/librmn/src/interpv/Extrap1D_Surface*_Body.inc``
and the surface branch of ezinterpv
``inspiration/ezinterpv/src/VerticalInterpolation_Body_90.inc`` (~L539-1000).

The surface branch is *dual-coordinate*: FindPos and the interpolation run on
the lnP cubes, while the surface-layer physics and Extrap1D run on the height
cubes (metres above ground).
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from aether.errors import MethodError
from aether.vertical._numpy import (
    find_pos_numpy,
    interp_cubic_lagrange_numpy,
    interp_cubic_with_derivs_numpy,
)
from aether.vertical._surface_sl import (
    sl_flux_gradient,
    sl_flux_gradient_wind,
    sl_state_value,
    sl_state_value_wind,
)

_SURFACE_METHODS = frozenset({"cubiclagrange", "cubicwithderivs"})


def _find_pos(v_src: np.ndarray, v_dst: np.ndarray) -> np.ndarray:
    from aether import _mojo

    if _mojo.available():
        try:
            return _mojo.find_pos(v_src, v_dst)
        except Exception:
            pass
    return find_pos_numpy(v_src, v_dst)


def _interp_cubic_lagrange(
    v_src: np.ndarray,
    state_src: np.ndarray,
    v_dst: np.ndarray,
    posn: np.ndarray,
) -> np.ndarray:
    from aether import _mojo

    if _mojo.available():
        try:
            return _mojo.interp_cubic_lagrange(
                v_src, state_src, v_dst, posn=posn, extrap="clamped"
            )
        except Exception:
            pass
    return interp_cubic_lagrange_numpy(v_src, state_src, v_dst, posn=posn)


def _interp_cubic_with_derivs(
    v_src: np.ndarray,
    state_src: np.ndarray,
    state_deriv_src: np.ndarray,
    v_dst: np.ndarray,
    posn: np.ndarray,
    *,
    extrap_enable_down: bool = False,
    extrap_enable_up: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Cubic-with-derivs; Mojo path only when both extrap enables are False (clamped)."""
    from aether import _mojo

    if (
        not extrap_enable_down
        and not extrap_enable_up
        and _mojo.available()
    ):
        try:
            return _mojo.interp_cubic_with_derivs(
                v_src,
                state_src,
                state_deriv_src,
                v_dst,
                posn=posn,
                extrap="clamped",
            )
        except Exception:
            pass
    return interp_cubic_with_derivs_numpy(
        v_src,
        state_src,
        state_deriv_src,
        v_dst,
        posn=posn,
        extrap_enable_down=extrap_enable_down,
        extrap_enable_up=extrap_enable_up,
    )


def _as_ij_lev(a: np.ndarray, name: str, dtype=np.float64) -> np.ndarray:
    arr = np.asarray(a, dtype=dtype)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be (n_ij, n_lev); got shape {arr.shape}")
    return np.ascontiguousarray(arr)


def _surface_indices(v_src: np.ndarray) -> Tuple[int, int, int, int]:
    """Visint ``n_indexSurface`` .. ``_plus3`` as 0-based indices."""
    n = v_src.shape[1]
    if bool(v_src[0, 1] > v_src[0, 0]):
        return 0, 1, 2, 3
    return n - 1, n - 2, n - 3, n - 4


def _finite_deriv(
    x0: np.ndarray,
    x1: np.ndarray,
    x2: np.ndarray,
    y0: np.ndarray,
    y1: np.ndarray,
    y2: np.ndarray,
) -> np.ndarray:
    """Visint ``r_finiteDeriv``: dy/dx at the middle of three points."""
    inv_above = 1.0 / (x2 - x1)
    inv_below = 1.0 / (x1 - x0)
    return 0.5 * (y2 * inv_above + y1 * (inv_below - inv_above) - y0 * inv_below)


def _extrap_edges(z_src: np.ndarray) -> Tuple[int, int, int, int]:
    """Extrap1D_Surface edge indices from the height cube ordering.

    Returns ``(indexLowestLevel, lowestPossiblePosn, indexSurface,
    indexSurfaceLayerTop)`` as 0-based indices.
    """
    n = z_src.shape[1]
    if bool(z_src[0, 1] > z_src[0, 0]):
        return 1, 0, 0, 1
    return n - 2, n - 2, n - 1, n - 2


def extrap_surface(
    z_src: np.ndarray,
    state_src: np.ndarray,
    z_dst: np.ndarray,
    posn: np.ndarray,
    state_dst: np.ndarray,
    *,
    z0: np.ndarray,
    ilmo: np.ndarray,
    hbound: np.ndarray,
    ft: np.ndarray,
) -> np.ndarray:
    """librmn ``Extrap1D_Surface_X``: ``stateSurface + ft * FH(z)`` below SL top."""
    z_src = _as_ij_lev(z_src, "z_src")
    state_src = _as_ij_lev(state_src, "state_src")
    z_dst = _as_ij_lev(z_dst, "z_dst")
    out = _as_ij_lev(state_dst, "state_dst").copy()
    posn = np.ascontiguousarray(np.asarray(posn, dtype=np.int64))

    idx_lowest, lowest_posn, idx_surface, _ = _extrap_edges(z_src)
    z0 = np.asarray(z0, dtype=np.float64).reshape(-1)
    ilmo = np.asarray(ilmo, dtype=np.float64).reshape(-1)
    hbound = np.asarray(hbound, dtype=np.float64).reshape(-1)
    ft = np.asarray(ft, dtype=np.float64).reshape(-1)

    for vt in range(z_dst.shape[1]):
        f = sl_state_value(z_dst[:, vt], z0, ilmo, hbound).astype(np.float64)
        active = (posn[:, vt] == lowest_posn) & (
            z_dst[:, vt] < z_src[:, idx_lowest]
        )
        out[:, vt] = np.where(
            active, state_src[:, idx_surface] + ft * f, out[:, vt]
        )
    return out


def extrap_surface_wind(
    z_src: np.ndarray,
    z_dst: np.ndarray,
    posn: np.ndarray,
    state_u_dst: np.ndarray,
    state_v_dst: np.ndarray,
    *,
    z0: np.ndarray,
    ilmo: np.ndarray,
    hbound: np.ndarray,
    nss: np.ndarray,
    angle_top: np.ndarray,
    lat: np.ndarray,
    angle_max: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """librmn ``Extrap1D_SurfaceWind_X``; returns ``(u_out, v_out)``."""
    z_src = _as_ij_lev(z_src, "z_src")
    z_dst = _as_ij_lev(z_dst, "z_dst")
    u_out = _as_ij_lev(state_u_dst, "state_u_dst").copy()
    v_out = _as_ij_lev(state_v_dst, "state_v_dst").copy()
    posn = np.ascontiguousarray(np.asarray(posn, dtype=np.int64))

    idx_lowest, lowest_posn, _, idx_sl_top = _extrap_edges(z_src)
    z0 = np.asarray(z0, dtype=np.float64).reshape(-1)
    ilmo = np.asarray(ilmo, dtype=np.float64).reshape(-1)
    hbound = np.asarray(hbound, dtype=np.float64).reshape(-1)
    nss = np.asarray(nss, dtype=np.float64).reshape(-1)
    angle_top = np.asarray(angle_top, dtype=np.float64).reshape(-1)
    lat = np.asarray(lat, dtype=np.float64).reshape(-1)

    for vt in range(z_dst.shape[1]):
        f = sl_state_value_wind(z_dst[:, vt], z0, ilmo, hbound).astype(np.float64)
        active = (posn[:, vt] == lowest_posn) & (
            z_dst[:, vt] < z_src[:, idx_lowest]
        )
        fraction = (z_src[:, idx_sl_top] - z_dst[:, vt]) / hbound
        angle = angle_top + fraction * float(angle_max) * np.sin(lat)
        u_out[:, vt] = np.where(active, nss * f * np.cos(angle), u_out[:, vt])
        v_out[:, vt] = np.where(active, nss * f * np.sin(angle), v_out[:, vt])
    return u_out, v_out


def _lagrange_with_join(
    lnp_src: np.ndarray,
    state: np.ndarray,
    lnp_dst: np.ndarray,
    posn: np.ndarray,
    dtdlnp: np.ndarray,
    idx: Tuple[int, int, int, int],
) -> np.ndarray:
    """Visint ``m_interpLagrange_OneComponent``.

    Cubic Lagrange everywhere, then the lowest interval is recomputed with
    cubic-with-derivatives so the profile meets the surface extrapolation with
    a continuous gradient.
    """
    i_sfc, i_p1, i_p2, i_p3 = idx
    out = _interp_cubic_lagrange(lnp_src, state, lnp_dst, posn)

    deriv = np.zeros_like(state)
    deriv[:, i_p1] = dtdlnp
    deriv[:, i_p2] = _finite_deriv(
        lnp_src[:, i_p1],
        lnp_src[:, i_p2],
        lnp_src[:, i_p3],
        state[:, i_p1],
        state[:, i_p2],
        state[:, i_p3],
    )

    # Fortran slices levels [i_p1, i_p2] and shifts posn; because the slice is
    # contiguous, posn-1 legitimately reads i_sfc. Equivalent to running on the
    # full cube with clamping restricted to the two-level window.
    # Non-clamped windowing stays on NumPy (Mojo is clamped-only).
    tmp, _ = _interp_cubic_with_derivs(
        lnp_src,
        state,
        deriv,
        lnp_dst,
        posn,
        extrap_enable_down=True,
        extrap_enable_up=True,
    )
    lo, hi = (i_p1, i_p2) if lnp_src[0, i_p2] > lnp_src[0, i_p1] else (i_p2, i_p1)
    below = lnp_dst < lnp_src[:, lo : lo + 1]
    above = (lnp_dst > lnp_src[:, hi : hi + 1]) & ~below
    tmp = np.where(below, state[:, lo : lo + 1], tmp)
    tmp = np.where(above, state[:, hi : hi + 1], tmp)

    keep = posn < i_p2 if i_p1 > i_sfc else posn >= i_p2
    return np.where(keep, tmp, out)


def surface_remap(
    lnp_src: np.ndarray,
    lnp_dst: np.ndarray,
    z_src: np.ndarray,
    z_dst: np.ndarray,
    state_src: np.ndarray,
    *,
    method: str,
    extrap: str,
    z0: np.ndarray,
    ilmo: np.ndarray,
    hbound: np.ndarray,
    lat: Optional[np.ndarray] = None,
    state_deriv_src: Optional[np.ndarray] = None,
    state_y_src: Optional[np.ndarray] = None,
    state_y_deriv_src: Optional[np.ndarray] = None,
    extrap_guide_down: float = 0.0,
    extrap_guide_up: float = 0.0,
) -> Tuple[np.ndarray, ...]:
    """Visint surface branch: SL flux → cubic join on lnP → Extrap1D on height.

    Returns ``(state, deriv)`` for ``surface`` and
    ``(state, deriv, state_y, deriv_y)`` for ``surfacewind``.
    """
    extrap_n = str(extrap).strip().lower().replace("-", "").replace("_", "")
    method_n = str(method).strip().lower().replace("-", "").replace("_", "")
    if extrap_n not in {"surface", "surfacewind"}:
        raise MethodError("surface_remap expects surface/surfacewind", method=extrap)
    if method_n not in _SURFACE_METHODS:
        raise MethodError(
            "surface extrapolation requires cubiclagrange or cubicwithderivs",
            method=method,
        )

    lnp_src = _as_ij_lev(lnp_src, "lnp_src")
    lnp_dst = _as_ij_lev(lnp_dst, "lnp_dst")
    z_src = _as_ij_lev(z_src, "z_src")
    z_dst = _as_ij_lev(z_dst, "z_dst")
    state = _as_ij_lev(state_src, "state_src")
    if lnp_src.shape[1] < 4:
        raise ValueError("surface extrapolation requires >= 4 source levels")

    posn = _find_pos(lnp_src, lnp_dst)
    idx = _surface_indices(lnp_src)
    i_sfc, i_p1, i_p2, _ = idx

    z0a = np.asarray(z0, dtype=np.float64).reshape(-1)
    ilmoa = np.asarray(ilmo, dtype=np.float64).reshape(-1)
    hba = np.asarray(hbound, dtype=np.float64).reshape(-1)

    dzdlnp = _finite_deriv(
        lnp_src[:, i_sfc],
        lnp_src[:, i_p1],
        lnp_src[:, i_p2],
        z_src[:, i_sfc],
        z_src[:, i_p1],
        z_src[:, i_p2],
    )

    if extrap_n == "surface":
        ft, dtdz = sl_flux_gradient(
            state[:, i_p1], state[:, i_sfc], z_src[:, i_p1], z0a, ilmoa, hba
        )
        dtdlnp = dzdlnp * dtdz
        state_y = None
        dtdlnp_y = None
        guide_down = float(extrap_guide_down)
    else:
        if state_y_src is None or lat is None:
            raise MethodError(
                "surfacewind requires state_y_in and lat", method=extrap
            )
        state_y = _as_ij_lev(state_y_src, "state_y_src")
        lat_a = np.asarray(lat, dtype=np.float64).reshape(-1)
        nss, dudz, dvdz, angle_top, angle_max = sl_flux_gradient_wind(
            state[:, i_p1],
            state_y[:, i_p1],
            z_src[:, i_p1],
            z0a,
            ilmoa,
            hba,
            lat_a,
        )
        dtdlnp = dzdlnp * dudz
        dtdlnp_y = dzdlnp * dvdz
        ft = np.asarray(nss, dtype=np.float64)
        guide_down = float(angle_max)  # physics supplies the downward guide

    if method_n == "cubiclagrange":
        out = _lagrange_with_join(lnp_src, state, lnp_dst, posn, dtdlnp, idx)
        deriv_out = np.zeros_like(out)
        if state_y is not None:
            out_y = _lagrange_with_join(
                lnp_src, state_y, lnp_dst, posn, dtdlnp_y, idx
            )
            deriv_y = np.zeros_like(out_y)
    else:
        if state_deriv_src is None:
            raise MethodError(
                "cubicwithderivs requires state_deriv_in", method=method
            )
        deriv_in = _as_ij_lev(state_deriv_src, "state_deriv_src").copy()
        deriv_in[:, i_p1] = dtdlnp
        out, deriv_out = _interp_cubic_with_derivs(
            lnp_src, state, deriv_in, lnp_dst, posn
        )
        if state_y is not None:
            if state_y_deriv_src is None:
                raise MethodError(
                    "surfacewind cubicwithderivs requires state_y_deriv_in",
                    method=method,
                )
            deriv_in_y = _as_ij_lev(state_y_deriv_src, "state_y_deriv_src").copy()
            deriv_in_y[:, i_p1] = dtdlnp_y
            out_y, deriv_y = _interp_cubic_with_derivs(
                lnp_src, state_y, deriv_in_y, lnp_dst, posn
            )

    if extrap_n == "surface":
        out = extrap_surface(
            z_src,
            state,
            z_dst,
            posn,
            out,
            z0=z0a,
            ilmo=ilmoa,
            hbound=hba,
            ft=ft,
        )
        return out, deriv_out

    out, out_y = extrap_surface_wind(
        z_src,
        z_dst,
        posn,
        out,
        out_y,
        z0=z0a,
        ilmo=ilmoa,
        hbound=hba,
        nss=ft,
        angle_top=angle_top,
        lat=np.asarray(lat, dtype=np.float64).reshape(-1),
        angle_max=guide_down,
    )
    return out, deriv_out, out_y, deriv_y
