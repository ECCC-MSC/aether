"""Mojo vertical Interp1D / Extrap1D / levels wrappers."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from aether._mojo.loader import _load, _reload


def find_pos(v_src: np.ndarray, v_dst: np.ndarray) -> np.ndarray:
    """Mojo Interp1D_FindPos → 0-based int64 ``(n_ij, n_dst)``."""
    mod = _load()
    if mod is None or not hasattr(mod, "find_pos"):
        raise RuntimeError("Mojo find_pos unavailable")
    out = mod.find_pos(
        np.ascontiguousarray(v_src, dtype=np.float64),
        np.ascontiguousarray(v_dst, dtype=np.float64),
    )
    return np.asarray(out, dtype=np.int64)


def interp_linear(
    v_src: np.ndarray,
    state_src: np.ndarray,
    v_dst: np.ndarray,
    posn: Optional[np.ndarray] = None,
    *,
    extrap: str = "clamped",
) -> np.ndarray:
    """Mojo Interp1D_Linear with clamped extrapolation (M0)."""
    if str(extrap).strip().lower() != "clamped":
        raise ValueError("Mojo interp_linear only supports extrap='clamped'")
    mod = _load()
    if mod is None or not hasattr(mod, "interp_linear"):
        raise RuntimeError("Mojo interp_linear unavailable")
    v_src_c = np.ascontiguousarray(v_src, dtype=np.float64)
    v_dst_c = np.ascontiguousarray(v_dst, dtype=np.float64)
    if posn is None:
        posn_c = find_pos(v_src_c, v_dst_c)
    else:
        posn_c = np.ascontiguousarray(posn, dtype=np.int64)
    out = mod.interp_linear(
        v_src_c,
        np.ascontiguousarray(state_src, dtype=np.float64),
        v_dst_c,
        posn_c,
    )
    return np.asarray(out, dtype=np.float64)


def interp_linear_uniform(
    v_src: np.ndarray,
    state_src: np.ndarray,
    v_dst: np.ndarray,
    posn: np.ndarray,
) -> np.ndarray:
    """Linear Interp1D for a column-uniform axis (shared 1-D lnP profiles).

    ``v_src`` ``(n_src,)`` / ``v_dst`` ``(n_dst,)`` / ``posn`` ``(n_dst,)`` are
    shared across all columns; ``state_src`` is ``(n_ij, n_src)``. Avoids the
    ``(n_ij, n_src)`` level broadcast the general kernel requires.
    """
    mod = _load()
    if mod is None or not hasattr(mod, "interp_linear_uniform"):
        mod = _reload()
    if mod is None or not hasattr(mod, "interp_linear_uniform"):
        raise RuntimeError("Mojo interp_linear_uniform unavailable")
    out = mod.interp_linear_uniform(
        np.ascontiguousarray(np.asarray(v_src, dtype=np.float64).reshape(-1)),
        np.ascontiguousarray(state_src, dtype=np.float64),
        np.ascontiguousarray(np.asarray(v_dst, dtype=np.float64).reshape(-1)),
        np.ascontiguousarray(np.asarray(posn, dtype=np.int64).reshape(-1)),
    )
    return np.asarray(out, dtype=np.float64)


def interp_linear_uniform_zyx(
    v_src: np.ndarray,
    state_src: np.ndarray,
    v_dst: np.ndarray,
    posn: np.ndarray,
) -> np.ndarray:
    """Linear Interp1D on planar ``(N, Z, Y, X)`` (or ``(Z, Y, X)``) state.

    Keeps input dtype (float32/float64) and layout — no column-major transpose.
    Intended for post-horizontal Remap cubes where vertical is dim 1.
    """
    mod = _load()
    if mod is None or not hasattr(mod, "interp_linear_uniform_zyx"):
        mod = _reload()
    if mod is None or not hasattr(mod, "interp_linear_uniform_zyx"):
        raise RuntimeError("Mojo interp_linear_uniform_zyx unavailable")
    state = np.asarray(state_src)
    if state.dtype == np.float32:
        state_c = np.ascontiguousarray(state, dtype=np.float32)
    else:
        state_c = np.ascontiguousarray(state, dtype=np.float64)
    out = mod.interp_linear_uniform_zyx(
        np.ascontiguousarray(np.asarray(v_src, dtype=np.float64).reshape(-1)),
        state_c,
        np.ascontiguousarray(np.asarray(v_dst, dtype=np.float64).reshape(-1)),
        np.ascontiguousarray(np.asarray(posn, dtype=np.int64).reshape(-1)),
    )
    return np.asarray(out, dtype=state_c.dtype)


def _posn_or_find(
    v_src: np.ndarray, v_dst: np.ndarray, posn: Optional[np.ndarray]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    v_src_c = np.ascontiguousarray(v_src, dtype=np.float64)
    v_dst_c = np.ascontiguousarray(v_dst, dtype=np.float64)
    if posn is None:
        posn_c = find_pos(v_src_c, v_dst_c)
    else:
        posn_c = np.ascontiguousarray(posn, dtype=np.int64)
    return v_src_c, v_dst_c, posn_c


def interp_nearest(
    v_src: np.ndarray,
    state_src: np.ndarray,
    v_dst: np.ndarray,
    posn: Optional[np.ndarray] = None,
    *,
    extrap: str = "clamped",
) -> np.ndarray:
    if str(extrap).strip().lower() != "clamped":
        raise ValueError("Mojo interp_nearest only supports extrap='clamped'")
    mod = _load()
    if mod is None or not hasattr(mod, "interp_nearest"):
        mod = _reload()
    if mod is None or not hasattr(mod, "interp_nearest"):
        raise RuntimeError("Mojo interp_nearest unavailable")
    v_src_c, v_dst_c, posn_c = _posn_or_find(v_src, v_dst, posn)
    out = mod.interp_nearest(
        v_src_c,
        np.ascontiguousarray(state_src, dtype=np.float64),
        v_dst_c,
        posn_c,
    )
    return np.asarray(out, dtype=np.float64)


def interp_cubic_lagrange(
    v_src: np.ndarray,
    state_src: np.ndarray,
    v_dst: np.ndarray,
    posn: Optional[np.ndarray] = None,
    *,
    extrap: str = "clamped",
) -> np.ndarray:
    if str(extrap).strip().lower() != "clamped":
        raise ValueError("Mojo interp_cubic_lagrange only supports extrap='clamped'")
    mod = _load()
    if mod is None or not hasattr(mod, "interp_cubic_lagrange"):
        mod = _reload()
    if mod is None or not hasattr(mod, "interp_cubic_lagrange"):
        raise RuntimeError("Mojo interp_cubic_lagrange unavailable")
    v_src_c, v_dst_c, posn_c = _posn_or_find(v_src, v_dst, posn)
    out = mod.interp_cubic_lagrange(
        v_src_c,
        np.ascontiguousarray(state_src, dtype=np.float64),
        v_dst_c,
        posn_c,
    )
    return np.asarray(out, dtype=np.float64)


def interp_cubic_with_derivs(
    v_src: np.ndarray,
    state_src: np.ndarray,
    state_deriv_src: np.ndarray,
    v_dst: np.ndarray,
    posn: Optional[np.ndarray] = None,
    *,
    extrap: str = "clamped",
) -> Tuple[np.ndarray, np.ndarray]:
    if str(extrap).strip().lower() != "clamped":
        raise ValueError(
            "Mojo interp_cubic_with_derivs only supports extrap='clamped'"
        )
    mod = _load()
    if mod is None or not hasattr(mod, "interp_cubic_with_derivs"):
        mod = _reload()
    if mod is None or not hasattr(mod, "interp_cubic_with_derivs"):
        raise RuntimeError("Mojo interp_cubic_with_derivs unavailable")
    v_src_c, v_dst_c, posn_c = _posn_or_find(v_src, v_dst, posn)
    result = mod.interp_cubic_with_derivs(
        v_src_c,
        np.ascontiguousarray(state_src, dtype=np.float64),
        np.ascontiguousarray(state_deriv_src, dtype=np.float64),
        v_dst_c,
        posn_c,
    )
    if isinstance(result, dict):
        return (
            np.asarray(result["state"], dtype=np.float64),
            np.asarray(result["deriv"], dtype=np.float64),
        )
    state_out, deriv_out = result
    return np.asarray(state_out, dtype=np.float64), np.asarray(deriv_out, dtype=np.float64)


def apply_extrap(
    v_src: np.ndarray,
    state_src: np.ndarray,
    v_dst: np.ndarray,
    posn: np.ndarray,
    state_dst: np.ndarray,
    *,
    mode: str,
    guide_down: float = 0.0,
    guide_up: float = 0.0,
) -> np.ndarray:
    """Mojo Extrap1D post-pass; raises ``ExtrapAbort`` when mode is abort."""
    from aether.errors import ExtrapAbort

    mode_n = str(mode).strip().lower()
    mod = _load()
    if mod is None or not hasattr(mod, "apply_extrap"):
        mod = _reload()
    if mod is None or not hasattr(mod, "apply_extrap"):
        raise RuntimeError("Mojo apply_extrap unavailable")
    result = mod.apply_extrap(
        np.ascontiguousarray(v_src, dtype=np.float64),
        np.ascontiguousarray(state_src, dtype=np.float64),
        np.ascontiguousarray(v_dst, dtype=np.float64),
        np.ascontiguousarray(posn, dtype=np.int64),
        np.ascontiguousarray(state_dst, dtype=np.float64),
        mode_n,
        float(guide_down),
        float(guide_up),
    )
    if isinstance(result, dict):
        if bool(result.get("abort", False)):
            raise ExtrapAbort("vertical extrapolation required under abort")
        return np.asarray(result["state"], dtype=np.float64)
    return np.asarray(result, dtype=np.float64)


def levels(
    vcode: int,
    *,
    a: np.ndarray,
    b: Optional[np.ndarray] = None,
    c: Optional[np.ndarray] = None,
    p0: Optional[np.ndarray] = None,
    p0_ls: Optional[np.ndarray] = None,
    pref: Optional[float] = None,
    in_log: bool = True,
    ip1: Optional[np.ndarray] = None,
    hyb: Optional[np.ndarray] = None,
    kind: Optional[np.ndarray] = None,
    n_ij: Optional[int] = None,
    ref_namel: Optional[str] = None,
) -> np.ndarray:
    """Mojo vgrid level cube (M3 + M3b)."""
    from aether.errors import MethodError
    from aether.vertical._levels import _HEIGHT_VCODES, _surface_force_mask

    mod = _load()
    if mod is None or not hasattr(mod, "levels"):
        mod = _reload()
    if mod is None or not hasattr(mod, "levels"):
        raise RuntimeError("Mojo levels unavailable")

    vcode_i = int(vcode)
    if vcode_i in _HEIGHT_VCODES and in_log:
        raise MethodError(
            f"vcode {vcode_i} is height; in_log must be False",
            method=str(vcode_i),
        )

    a_c = np.ascontiguousarray(np.asarray(a, dtype=np.float64).reshape(-1))
    n_lev = int(a_c.size)
    if n_ij is None:
        if p0 is None:
            n_ij_r = 1
        else:
            n_ij_r = max(int(np.asarray(p0).size), 1)
    else:
        n_ij_r = int(n_ij)

    b_c = (
        np.zeros(n_lev, dtype=np.float64)
        if b is None
        else np.ascontiguousarray(np.asarray(b, dtype=np.float64).reshape(-1))
    )
    c_c = (
        np.zeros(n_lev, dtype=np.float64)
        if c is None
        else np.ascontiguousarray(np.asarray(c, dtype=np.float64).reshape(-1))
    )
    if p0 is None:
        p0_c = np.ones(n_ij_r, dtype=np.float64)
    else:
        p0_c = np.ascontiguousarray(np.asarray(p0, dtype=np.float64).reshape(-1))
        if p0_c.size == 1 and n_ij_r > 1:
            p0_c = np.broadcast_to(p0_c, (n_ij_r,)).copy()
    if p0_ls is None:
        # Same rule as levels_numpy: 5100 and a named 21001 large-scale
        # surface are not filled from p0. Other vcodes still broadcast p0
        # because this kernel has a single signature.
        if int(vcode_i) == 5100 or (
            int(vcode_i) == 21001 and str(ref_namel or "").strip()
        ):
            raise ValueError(
                "5100 requires two surface fields"
                if int(vcode_i) == 5100
                else "sfc_ls is required"
            )
        p0_ls_c = p0_c.copy()
    else:
        p0_ls_c = np.ascontiguousarray(np.asarray(p0_ls, dtype=np.float64).reshape(-1))
        if p0_ls_c.size == 1 and n_ij_r > 1:
            p0_ls_c = np.broadcast_to(p0_ls_c, (n_ij_r,)).copy()

    force = _surface_force_mask(
        n_lev,
        ip1=ip1,
        hyb=hyb,
        kind=kind,
        mode="height" if vcode_i in _HEIGHT_VCODES else "pressure",
    )
    pref_v = float(pref) if pref is not None else 1.0
    out = mod.levels(
        vcode_i,
        a_c,
        b_c,
        p0_c,
        np.ascontiguousarray(force, dtype=np.uint8),
        int(n_ij_r),
        (pref_v, bool(in_log), c_c, p0_ls_c),
    )
    return np.asarray(out, dtype=np.float64)
