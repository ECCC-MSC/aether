"""Public vertical API — Mojo when available, else NumPy reference."""

from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np

from aether.errors import ExtrapAbort, MethodError
from aether.vertical._levels import (
    levels_numpy,
    select_ab_numpy,
    select_abc_numpy,
)
from aether.vertical._numpy import (
    apply_extrap_numpy,
    find_pos_numpy,
    interp_cubic_lagrange_numpy,
    interp_cubic_with_derivs_numpy,
    interp_linear_numpy,
    interp_nearest_numpy,
    normalize_extrap_mode,
)
from aether.vertical._visint import VerticalGrid, VerticalInterpolator

_METHOD_ALIASES = {
    "nearestneighbour": "nearestneighbour",
    "nearest": "nearestneighbour",
    "linear": "linear",
    "cubiclagrange": "cubiclagrange",
    "cubicwithderivs": "cubicwithderivs",
    "cubic_with_derivs": "cubicwithderivs",
    "cubic_lagrange": "cubiclagrange",
}


def _validate_interp1d_extrap(extrap: str) -> str:
    """Validate extrap for a bare Interp1D call (no height cube available)."""
    mode = normalize_extrap_mode(extrap)
    if mode in ("surface", "surfacewind"):
        raise MethodError(
            "surface/surfacewind need height cubes and surface-layer fields; "
            "use VerticalInterpolator.videfset_surface",
            method=extrap,
        )
    return mode


def _resolve_posn(
    v_src: np.ndarray, v_dst: np.ndarray, posn: Optional[np.ndarray]
) -> np.ndarray:
    if posn is not None:
        return np.ascontiguousarray(np.asarray(posn, dtype=np.int64))
    from aether import _mojo

    if _mojo.available():
        try:
            return _mojo.find_pos(v_src, v_dst)
        except Exception:
            pass
    return find_pos_numpy(v_src, v_dst)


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
    """Apply Extrap1D post-pass (lapserate / fixed / abort / clamped no-op)."""
    mode_n = _validate_interp1d_extrap(mode)
    if mode_n == "clamped":
        return np.ascontiguousarray(np.asarray(state_dst, dtype=np.float64))
    from aether import _mojo

    if _mojo.available():
        try:
            return _mojo.apply_extrap(
                v_src,
                state_src,
                v_dst,
                posn,
                state_dst,
                mode=mode_n,
                guide_down=guide_down,
                guide_up=guide_up,
            )
        except ExtrapAbort:
            raise
        except Exception:
            pass
    return apply_extrap_numpy(
        v_src,
        state_src,
        v_dst,
        posn,
        state_dst,
        mode=mode_n,
        guide_down=guide_down,
        guide_up=guide_up,
    )


def _after_clamp(
    v_src: np.ndarray,
    state_src: np.ndarray,
    v_dst: np.ndarray,
    posn: np.ndarray,
    state_out: np.ndarray,
    *,
    extrap: str,
    extrap_guide_down: float,
    extrap_guide_up: float,
) -> np.ndarray:
    mode = normalize_extrap_mode(extrap)
    if mode == "clamped":
        return state_out
    return apply_extrap(
        v_src,
        state_src,
        v_dst,
        posn,
        state_out,
        mode=mode,
        guide_down=extrap_guide_down,
        guide_up=extrap_guide_up,
    )


def select_ab(
    ip1: np.ndarray,
    *,
    ip1_m: np.ndarray,
    a_m: np.ndarray,
    b_m: np.ndarray,
    ip1_t: Optional[np.ndarray] = None,
    a_t: Optional[np.ndarray] = None,
    b_t: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Resolve A/B for each ip1 (momentum first, else thermo)."""
    return select_ab_numpy(
        ip1,
        ip1_m=ip1_m,
        a_m=a_m,
        b_m=b_m,
        ip1_t=ip1_t,
        a_t=a_t,
        b_t=b_t,
    )


def select_abc(
    ip1: np.ndarray,
    *,
    ip1_m: np.ndarray,
    a_m: np.ndarray,
    b_m: np.ndarray,
    c_m: np.ndarray,
    ip1_t: Optional[np.ndarray] = None,
    a_t: Optional[np.ndarray] = None,
    b_t: Optional[np.ndarray] = None,
    c_t: Optional[np.ndarray] = None,
    ip1_w: Optional[np.ndarray] = None,
    a_w: Optional[np.ndarray] = None,
    b_w: Optional[np.ndarray] = None,
    c_w: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resolve A/B/C for each ip1 (momentum, then thermo, then w)."""
    return select_abc_numpy(
        ip1,
        ip1_m=ip1_m,
        a_m=a_m,
        b_m=b_m,
        c_m=c_m,
        ip1_t=ip1_t,
        a_t=a_t,
        b_t=b_t,
        c_t=c_t,
        ip1_w=ip1_w,
        a_w=a_w,
        b_w=b_w,
        c_w=c_w,
    )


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
) -> np.ndarray:
    """Level cube ``(n_ij, n_lev)`` for pressure/height vcodes (M3/M3b)."""
    from aether import _mojo

    kw = dict(
        a=a,
        b=b,
        c=c,
        p0=p0,
        p0_ls=p0_ls,
        pref=pref,
        in_log=in_log,
        ip1=ip1,
        hyb=hyb,
        kind=kind,
        n_ij=n_ij,
    )
    if _mojo.available():
        try:
            return _mojo.levels(vcode, **kw)
        except MethodError:
            raise
        except Exception:
            pass
    return levels_numpy(vcode, **kw)


def levels_visint_lnp_mb(
    vcode: int,
    *,
    a: np.ndarray,
    b: Optional[np.ndarray] = None,
    c: Optional[np.ndarray] = None,
    p0_mb: Optional[np.ndarray] = None,
    p0_ls_mb: Optional[np.ndarray] = None,
    pref: Optional[float] = None,
    in_log: bool = True,
    ip1: Optional[np.ndarray] = None,
    hyb: Optional[np.ndarray] = None,
    kind: Optional[np.ndarray] = None,
    n_ij: Optional[int] = None,
) -> np.ndarray:
    """Visint-compatible pressure cubes: P0 in mb; ``in_log`` → ln(P_mb).

    Builds Pa cubes via :func:`levels` (Mojo when available), then shifts to
    ezinterpv mb / ln(mb) units.
    """
    from aether.vertical._levels import (
        _HEIGHT_VCODES,
        _LOG_MBAR_PER_PASCAL,
        _MBAR_PER_PASCAL,
    )

    vcode_i = int(vcode)
    if vcode_i in _HEIGHT_VCODES:
        raise MethodError(
            "levels_visint_lnp_mb is for pressure vcodes only",
            method=str(vcode_i),
        )
    p0_pa = None
    if p0_mb is not None:
        p0_pa = np.asarray(p0_mb, dtype=np.float64) / _MBAR_PER_PASCAL
    p0ls_pa = None
    if p0_ls_mb is not None:
        p0ls_pa = np.asarray(p0_ls_mb, dtype=np.float64) / _MBAR_PER_PASCAL
    cube = levels(
        vcode_i,
        a=a,
        b=b,
        c=c,
        p0=p0_pa,
        p0_ls=p0ls_pa,
        pref=pref,
        in_log=in_log,
        ip1=ip1,
        hyb=hyb,
        kind=kind,
        n_ij=n_ij,
    )
    if in_log:
        return cube + _LOG_MBAR_PER_PASCAL
    return cube * _MBAR_PER_PASCAL


def find_pos(v_src: np.ndarray, v_dst: np.ndarray) -> np.ndarray:
    """Lower source index for each dest level (0-based).

    Arrays are ``(n_ij, n_lev)`` C-contiguous float64 (or 1-D treated as one
    column). For xarray ``(..., vertical, y, x)``, move ``vertical`` to the last
    axis then ``reshape(n_ij, n_lev)`` before calling.
    """
    from aether import _mojo

    if _mojo.available():
        try:
            return _mojo.find_pos(v_src, v_dst)
        except Exception:
            pass
    return find_pos_numpy(v_src, v_dst)


def interp_linear(
    v_src: np.ndarray,
    state_src: np.ndarray,
    v_dst: np.ndarray,
    posn: Optional[np.ndarray] = None,
    *,
    extrap: str = "clamped",
    extrap_guide_down: float = 0.0,
    extrap_guide_up: float = 0.0,
) -> np.ndarray:
    """Linear vertical remap; extrap = clamped | lapserate | fixed | abort."""
    _validate_interp1d_extrap(extrap)
    posn_r = _resolve_posn(v_src, v_dst, posn)
    from aether import _mojo

    if _mojo.available():
        try:
            out = _mojo.interp_linear(
                v_src, state_src, v_dst, posn=posn_r, extrap="clamped"
            )
        except Exception:
            out = interp_linear_numpy(
                v_src,
                state_src,
                v_dst,
                posn=posn_r,
                extrap_enable_down=False,
                extrap_enable_up=False,
            )
    else:
        out = interp_linear_numpy(
            v_src,
            state_src,
            v_dst,
            posn=posn_r,
            extrap_enable_down=False,
            extrap_enable_up=False,
        )
    return _after_clamp(
        v_src,
        state_src,
        v_dst,
        posn_r,
        out,
        extrap=extrap,
        extrap_guide_down=extrap_guide_down,
        extrap_guide_up=extrap_guide_up,
    )


def interp_nearest(
    v_src: np.ndarray,
    state_src: np.ndarray,
    v_dst: np.ndarray,
    posn: Optional[np.ndarray] = None,
    *,
    extrap: str = "clamped",
    extrap_guide_down: float = 0.0,
    extrap_guide_up: float = 0.0,
) -> np.ndarray:
    """Nearest-neighbour vertical remap."""
    _validate_interp1d_extrap(extrap)
    posn_r = _resolve_posn(v_src, v_dst, posn)
    from aether import _mojo

    if _mojo.available():
        try:
            out = _mojo.interp_nearest(
                v_src, state_src, v_dst, posn=posn_r, extrap="clamped"
            )
        except Exception:
            out = interp_nearest_numpy(v_src, state_src, v_dst, posn=posn_r)
    else:
        out = interp_nearest_numpy(v_src, state_src, v_dst, posn=posn_r)
    return _after_clamp(
        v_src,
        state_src,
        v_dst,
        posn_r,
        out,
        extrap=extrap,
        extrap_guide_down=extrap_guide_down,
        extrap_guide_up=extrap_guide_up,
    )


def interp_cubic_lagrange(
    v_src: np.ndarray,
    state_src: np.ndarray,
    v_dst: np.ndarray,
    posn: Optional[np.ndarray] = None,
    *,
    extrap: str = "clamped",
    extrap_guide_down: float = 0.0,
    extrap_guide_up: float = 0.0,
) -> np.ndarray:
    """Cubic Lagrange vertical remap (needs ≥4 source levels)."""
    _validate_interp1d_extrap(extrap)
    posn_r = _resolve_posn(v_src, v_dst, posn)
    from aether import _mojo

    if _mojo.available():
        try:
            out = _mojo.interp_cubic_lagrange(
                v_src, state_src, v_dst, posn=posn_r, extrap="clamped"
            )
        except Exception:
            out = interp_cubic_lagrange_numpy(v_src, state_src, v_dst, posn=posn_r)
    else:
        out = interp_cubic_lagrange_numpy(v_src, state_src, v_dst, posn=posn_r)
    return _after_clamp(
        v_src,
        state_src,
        v_dst,
        posn_r,
        out,
        extrap=extrap,
        extrap_guide_down=extrap_guide_down,
        extrap_guide_up=extrap_guide_up,
    )


def interp_cubic_with_derivs(
    v_src: np.ndarray,
    state_src: np.ndarray,
    state_deriv_src: np.ndarray,
    v_dst: np.ndarray,
    posn: Optional[np.ndarray] = None,
    *,
    extrap: str = "clamped",
    extrap_guide_down: float = 0.0,
    extrap_guide_up: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Cubic-with-derivs; returns ``(state_out, deriv_out)``.

    Extrap rewrites state only (librmn Extrap1D leaves derivatives alone).
    """
    _validate_interp1d_extrap(extrap)
    posn_r = _resolve_posn(v_src, v_dst, posn)
    from aether import _mojo

    if _mojo.available():
        try:
            out, dout = _mojo.interp_cubic_with_derivs(
                v_src,
                state_src,
                state_deriv_src,
                v_dst,
                posn=posn_r,
                extrap="clamped",
            )
        except Exception:
            out, dout = interp_cubic_with_derivs_numpy(
                v_src, state_src, state_deriv_src, v_dst, posn=posn_r
            )
    else:
        out, dout = interp_cubic_with_derivs_numpy(
            v_src, state_src, state_deriv_src, v_dst, posn=posn_r
        )
    out = _after_clamp(
        v_src,
        state_src,
        v_dst,
        posn_r,
        out,
        extrap=extrap,
        extrap_guide_down=extrap_guide_down,
        extrap_guide_up=extrap_guide_up,
    )
    return out, dout


def interp(
    v_src: np.ndarray,
    state_src: np.ndarray,
    v_dst: np.ndarray,
    posn: Optional[np.ndarray] = None,
    *,
    method: str = "linear",
    state_deriv_src: Optional[np.ndarray] = None,
    extrap: str = "clamped",
    extrap_guide_down: float = 0.0,
    extrap_guide_up: float = 0.0,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Dispatch by ezinterpv-style ``method`` string."""
    raw = str(method).strip().lower().replace("-", "").replace("_", "")
    key = _METHOD_ALIASES.get(raw)
    if key is None:
        raise MethodError("unknown vertical interp method", method=method)
    kw = dict(
        extrap=extrap,
        extrap_guide_down=extrap_guide_down,
        extrap_guide_up=extrap_guide_up,
    )
    if key == "linear":
        return interp_linear(v_src, state_src, v_dst, posn=posn, **kw)
    if key == "nearestneighbour":
        return interp_nearest(v_src, state_src, v_dst, posn=posn, **kw)
    if key == "cubiclagrange":
        return interp_cubic_lagrange(v_src, state_src, v_dst, posn=posn, **kw)
    if key == "cubicwithderivs":
        if state_deriv_src is None:
            raise MethodError(
                "cubicwithderivs requires state_deriv_src",
                method=method,
            )
        return interp_cubic_with_derivs(
            v_src,
            state_src,
            state_deriv_src,
            v_dst,
            posn=posn,
            **kw,
        )
    raise MethodError("unknown vertical interp method", method=method)
