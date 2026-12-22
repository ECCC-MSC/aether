"""Optional librmn Interp1D oracle for vertical V1 parity.

Pinned SSM (M0/V1 kernel oracle)::

    . r.load.dot rpn/libs/20260224/rmn_20.0.16-nvhpc-25.9.0_rhel-9-amd64-64
    . r.load.dot 
    pixi run test-vertical

Uses ``interp1d_*8_`` float64 symbols. Arrays passed Fortran-contiguous as
``(n_ij, n_lev)``.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import pytest

_LIB: Optional[ctypes.CDLL] = None
_TRIED = False

_RMN_SO_CANDIDATES = (
    Path(
        "20260224/"
        "rmn_20.0.16-nvhpc-25.9.0_rhel-9-amd64-64/lib/librmn.so"
    ),
)

_LINEAR_ARGTYPES = [
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
]


def _find_librmn() -> Optional[Path]:
    for p in _RMN_SO_CANDIDATES:
        if p.is_file():
            return p
    for part in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
        if not part:
            continue
        cand = Path(part) / "librmn.so"
        if cand.is_file() and "rmn_20.0.16" in str(cand.resolve()):
            return cand
        if cand.is_file():
            return cand
    return None


def rmn_interpv_available() -> bool:
    try:
        _load_lib()
        return _LIB is not None
    except Exception:
        return False


def require_rmn_interpv():
    if not rmn_interpv_available():
        pytest.skip(
            "librmn Interp1D unavailable — load SSM "
            "rpn/libs/20260224/rmn_20.0.16-nvhpc-25.9.0_rhel-9-amd64-64"
        )


def _bind_interp8(lib: ctypes.CDLL, name: str):
    fn = getattr(lib, name)
    fn.restype = None
    fn.argtypes = list(_LINEAR_ARGTYPES)
    return fn


def _load_lib() -> Optional[ctypes.CDLL]:
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    path = _find_librmn()
    if path is None:
        _LIB = None
        return None
    lib = ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
    findpos = lib.interp1d_findpos8_
    findpos.restype = None
    findpos.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib._aether_findpos8 = findpos  # type: ignore[attr-defined]
    lib._aether_linear8 = _bind_interp8(lib, "interp1d_linear8_")  # type: ignore[attr-defined]
    lib._aether_nearest8 = _bind_interp8(  # type: ignore[attr-defined]
        lib, "interp1d_nearestneighbour8_"
    )
    lib._aether_cubic_lagrange8 = _bind_interp8(  # type: ignore[attr-defined]
        lib, "interp1d_cubiclagrange8_"
    )
    lib._aether_cubic_derivs8 = _bind_interp8(  # type: ignore[attr-defined]
        lib, "interp1d_cubicwithderivs8_"
    )
    lib._aether_extrap_lapserate8 = _bind_interp8(  # type: ignore[attr-defined]
        lib, "extrap1d_lapserate8_"
    )
    lib._aether_extrap_fixed8 = _bind_interp8(  # type: ignore[attr-defined]
        lib, "extrap1d_fixed8_"
    )
    _LIB = lib
    return _LIB


def _c_int(v: int) -> ctypes.c_int:
    return ctypes.c_int(int(v))


def rmn_find_pos(v_src: np.ndarray, v_dst: np.ndarray) -> np.ndarray:
    """Return **0-based** posn matching aether; Fortran uses 1-based internally."""
    require_rmn_interpv()
    lib = _load_lib()
    assert lib is not None
    v_src_f = np.asfortranarray(v_src, dtype=np.float64)
    v_dst_f = np.asfortranarray(v_dst, dtype=np.float64)
    n_ij, n_src = v_src_f.shape
    n_ij2, n_dst = v_dst_f.shape
    if n_ij != n_ij2:
        raise ValueError("n_ij mismatch")
    posn_f = np.empty((n_ij, n_dst), dtype=np.int32, order="F")
    num = _c_int(n_ij)
    src_n = _c_int(n_src)
    dst_n = _c_int(n_dst)
    src_ij = _c_int(n_ij)
    dst_ij = _c_int(n_ij)
    lib._aether_findpos8(  # type: ignore[attr-defined]
        ctypes.byref(num),
        ctypes.byref(src_n),
        ctypes.byref(dst_n),
        ctypes.byref(src_ij),
        ctypes.byref(dst_ij),
        v_src_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        posn_f.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        v_dst_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return np.ascontiguousarray(posn_f, dtype=np.int64) - 1


def _call_interp8(
    fn,
    v_src: np.ndarray,
    state_src: np.ndarray,
    v_dst: np.ndarray,
    posn_0based: Optional[np.ndarray],
    state_deriv_src: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(posn_0based, state_out, deriv_out)``."""
    require_rmn_interpv()
    lib = _load_lib()
    assert lib is not None
    v_src_f = np.asfortranarray(v_src, dtype=np.float64)
    state_f = np.asfortranarray(state_src, dtype=np.float64)
    v_dst_f = np.asfortranarray(v_dst, dtype=np.float64)
    n_ij, n_src = v_src_f.shape
    _, n_dst = v_dst_f.shape
    if posn_0based is None:
        posn_0 = rmn_find_pos(v_src_f, v_dst_f)
    else:
        posn_0 = np.asarray(posn_0based, dtype=np.int64)
    posn_f = np.asfortranarray(posn_0 + 1, dtype=np.int32)
    state_out = np.empty((n_ij, n_dst), dtype=np.float64, order="F")
    if state_deriv_src is None:
        deriv_src = np.zeros_like(state_f, order="F")
    else:
        deriv_src = np.asfortranarray(state_deriv_src, dtype=np.float64)
    deriv_out = np.zeros_like(state_out, order="F")
    num = _c_int(n_ij)
    src_n = _c_int(n_src)
    dst_n = _c_int(n_dst)
    src_ij = _c_int(n_ij)
    dst_ij = _c_int(n_ij)
    false = ctypes.c_int(0)
    guide = ctypes.c_double(0.0)
    fn(
        ctypes.byref(num),
        ctypes.byref(src_n),
        ctypes.byref(dst_n),
        ctypes.byref(src_ij),
        ctypes.byref(dst_ij),
        v_src_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        state_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        deriv_src.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        posn_f.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        v_dst_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        state_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        deriv_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(false),
        ctypes.byref(false),
        ctypes.byref(guide),
        ctypes.byref(guide),
    )
    return (
        posn_0,
        np.ascontiguousarray(state_out),
        np.ascontiguousarray(deriv_out),
    )


def rmn_interp_linear_clamped(
    v_src: np.ndarray,
    state_src: np.ndarray,
    v_dst: np.ndarray,
    posn_0based: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    lib = _load_lib()
    assert lib is not None
    posn, state, _ = _call_interp8(
        lib._aether_linear8, v_src, state_src, v_dst, posn_0based, None  # type: ignore[attr-defined]
    )
    return posn, state


def rmn_interp_nearest_clamped(
    v_src: np.ndarray,
    state_src: np.ndarray,
    v_dst: np.ndarray,
    posn_0based: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    lib = _load_lib()
    assert lib is not None
    posn, state, _ = _call_interp8(
        lib._aether_nearest8, v_src, state_src, v_dst, posn_0based, None  # type: ignore[attr-defined]
    )
    return posn, state


def rmn_interp_cubic_lagrange_clamped(
    v_src: np.ndarray,
    state_src: np.ndarray,
    v_dst: np.ndarray,
    posn_0based: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    lib = _load_lib()
    assert lib is not None
    posn, state, _ = _call_interp8(
        lib._aether_cubic_lagrange8,  # type: ignore[attr-defined]
        v_src,
        state_src,
        v_dst,
        posn_0based,
        None,
    )
    return posn, state


def rmn_interp_cubic_with_derivs_clamped(
    v_src: np.ndarray,
    state_src: np.ndarray,
    state_deriv_src: np.ndarray,
    v_dst: np.ndarray,
    posn_0based: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(posn, state_out, deriv_out)``."""
    lib = _load_lib()
    assert lib is not None
    return _call_interp8(
        lib._aether_cubic_derivs8,  # type: ignore[attr-defined]
        v_src,
        state_src,
        v_dst,
        posn_0based,
        state_deriv_src,
    )


def _call_extrap8(
    fn,
    v_src: np.ndarray,
    state_src: np.ndarray,
    v_dst: np.ndarray,
    posn_0based: np.ndarray,
    state_dst: np.ndarray,
    *,
    guide_down: float,
    guide_up: float,
) -> np.ndarray:
    """In-place Extrap1D_*8 on a copy of ``state_dst``; enables true/true."""
    require_rmn_interpv()
    lib = _load_lib()
    assert lib is not None
    v_src_f = np.asfortranarray(v_src, dtype=np.float64)
    state_f = np.asfortranarray(state_src, dtype=np.float64)
    v_dst_f = np.asfortranarray(v_dst, dtype=np.float64)
    state_out = np.asfortranarray(state_dst, dtype=np.float64)
    n_ij, n_src = v_src_f.shape
    _, n_dst = v_dst_f.shape
    posn_f = np.asfortranarray(np.asarray(posn_0based, dtype=np.int64) + 1, dtype=np.int32)
    deriv_src = np.zeros_like(state_f, order="F")
    deriv_out = np.zeros_like(state_out, order="F")
    num = _c_int(n_ij)
    src_n = _c_int(n_src)
    dst_n = _c_int(n_dst)
    src_ij = _c_int(n_ij)
    dst_ij = _c_int(n_ij)
    true = ctypes.c_int(1)
    g_down = ctypes.c_double(float(guide_down))
    g_up = ctypes.c_double(float(guide_up))
    fn(
        ctypes.byref(num),
        ctypes.byref(src_n),
        ctypes.byref(dst_n),
        ctypes.byref(src_ij),
        ctypes.byref(dst_ij),
        v_src_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        state_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        deriv_src.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        posn_f.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        v_dst_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        state_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        deriv_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(true),
        ctypes.byref(true),
        ctypes.byref(g_down),
        ctypes.byref(g_up),
    )
    return np.ascontiguousarray(state_out)


def rmn_extrap_lapserate(
    v_src: np.ndarray,
    state_src: np.ndarray,
    v_dst: np.ndarray,
    posn_0based: np.ndarray,
    state_dst: np.ndarray,
    *,
    guide_down: float,
    guide_up: float,
) -> np.ndarray:
    lib = _load_lib()
    assert lib is not None
    return _call_extrap8(
        lib._aether_extrap_lapserate8,  # type: ignore[attr-defined]
        v_src,
        state_src,
        v_dst,
        posn_0based,
        state_dst,
        guide_down=guide_down,
        guide_up=guide_up,
    )


def rmn_extrap_fixed(
    v_src: np.ndarray,
    state_src: np.ndarray,
    v_dst: np.ndarray,
    posn_0based: np.ndarray,
    state_dst: np.ndarray,
    *,
    guide_down: float,
    guide_up: float,
) -> np.ndarray:
    lib = _load_lib()
    assert lib is not None
    return _call_extrap8(
        lib._aether_extrap_fixed8,  # type: ignore[attr-defined]
        v_src,
        state_src,
        v_dst,
        posn_0based,
        state_dst,
        guide_down=guide_down,
        guide_up=guide_up,
    )


def rmn_pipeline_linear_extrap(
    v_src: np.ndarray,
    state_src: np.ndarray,
    v_dst: np.ndarray,
    *,
    mode: str,
    guide_down: float = 0.0,
    guide_up: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Clamped linear then Extrap1D (ezinterpv Visint). Return ``(posn, state)``."""
    posn, state = rmn_interp_linear_clamped(v_src, state_src, v_dst)
    mode_n = str(mode).strip().lower()
    if mode_n == "lapserate":
        state = rmn_extrap_lapserate(
            v_src,
            state_src,
            v_dst,
            posn,
            state,
            guide_down=guide_down,
            guide_up=guide_up,
        )
    elif mode_n == "fixed":
        state = rmn_extrap_fixed(
            v_src,
            state_src,
            v_dst,
            posn,
            state,
            guide_down=guide_down,
            guide_up=guide_up,
        )
    elif mode_n != "clamped":
        raise ValueError(f"unsupported oracle extrap mode {mode!r}")
    return posn, state


def rmn_pipeline_cubic_lagrange_extrap(
    v_src: np.ndarray,
    state_src: np.ndarray,
    v_dst: np.ndarray,
    *,
    mode: str,
    guide_down: float = 0.0,
    guide_up: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Clamped cubic-lagrange then Extrap1D. Return ``(posn, state)``."""
    posn, state = rmn_interp_cubic_lagrange_clamped(v_src, state_src, v_dst)
    mode_n = str(mode).strip().lower()
    if mode_n == "lapserate":
        state = rmn_extrap_lapserate(
            v_src,
            state_src,
            v_dst,
            posn,
            state,
            guide_down=guide_down,
            guide_up=guide_up,
        )
    elif mode_n == "fixed":
        state = rmn_extrap_fixed(
            v_src,
            state_src,
            v_dst,
            posn,
            state,
            guide_down=guide_down,
            guide_up=guide_up,
        )
    elif mode_n != "clamped":
        raise ValueError(f"unsupported oracle extrap mode {mode!r}")
    return posn, state


def rmn_pipeline_nearest_extrap(
    v_src: np.ndarray,
    state_src: np.ndarray,
    v_dst: np.ndarray,
    *,
    mode: str,
    guide_down: float = 0.0,
    guide_up: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Clamped nearest then Extrap1D. Return ``(posn, state)``."""
    posn, state = rmn_interp_nearest_clamped(v_src, state_src, v_dst)
    mode_n = str(mode).strip().lower()
    if mode_n == "lapserate":
        state = rmn_extrap_lapserate(
            v_src,
            state_src,
            v_dst,
            posn,
            state,
            guide_down=guide_down,
            guide_up=guide_up,
        )
    elif mode_n == "fixed":
        state = rmn_extrap_fixed(
            v_src,
            state_src,
            v_dst,
            posn,
            state,
            guide_down=guide_down,
            guide_up=guide_up,
        )
    elif mode_n != "clamped":
        raise ValueError(f"unsupported oracle extrap mode {mode!r}")
    return posn, state


def rmn_pipeline_cubic_with_derivs_extrap(
    v_src: np.ndarray,
    state_src: np.ndarray,
    state_deriv_src: np.ndarray,
    v_dst: np.ndarray,
    *,
    mode: str,
    guide_down: float = 0.0,
    guide_up: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Clamped cubic-with-derivs then Extrap1D on state. Return ``(posn, state, deriv)``."""
    posn, state, deriv = rmn_interp_cubic_with_derivs_clamped(
        v_src, state_src, state_deriv_src, v_dst
    )
    mode_n = str(mode).strip().lower()
    if mode_n == "lapserate":
        state = rmn_extrap_lapserate(
            v_src,
            state_src,
            v_dst,
            posn,
            state,
            guide_down=guide_down,
            guide_up=guide_up,
        )
    elif mode_n == "fixed":
        state = rmn_extrap_fixed(
            v_src,
            state_src,
            v_dst,
            posn,
            state,
            guide_down=guide_down,
            guide_up=guide_up,
        )
    elif mode_n != "clamped":
        raise ValueError(f"unsupported oracle extrap mode {mode!r}")
    return posn, state, deriv


def rmn_pipeline_visint(
    method: str,
    v_src: np.ndarray,
    state_src: np.ndarray,
    v_dst: np.ndarray,
    *,
    extrap: str = "clamped",
    guide_down: float = 0.0,
    guide_up: float = 0.0,
    state_deriv_src: Optional[np.ndarray] = None,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Visint-equivalent composed oracle (Interp1D clamp → Extrap1D)."""
    raw = str(method).strip().lower().replace("-", "").replace("_", "")
    if raw in ("linear",):
        _, state = rmn_pipeline_linear_extrap(
            v_src,
            state_src,
            v_dst,
            mode=extrap,
            guide_down=guide_down,
            guide_up=guide_up,
        )
        return state
    if raw in ("nearestneighbour", "nearest"):
        _, state = rmn_pipeline_nearest_extrap(
            v_src,
            state_src,
            v_dst,
            mode=extrap,
            guide_down=guide_down,
            guide_up=guide_up,
        )
        return state
    if raw in ("cubiclagrange",):
        _, state = rmn_pipeline_cubic_lagrange_extrap(
            v_src,
            state_src,
            v_dst,
            mode=extrap,
            guide_down=guide_down,
            guide_up=guide_up,
        )
        return state
    if raw in ("cubicwithderivs",):
        if state_deriv_src is None:
            raise ValueError("cubicwithderivs requires state_deriv_src")
        _, state, deriv = rmn_pipeline_cubic_with_derivs_extrap(
            v_src,
            state_src,
            state_deriv_src,
            v_dst,
            mode=extrap,
            guide_down=guide_down,
            guide_up=guide_up,
        )
        return state, deriv
    raise ValueError(f"unsupported visint method {method!r}")
