"""Optional georef ZRefInterp oracle for vertical V3 parity (M5).

Uses ctypes against ``libgeoref`` on the **horizontal** georef SSM stack
(same as ``test-georef``). Recommended::

    . r.load.dot rpn/libs/20260316-beta/vgrid_6.9.11.1-inteloneapi-2025.1.0_rhel-9-graniterapids-64
    . r.load.dot rpn/libs/20260316-beta/rmn_20.1.0-b6-inteloneapi-2025.1.0_rhel-9-graniterapids-64
    . r.load.dot rpn/libs/20260316-beta/georef_1.6.0-inteloneapi-2025.1.0_rhel-9-graniterapids-64
    . r.load.dot 
    pixi run test-georef-vertical

``ZRefInterp_Options`` is process-global and OR-sticky — call once per process
(fork per matrix cell from tests).
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pytest

# ZRef.h
LVL_PRES = 2

# ZRefInterp.h option bits (for docs / SetOptioni experiments)
ZRNEAREST_NEIGHBOUR = 0x001
ZRLINEAR = 0x002
ZRCUBIC_WITH_DERIV = 0x004
ZRCUBIC_LAGRANGE = 0x008
ZRCLAMPED = 0x010
ZRLAPSERATE = 0x020

_LIB: Optional[ctypes.CDLL] = None
_TRIED = False

_GEOREF_SO_CANDIDATES = (
    Path(
        "20260316-beta/"
        "georef_1.6.0-inteloneapi-2025.1.0_rhel-9-graniterapids-64/lib/libgeoref.so"
    ),
    Path(
        "20260316-beta/"
        "georef_1.6.0-inteloneapi-2025.1.0_rhel-9-amd64-64/lib/libgeoref.so"
    ),
)


def _find_libgeoref() -> Optional[Path]:
    for p in _GEOREF_SO_CANDIDATES:
        if p.is_file():
            return p
    for part in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
        if not part:
            continue
        for name in ("libgeoref.so", "libgeoref.so.1.6.0"):
            cand = Path(part) / name
            if cand.is_file():
                return cand
    return None


def _load_lib() -> Optional[ctypes.CDLL]:
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    path = _find_libgeoref()
    if path is None:
        _LIB = None
        return None
    lib = ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)

    lib.ZRef_Define.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.ZRef_Define.restype = ctypes.c_void_p

    lib.ZRef_Free.argtypes = [ctypes.c_void_p]
    lib.ZRef_Free.restype = ctypes.c_int32

    lib.ZRefInterp_SetOption.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.ZRefInterp_SetOption.restype = ctypes.c_int32

    lib.ZRefInterp_SetOptioni.argtypes = [ctypes.c_uint8]
    lib.ZRefInterp_SetOptioni.restype = ctypes.c_int32

    lib.ZRefInterp_Define.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.ZRefInterp_Define.restype = ctypes.c_void_p

    lib.ZRefInterp.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_float,
        ctypes.c_float,
    ]
    lib.ZRefInterp.restype = ctypes.c_int32

    lib.ZRefInterp_Free.argtypes = [ctypes.c_void_p]
    lib.ZRefInterp_Free.restype = ctypes.c_int32

    _LIB = lib
    return _LIB


def zref_available() -> bool:
    try:
        return _load_lib() is not None
    except OSError:
        return False


def require_zref() -> None:
    if not zref_available():
        pytest.skip(
            "libgeoref ZRefInterp unavailable — load horizontal georef 1.6.0 SSM "
            "(graniterapids), then pixi run test-georef-vertical"
        )


def _f32_levels(levels_mb: np.ndarray) -> Tuple[np.ndarray, ctypes.POINTER(ctypes.c_float)]:
    arr = np.ascontiguousarray(np.asarray(levels_mb, dtype=np.float32).reshape(-1))
    ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    return arr, ptr


def _as_fortran_f32(state_c: np.ndarray) -> np.ndarray:
    """``(n_ij, n_lev)`` C → Fortran layout for librmn / ZRefInterp."""
    a = np.asarray(state_c, dtype=np.float32)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    return np.asfortranarray(a)


def zref_interp_pres(
    src_levels_mb: np.ndarray,
    dst_levels_mb: np.ndarray,
    state_in_c: np.ndarray,
    *,
    ni: int,
    nj: int,
    interp_degree: str,
    extrap_degree: str,
    extrap_guide_down: float = 0.0,
    extrap_guide_up: float = 0.0,
    state_deriv_in_c: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Run one ZRefInterp on LVL_PRES; return ``(n_ij, n_dst)`` float32 C-order.

    Must be the only ZRefInterp option/define usage in this process (sticky opts).
    """
    require_zref()
    lib = _load_lib()
    assert lib is not None

    n_ij = int(ni) * int(nj)
    state_in = _as_fortran_f32(state_in_c)
    if state_in.shape[0] != n_ij:
        raise ValueError(f"state n_ij {state_in.shape[0]} != ni*nj {n_ij}")

    src_arr, src_ptr = _f32_levels(src_levels_mb)
    dst_arr, dst_ptr = _f32_levels(dst_levels_mb)
    n_src = int(src_arr.size)
    n_dst = int(dst_arr.size)
    if state_in.shape[1] != n_src:
        raise ValueError(f"state n_lev {state_in.shape[1]} != src {n_src}")

    # Sticky OR — set once in this process
    rc = lib.ZRefInterp_SetOption(
        b"INTERP_DEGREE", str(interp_degree).strip().upper().encode("ascii")
    )
    if rc == 0:
        raise RuntimeError("ZRefInterp_SetOption INTERP_DEGREE failed")
    rc = lib.ZRefInterp_SetOption(
        b"EXTRAP_DEGREE", str(extrap_degree).strip().upper().encode("ascii")
    )
    if rc == 0:
        raise RuntimeError("ZRefInterp_SetOption EXTRAP_DEGREE failed")

    z_src = lib.ZRef_Define(LVL_PRES, n_src, src_ptr)
    z_dst = lib.ZRef_Define(LVL_PRES, n_dst, dst_ptr)
    if not z_src or not z_dst:
        raise RuntimeError("ZRef_Define failed")

    interp = None
    try:
        # Keep level arrays alive across Define (copies inside, but be safe)
        _keep = (src_arr, dst_arr)
        del _keep
        interp = lib.ZRefInterp_Define(z_dst, z_src, int(ni), int(nj))
        if not interp:
            raise RuntimeError("ZRefInterp_Define failed")

        state_out = np.empty((n_ij, n_dst), dtype=np.float32, order="F")
        deriv_in_ptr = None
        deriv_out_ptr = None
        deriv_out = None
        if state_deriv_in_c is not None:
            deriv_in = _as_fortran_f32(state_deriv_in_c)
            if deriv_in.shape != state_in.shape:
                raise ValueError("deriv_in shape must match state_in")
            deriv_out = np.empty_like(state_out)
            deriv_in_ptr = deriv_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            deriv_out_ptr = deriv_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        # CLAMPED path returns 0 after success; treat only Define failure as hard error
        lib.ZRefInterp(
            interp,
            state_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            state_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            deriv_out_ptr,
            deriv_in_ptr,
            ctypes.c_float(extrap_guide_down),
            ctypes.c_float(extrap_guide_up),
        )
        return np.ascontiguousarray(state_out)
    finally:
        if interp:
            lib.ZRefInterp_Free(interp)
        # ZRefInterp_Free frees ZRefs it holds; do not double-free if Define failed
        # When Define succeeds, Free decrements ZRefs. When Define fails, free manually.
        if not interp:
            if z_src:
                lib.ZRef_Free(z_src)
            if z_dst:
                lib.ZRef_Free(z_dst)
