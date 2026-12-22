"""Optional libvgrid oracle for vertical V2 cube parity.

Pinned SSM (M3/V2)::

    . r.load.dot main/opt/intelcomp/master/inteloneapi-compiler_2025.3.1_amd64-64
    . r.load.dot rpn/libs/20250306/rmn_20.0.8-inteloneapi-2025.0.4_rhel-9-amd64-64
    . r.load.dot rpn/libs/20250306/vgrid_6.9.6.1-inteloneapi-2025.0.4_rhel-9-amd64-64
    . r.load.dot 
    pixi run test-vertical

Uses ``Cvgd_new_build_vert_*`` + ``Cvgd_levels_8``. Levels reshape from
Fortran ``(ni*nj*nk)`` k-outer → ``(n_ij, n_lev)``.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

import numpy as np
import pytest

_LIB: Optional[ctypes.CDLL] = None
_TRIED = False

_VGRID_SO = Path(
    "20250306/"
    "vgrid_6.9.6.1-inteloneapi-2025.0.4_rhel-9-amd64-64/lib/libvgrid.so"
)

VGD_OK = 0


def _find_libvgrid() -> Optional[Path]:
    if _VGRID_SO.is_file():
        return _VGRID_SO
    for part in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
        if not part:
            continue
        cand = Path(part) / "libvgrid.so"
        if cand.is_file() and "vgrid_6.9.6.1" in str(cand.resolve()):
            return cand
        if cand.is_file():
            return cand
    return None


def _preload_deps() -> None:
    """Load rmn/App first when present (libvgrid links librmn.so.20 / libApp)."""
    candidates = []
    for part in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
        if not part:
            continue
        for name in ("librmn.so", "libApp.so"):
            cand = Path(part) / name
            if cand.is_file():
                candidates.append(cand)
    candidates.extend(
        [
            Path(
                "20250306/"
                "rmn_20.0.8-inteloneapi-2025.0.4_rhel-9-amd64-64/lib/librmn.so"
            ),
            Path(
                "20250306/"
                "rmn_20.0.8-inteloneapi-2025.0.4_rhel-9-amd64-64/lib/libApp.so"
            ),
        ]
    )
    seen = set()
    for cand in candidates:
        key = str(cand.resolve()) if cand.is_file() else str(cand)
        if key in seen or not cand.is_file():
            continue
        seen.add(key)
        try:
            ctypes.CDLL(str(cand), mode=ctypes.RTLD_GLOBAL)
        except Exception:
            pass


def vgrid_available() -> bool:
    try:
        _load_lib()
        return _LIB is not None
    except Exception:
        return False


def require_vgrid():
    if not vgrid_available():
        pytest.skip(
            "libvgrid unavailable — load SSM "
            "main/opt/intelcomp/master/inteloneapi-compiler_2025.3.1_amd64-64 + "
            "rpn/libs/20250306/rmn_20.0.8-inteloneapi-2025.0.4_rhel-9-amd64-64 + "
            "rpn/libs/20250306/vgrid_6.9.6.1-inteloneapi-2025.0.4_rhel-9-amd64-64"
        )


def _load_lib() -> Optional[ctypes.CDLL]:
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    path = _find_libvgrid()
    if path is None:
        _LIB = None
        return None
    _preload_deps()
    lib = ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)

    lib.Cvgd_free.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.Cvgd_free.restype = None

    lib.Cvgd_levels_8.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
    ]
    lib.Cvgd_levels_8.restype = ctypes.c_int

    lib.Cvgd_new_build_vert_2001.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
    ]
    lib.Cvgd_new_build_vert_2001.restype = ctypes.c_int

    lib.Cvgd_new_build_vert_1001.argtypes = list(lib.Cvgd_new_build_vert_2001.argtypes)
    lib.Cvgd_new_build_vert_1001.restype = ctypes.c_int

    lib.Cvgd_new_build_vert_1002.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
    ]
    lib.Cvgd_new_build_vert_1002.restype = ctypes.c_int

    lib.Cvgd_new_build_vert_5005.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
    ]
    lib.Cvgd_new_build_vert_5005.restype = ctypes.c_int

    lib.Cvgd_new_build_vert_5002.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.Cvgd_new_build_vert_5002.restype = ctypes.c_int

    lib.Cvgd_levels_2ref_8.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
    ]
    lib.Cvgd_levels_2ref_8.restype = ctypes.c_int

    lib.Cvgd_new_build_vert_4001.argtypes = list(lib.Cvgd_new_build_vert_2001.argtypes)
    lib.Cvgd_new_build_vert_4001.restype = ctypes.c_int

    lib.Cvgd_new_build_vert_5100.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
    ]
    lib.Cvgd_new_build_vert_5100.restype = ctypes.c_int

    lib.Cvgd_new_build_vert_21001.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
    ]
    lib.Cvgd_new_build_vert_21001.restype = ctypes.c_int

    lib.Cvgd_new_build_vert_21002.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
    ]
    lib.Cvgd_new_build_vert_21002.restype = ctypes.c_int

    _LIB = lib
    return _LIB


class _Vgd:
    def __init__(self, handle: ctypes.c_void_p):
        self.handle = handle

    @property
    def ptr(self):
        return self.handle

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        lib = _load_lib()
        assert lib is not None
        if self.handle:
            lib.Cvgd_free(ctypes.byref(self.handle))
        return False


def _build_2001(a_m: np.ndarray, b_m: np.ndarray, ip1_m: np.ndarray) -> _Vgd:
    require_vgrid()
    lib = _load_lib()
    assert lib is not None
    a = np.ascontiguousarray(a_m, dtype=np.float64)
    b = np.ascontiguousarray(b_m, dtype=np.float64)
    ip1 = np.ascontiguousarray(ip1_m, dtype=np.int32)
    nk = int(a.size)
    self = ctypes.c_void_p()
    ier = lib.Cvgd_new_build_vert_2001(
        ctypes.byref(self),
        -1,
        -1,
        a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ip1.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        nk,
    )
    if ier != VGD_OK or not self.value:
        raise RuntimeError(f"Cvgd_new_build_vert_2001 failed ier={ier}")
    return _Vgd(self)


def _build_1001(a_m: np.ndarray, b_m: np.ndarray, ip1_m: np.ndarray) -> _Vgd:
    require_vgrid()
    lib = _load_lib()
    assert lib is not None
    a = np.ascontiguousarray(a_m, dtype=np.float64)
    b = np.ascontiguousarray(b_m, dtype=np.float64)
    ip1 = np.ascontiguousarray(ip1_m, dtype=np.int32)
    nk = int(a.size)
    self = ctypes.c_void_p()
    ier = lib.Cvgd_new_build_vert_1001(
        ctypes.byref(self),
        -1,
        -1,
        a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ip1.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        nk,
    )
    if ier != VGD_OK or not self.value:
        raise RuntimeError(f"Cvgd_new_build_vert_1001 failed ier={ier}")
    return _Vgd(self)


def _build_1002(
    a_m: np.ndarray, b_m: np.ndarray, ip1_m: np.ndarray, *, ptop: float = 1000.0
) -> _Vgd:
    require_vgrid()
    lib = _load_lib()
    assert lib is not None
    a = np.ascontiguousarray(a_m, dtype=np.float64)
    b = np.ascontiguousarray(b_m, dtype=np.float64)
    ip1 = np.ascontiguousarray(ip1_m, dtype=np.int32)
    nk = int(a.size)
    self = ctypes.c_void_p()
    ier = lib.Cvgd_new_build_vert_1002(
        ctypes.byref(self),
        -1,
        -1,
        float(ptop),
        a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ip1.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        nk,
    )
    if ier != VGD_OK or not self.value:
        raise RuntimeError(f"Cvgd_new_build_vert_1002 failed ier={ier}")
    return _Vgd(self)


def _build_5005(
    a_m: np.ndarray,
    b_m: np.ndarray,
    ip1_m: np.ndarray,
    a_t: np.ndarray,
    b_t: np.ndarray,
    ip1_t: np.ndarray,
    pref: float,
) -> _Vgd:
    require_vgrid()
    lib = _load_lib()
    assert lib is not None
    am = np.ascontiguousarray(a_m, dtype=np.float64)
    bm = np.ascontiguousarray(b_m, dtype=np.float64)
    at = np.ascontiguousarray(a_t, dtype=np.float64)
    bt = np.ascontiguousarray(b_t, dtype=np.float64)
    ipm = np.ascontiguousarray(ip1_m, dtype=np.int32)
    ipt = np.ascontiguousarray(ip1_t, dtype=np.int32)
    nl = int(am.size)
    if at.size != nl or ipt.size != nl:
        raise ValueError("5005 build expects equal nl for m and t tables")
    self = ctypes.c_void_p()
    ier = lib.Cvgd_new_build_vert_5005(
        ctypes.byref(self),
        -1,
        -1,
        float(pref),
        ctypes.c_float(0.0),
        ctypes.c_float(0.0),
        am.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        bm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        at.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        bt.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ipm.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ipt.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        nl,
    )
    if ier != VGD_OK or not self.value:
        raise RuntimeError(f"Cvgd_new_build_vert_5005 failed ier={ier}")
    return _Vgd(self)


def _build_5002(
    a_m: np.ndarray,
    b_m: np.ndarray,
    ip1_m: np.ndarray,
    a_t: np.ndarray,
    b_t: np.ndarray,
    ip1_t: np.ndarray,
    pref: float,
    *,
    ptop: float = 1000.0,
) -> _Vgd:
    require_vgrid()
    lib = _load_lib()
    assert lib is not None
    am = np.ascontiguousarray(a_m, dtype=np.float64)
    bm = np.ascontiguousarray(b_m, dtype=np.float64)
    at = np.ascontiguousarray(a_t, dtype=np.float64)
    bt = np.ascontiguousarray(b_t, dtype=np.float64)
    ipm = np.ascontiguousarray(ip1_m, dtype=np.int32)
    ipt = np.ascontiguousarray(ip1_t, dtype=np.int32)
    nl_m = int(am.size)
    nl_t = int(at.size)
    self = ctypes.c_void_p()
    ier = lib.Cvgd_new_build_vert_5002(
        ctypes.byref(self),
        -1,
        -1,
        float(ptop),
        float(pref),
        ctypes.c_float(0.0),
        ctypes.c_float(0.0),
        am.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        bm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        at.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        bt.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ipm.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ipt.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        nl_m,
        nl_t,
    )
    if ier != VGD_OK or not self.value:
        raise RuntimeError(f"Cvgd_new_build_vert_5002 failed ier={ier}")
    return _Vgd(self)


def cvgd_levels_8(
    vgd: _Vgd,
    ni: int,
    nj: int,
    ip1_list: np.ndarray,
    p0_pa: np.ndarray,
    *,
    in_log: bool,
) -> np.ndarray:
    """Return ``(n_ij, n_lev)`` cube from ``Cvgd_levels_8``."""
    require_vgrid()
    lib = _load_lib()
    assert lib is not None
    ip1 = np.ascontiguousarray(ip1_list, dtype=np.int32).reshape(-1)
    nk = int(ip1.size)
    n_ij = int(ni) * int(nj)
    p0 = np.ascontiguousarray(np.asarray(p0_pa, dtype=np.float64).reshape(-1))
    if p0.size == 1 and n_ij > 1:
        p0 = np.broadcast_to(p0, (n_ij,)).copy()
    if p0.size != n_ij:
        raise ValueError(f"p0 size {p0.size} != ni*nj {n_ij}")
    levels = np.empty(n_ij * nk, dtype=np.float64)
    ier = lib.Cvgd_levels_8(
        vgd.ptr,
        int(ni),
        int(nj),
        nk,
        ip1.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        levels.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        p0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        1 if in_log else 0,
    )
    if ier != VGD_OK:
        raise RuntimeError(f"Cvgd_levels_8 failed ier={ier}")
    # k-outer, ij-inner → (n_ij, n_lev)
    return levels.reshape(nk, n_ij).T.copy()


def rmn_levels_2001(
    a: np.ndarray,
    ip1: np.ndarray,
    p0_pa: np.ndarray,
    *,
    in_log: bool,
    ni: int = 1,
    nj: Optional[int] = None,
) -> np.ndarray:
    b = np.zeros_like(a, dtype=np.float64)
    with _build_2001(a, b, ip1) as vgd:
        if nj is None:
            n_ij = int(np.asarray(p0_pa).size)
            nj = max(n_ij // ni, 1)
        return cvgd_levels_8(vgd, ni, nj, ip1, p0_pa, in_log=in_log)


def rmn_levels_1001(
    a: np.ndarray,
    b: np.ndarray,
    ip1: np.ndarray,
    p0_pa: np.ndarray,
    *,
    in_log: bool,
    ni: int = 1,
    nj: Optional[int] = None,
) -> np.ndarray:
    with _build_1001(a, b, ip1) as vgd:
        if nj is None:
            n_ij = int(np.asarray(p0_pa).size)
            nj = max(n_ij // ni, 1)
        return cvgd_levels_8(vgd, ni, nj, ip1, p0_pa, in_log=in_log)


def rmn_levels_1002(
    a: np.ndarray,
    b: np.ndarray,
    ip1: np.ndarray,
    p0_pa: np.ndarray,
    *,
    in_log: bool,
    ptop: float = 1000.0,
    ni: int = 1,
    nj: Optional[int] = None,
) -> np.ndarray:
    with _build_1002(a, b, ip1, ptop=ptop) as vgd:
        if nj is None:
            n_ij = int(np.asarray(p0_pa).size)
            nj = max(n_ij // ni, 1)
        return cvgd_levels_8(vgd, ni, nj, ip1, p0_pa, in_log=in_log)


def rmn_levels_5005(
    a_m: np.ndarray,
    b_m: np.ndarray,
    ip1_m: np.ndarray,
    a_t: np.ndarray,
    b_t: np.ndarray,
    ip1_t: np.ndarray,
    ip1_list: np.ndarray,
    p0_pa: np.ndarray,
    pref: float,
    *,
    in_log: bool,
    ni: int = 1,
    nj: Optional[int] = None,
) -> np.ndarray:
    with _build_5005(a_m, b_m, ip1_m, a_t, b_t, ip1_t, pref) as vgd:
        if nj is None:
            n_ij = int(np.asarray(p0_pa).size)
            nj = max(n_ij // ni, 1)
        return cvgd_levels_8(vgd, ni, nj, ip1_list, p0_pa, in_log=in_log)


def rmn_levels_5002(
    a_m: np.ndarray,
    b_m: np.ndarray,
    ip1_m: np.ndarray,
    a_t: np.ndarray,
    b_t: np.ndarray,
    ip1_t: np.ndarray,
    ip1_list: np.ndarray,
    p0_pa: np.ndarray,
    pref: float,
    *,
    in_log: bool,
    ptop: float = 1000.0,
    ni: int = 1,
    nj: Optional[int] = None,
) -> np.ndarray:
    with _build_5002(a_m, b_m, ip1_m, a_t, b_t, ip1_t, pref, ptop=ptop) as vgd:
        if nj is None:
            n_ij = int(np.asarray(p0_pa).size)
            nj = max(n_ij // ni, 1)
        return cvgd_levels_8(vgd, ni, nj, ip1_list, p0_pa, in_log=in_log)


def cvgd_levels_2ref_8(
    vgd: _Vgd,
    ni: int,
    nj: int,
    ip1_list: np.ndarray,
    sfc: np.ndarray,
    sfc_ls: np.ndarray,
    *,
    in_log: bool,
) -> np.ndarray:
    """Return ``(n_ij, n_lev)`` from ``Cvgd_levels_2ref_8``."""
    require_vgrid()
    lib = _load_lib()
    assert lib is not None
    ip1 = np.ascontiguousarray(ip1_list, dtype=np.int32).reshape(-1)
    nk = int(ip1.size)
    n_ij = int(ni) * int(nj)
    s0 = np.ascontiguousarray(np.asarray(sfc, dtype=np.float64).reshape(-1))
    s1 = np.ascontiguousarray(np.asarray(sfc_ls, dtype=np.float64).reshape(-1))
    if s0.size == 1 and n_ij > 1:
        s0 = np.broadcast_to(s0, (n_ij,)).copy()
    if s1.size == 1 and n_ij > 1:
        s1 = np.broadcast_to(s1, (n_ij,)).copy()
    if s0.size != n_ij or s1.size != n_ij:
        raise ValueError("sfc / sfc_ls size mismatch with ni*nj")
    levels = np.empty(n_ij * nk, dtype=np.float64)
    ier = lib.Cvgd_levels_2ref_8(
        vgd.ptr,
        int(ni),
        int(nj),
        nk,
        ip1.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        levels.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        s0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        s1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        1 if in_log else 0,
    )
    if ier != VGD_OK:
        raise RuntimeError(f"Cvgd_levels_2ref_8 failed ier={ier}")
    return levels.reshape(nk, n_ij).T.copy()


def _build_4001(a_m: np.ndarray, b_m: np.ndarray, ip1_m: np.ndarray) -> _Vgd:
    require_vgrid()
    lib = _load_lib()
    assert lib is not None
    a = np.ascontiguousarray(a_m, dtype=np.float64)
    b = np.ascontiguousarray(b_m, dtype=np.float64)
    ip1 = np.ascontiguousarray(ip1_m, dtype=np.int32)
    self = ctypes.c_void_p()
    ier = lib.Cvgd_new_build_vert_4001(
        ctypes.byref(self),
        -1,
        -1,
        a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ip1.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        int(a.size),
    )
    if ier != VGD_OK or not self.value:
        raise RuntimeError(f"Cvgd_new_build_vert_4001 failed ier={ier}")
    return _Vgd(self)


def _build_5100(
    a_m, b_m, c_m, ip1_m, a_t, b_t, c_t, ip1_t, pref: float
) -> _Vgd:
    require_vgrid()
    lib = _load_lib()
    assert lib is not None
    arrays = [
        np.ascontiguousarray(x, dtype=np.float64)
        for x in (a_m, b_m, c_m, a_t, b_t, c_t)
    ]
    ipm = np.ascontiguousarray(ip1_m, dtype=np.int32)
    ipt = np.ascontiguousarray(ip1_t, dtype=np.int32)
    nl = int(arrays[0].size)
    self = ctypes.c_void_p()
    ier = lib.Cvgd_new_build_vert_5100(
        ctypes.byref(self),
        -1,
        -1,
        float(pref),
        ctypes.c_float(0.0),
        ctypes.c_float(0.0),
        ctypes.c_float(0.0),
        ctypes.c_float(0.0),
        arrays[0].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        arrays[1].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        arrays[2].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        arrays[3].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        arrays[4].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        arrays[5].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ipm.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ipt.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        nl,
    )
    if ier != VGD_OK or not self.value:
        raise RuntimeError(f"Cvgd_new_build_vert_5100 failed ier={ier}")
    return _Vgd(self)


def _build_21001(a_m, b_m, c_m, ip1_m, a_t, b_t, c_t, ip1_t) -> _Vgd:
    require_vgrid()
    lib = _load_lib()
    assert lib is not None
    arrays = [
        np.ascontiguousarray(x, dtype=np.float64)
        for x in (a_m, b_m, c_m, a_t, b_t, c_t)
    ]
    ipm = np.ascontiguousarray(ip1_m, dtype=np.int32)
    ipt = np.ascontiguousarray(ip1_t, dtype=np.int32)
    nl = int(arrays[0].size)
    self = ctypes.c_void_p()
    ier = lib.Cvgd_new_build_vert_21001(
        ctypes.byref(self),
        -1,
        -1,
        ctypes.c_float(0.0),
        ctypes.c_float(0.0),
        ctypes.c_float(1.0),  # rcoef3 != rcoef1 → enable MELS / 2-ref
        ctypes.c_float(1.0),
        arrays[0].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        arrays[1].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        arrays[2].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        arrays[3].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        arrays[4].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        arrays[5].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ipm.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ipt.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        nl,
    )
    if ier != VGD_OK or not self.value:
        raise RuntimeError(f"Cvgd_new_build_vert_21001 failed ier={ier}")
    return _Vgd(self)


def _build_21002(
    a_m, b_m, c_m, ip1_m, a_t, b_t, c_t, ip1_t, a_w, b_w, c_w, ip1_w
) -> _Vgd:
    require_vgrid()
    lib = _load_lib()
    assert lib is not None
    arrays = [
        np.ascontiguousarray(x, dtype=np.float64)
        for x in (a_m, b_m, c_m, a_t, b_t, c_t, a_w, b_w, c_w)
    ]
    ipm = np.ascontiguousarray(ip1_m, dtype=np.int32)
    ipt = np.ascontiguousarray(ip1_t, dtype=np.int32)
    ipw = np.ascontiguousarray(ip1_w, dtype=np.int32)
    nl = int(arrays[0].size)
    self = ctypes.c_void_p()
    ier = lib.Cvgd_new_build_vert_21002(
        ctypes.byref(self),
        -1,
        -1,
        ctypes.c_float(0.0),
        ctypes.c_float(0.0),
        ctypes.c_float(1.0),  # rcoef3 != rcoef1 → enable MELS / 2-ref
        ctypes.c_float(1.0),
        arrays[0].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        arrays[1].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        arrays[2].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        arrays[3].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        arrays[4].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        arrays[5].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        arrays[6].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        arrays[7].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        arrays[8].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ipm.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ipt.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ipw.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        nl,
    )
    if ier != VGD_OK or not self.value:
        raise RuntimeError(f"Cvgd_new_build_vert_21002 failed ier={ier}")
    return _Vgd(self)


def rmn_levels_4001(
    a: np.ndarray,
    ip1: np.ndarray,
    *,
    ni: int = 1,
    nj: int = 1,
) -> np.ndarray:
    b = np.zeros_like(a, dtype=np.float64)
    dummy = np.zeros(ni * nj, dtype=np.float64)
    with _build_4001(a, b, ip1) as vgd:
        return cvgd_levels_8(vgd, ni, nj, ip1, dummy, in_log=False)


def rmn_levels_5100(
    a_m, b_m, c_m, ip1_m, a_t, b_t, c_t, ip1_t, ip1_list, p0, p0_ls, pref, *, in_log, ni=1, nj=None
) -> np.ndarray:
    with _build_5100(a_m, b_m, c_m, ip1_m, a_t, b_t, c_t, ip1_t, pref) as vgd:
        if nj is None:
            nj = max(int(np.asarray(p0).size) // ni, 1)
        return cvgd_levels_2ref_8(vgd, ni, nj, ip1_list, p0, p0_ls, in_log=in_log)


def rmn_levels_21001(
    a_m, b_m, c_m, ip1_m, a_t, b_t, c_t, ip1_t, ip1_list, zs, zls, *, ni=1, nj=None
) -> np.ndarray:
    with _build_21001(a_m, b_m, c_m, ip1_m, a_t, b_t, c_t, ip1_t) as vgd:
        if nj is None:
            nj = max(int(np.asarray(zs).size) // ni, 1)
        return cvgd_levels_2ref_8(vgd, ni, nj, ip1_list, zs, zls, in_log=False)


def rmn_levels_21002(
    a_m, b_m, c_m, ip1_m, a_t, b_t, c_t, ip1_t, a_w, b_w, c_w, ip1_w, ip1_list, zs, zls, *, ni=1, nj=None
) -> np.ndarray:
    with _build_21002(
        a_m, b_m, c_m, ip1_m, a_t, b_t, c_t, ip1_t, a_w, b_w, c_w, ip1_w
    ) as vgd:
        if nj is None:
            nj = max(int(np.asarray(zs).size) // ni, 1)
        return cvgd_levels_2ref_8(vgd, ni, nj, ip1_list, zs, zls, in_log=False)
