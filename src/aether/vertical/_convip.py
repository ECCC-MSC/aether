"""Optional librmn convip_plus decode for 5005 surface-force (hyb/kind)."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional, Tuple

_LIB: Optional[ctypes.CDLL] = None
_TRIED = False
_FN = None


def _find_librmn() -> Optional[Path]:
    candidates = (
        Path(
            "20260224/"
            "rmn_20.0.16-nvhpc-25.9.0_rhel-9-amd64-64/lib/librmn.so"
        ),
    )
    for p in candidates:
        if p.is_file():
            return p
    for part in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
        if not part:
            continue
        cand = Path(part) / "librmn.so"
        if cand.is_file():
            return cand
    return None


def _load() -> bool:
    global _LIB, _TRIED, _FN
    if _TRIED:
        return _FN is not None
    _TRIED = True
    path = _find_librmn()
    if path is None:
        return False
    try:
        lib = ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
        # Fortran: convip_plus(ip, level, kind, mode, format, flag)
        fn = getattr(lib, "convip_plus_", None) or getattr(lib, "convip_plus", None)
        if fn is None:
            return False
        fn.restype = None
        _LIB = lib
        _FN = fn
        return True
    except Exception:
        return False


def ip1_to_hyb_kind(ip1: int) -> Tuple[float, int]:
    """Decode ip1 → (level, kind) via convip_plus mode=-1. Raises if unavailable."""
    if not _load() or _FN is None:
        raise RuntimeError("librmn convip_plus unavailable")
    ip = ctypes.c_int(int(ip1))
    level = ctypes.c_float(0.0)
    kind = ctypes.c_int(0)
    mode = ctypes.c_int(-1)
    fmt = ctypes.c_char(b" ")
    flag = ctypes.c_int(0)
    _FN(
        ctypes.byref(ip),
        ctypes.byref(level),
        ctypes.byref(kind),
        ctypes.byref(mode),
        ctypes.byref(fmt),
        ctypes.byref(flag),
    )
    return float(level.value), int(kind.value)
