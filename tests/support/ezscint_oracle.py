"""Optional ezscint ``gdllsval`` field oracle (H3).

Pinned SSM (same stack as horizontal georef)::

    . r.load.dot rpn/libs/20260316-beta/rmn_20.1.0-b6-inteloneapi-2025.1.0_rhel-9-amd64-64
    pixi run test-ezscint
"""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from support.rmn_grid_oracle import (
    _load_lib,
    encode_l_igs,
    ezgdef_fmem,
    require_rmn_grid,
    rmn_grid_available,
)


def ezscint_available() -> bool:
    if not rmn_grid_available():
        return False
    try:
        lib = _load_lib()
        return hasattr(lib, "c_gdllsval") and hasattr(lib, "c_ezsetopt")
    except Exception:
        return False


def require_ezscint():
    require_rmn_grid()
    if not ezscint_available():
        pytest.skip("librmn c_gdllsval / c_ezsetopt unavailable")


def ezsetopt(option: str, value: str) -> None:
    lib = _load_lib()
    lib.c_ezsetopt.restype = ctypes.c_int32
    lib.c_ezsetopt.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    icode = int(lib.c_ezsetopt(option.encode("ascii"), value.encode("ascii")))
    if icode < 0:
        raise RuntimeError(f"c_ezsetopt({option!r},{value!r}) -> {icode}")


def gdllsval(
    gdid: int,
    zin_ni_nj: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
) -> np.ndarray:
    """Sample ``zin`` (Fortran ni×nj float32) at lat/lon points → 1-D float64."""
    lib = _load_lib()
    lib.c_gdllsval.restype = ctypes.c_int32
    lib.c_gdllsval.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
    ]
    zin = np.asfortranarray(np.asarray(zin_ni_nj, dtype=np.float32))
    lat_a = np.ascontiguousarray(np.asarray(lat, dtype=np.float32).ravel())
    lon_a = np.ascontiguousarray(np.asarray(lon, dtype=np.float32).ravel())
    n = int(lat_a.size)
    zout = np.empty(n, dtype=np.float32)
    icode = int(
        lib.c_gdllsval(
            int(gdid),
            zout.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            zin.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            lat_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            lon_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n,
        )
    )
    if icode < 0:
        raise RuntimeError(f"c_gdllsval failed icode={icode}")
    return zout.astype(np.float64)


def define_synth_l_gdid(
    ni: int,
    nj: int,
    *,
    lat0: float,
    lon0: float,
    dlat: float,
    dlon: float,
) -> int:
    igs = encode_l_igs(lat0, lon0, dlat, dlon)
    return ezgdef_fmem(ni, nj, "L", ig1=igs[0], ig2=igs[1], ig3=igs[2], ig4=igs[3])
