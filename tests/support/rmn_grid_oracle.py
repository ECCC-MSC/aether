"""Optional librmn ezscint geometry oracle (H1).

Pinned SSM (same stack as horizontal georef)::

    . r.load.dot rpn/libs/20260316-beta/rmn_20.1.0-b6-inteloneapi-2025.1.0_rhel-9-amd64-64
    . r.load.dot 
    pixi run test-horizontal

Uses ``c_ezgdef_fmem`` + ``c_gdll`` (float32 meshes compared as float64 after wrap).
Also ``c_gdxyfll`` / ``c_gdllfxy`` for ll↔xy (1-based; subtract 1 for aether).

Test oracles only — not imported by shipped ``aether`` package.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pytest

from aether.rpn_grids import wrap_longitude

_LIB: Optional[ctypes.CDLL] = None
_TRIED = False

_RMN_SO_CANDIDATES = (
    Path(
        "20260316-beta/"
        "rmn_20.1.0-b6-inteloneapi-2025.1.0_rhel-9-graniterapids-64/lib/librmn.so"
    ),
    Path(
        "20260316-beta/"
        "rmn_20.1.0-b6-inteloneapi-2025.1.0_rhel-9-amd64-64/lib/librmn.so"
    ),
)

GEOMETRY_ATOL = 1e-4


def _find_librmn() -> Optional[Path]:
    for p in _RMN_SO_CANDIDATES:
        if p.is_file():
            return p
    for part in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
        if not part:
            continue
        cand = Path(part) / "librmn.so"
        if cand.is_file():
            return cand
    return None


def _load_lib() -> ctypes.CDLL:
    global _LIB, _TRIED
    if _LIB is not None:
        return _LIB
    if _TRIED and _LIB is None:
        raise OSError("librmn unavailable")
    _TRIED = True
    path = _find_librmn()
    if path is None:
        raise OSError("librmn.so not found (load rmn 20.1.0-b6 SSM)")
    app = path.parent / "libApp.so"
    if app.is_file():
        ctypes.CDLL(str(app), mode=ctypes.RTLD_GLOBAL)
    lib = ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
    lib.c_ezgdef_fmem.restype = ctypes.c_int32
    lib.c_ezgdef_fmem.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.c_ezgdef_ffile.restype = ctypes.c_int32
    lib.c_ezgdef_ffile.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.c_fnom.restype = ctypes.c_int32
    lib.c_fnom.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int32,
    ]
    lib.c_fstouv.restype = ctypes.c_int32
    lib.c_fstouv.argtypes = [ctypes.c_int32, ctypes.c_char_p]
    lib.c_fstfrm.restype = ctypes.c_int32
    lib.c_fstfrm.argtypes = [ctypes.c_int32]
    lib.c_fclos.restype = ctypes.c_int32
    lib.c_fclos.argtypes = [ctypes.c_int32]
    lib.c_gdll.restype = ctypes.c_int32
    lib.c_gdll.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.c_gdxyfll.restype = ctypes.c_int32
    lib.c_gdxyfll.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
    ]
    lib.c_gdllfxy.restype = ctypes.c_int32
    lib.c_gdllfxy.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
    ]
    lib.cxgaig_.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
    ]
    _LIB = lib
    return lib


def rmn_grid_available() -> bool:
    try:
        _load_lib()
        return True
    except Exception:
        return False


def require_rmn_grid():
    if not rmn_grid_available():
        pytest.skip(
            "librmn ezscint unavailable — load SSM "
            "rmn_20.1.0-b6 (amd64 or graniterapids)"
        )


def encode_l_igs(
    lat0: float, lon0: float, dlat: float, dlon: float
) -> Tuple[int, int, int, int]:
    lib = _load_lib()
    ig1 = ctypes.c_int32()
    ig2 = ctypes.c_int32()
    ig3 = ctypes.c_int32()
    ig4 = ctypes.c_int32()
    a = ctypes.c_float(lat0)
    b = ctypes.c_float(lon0)
    c = ctypes.c_float(dlat)
    d = ctypes.c_float(dlon)
    lib.cxgaig_(
        b"L",
        ctypes.byref(ig1),
        ctypes.byref(ig2),
        ctypes.byref(ig3),
        ctypes.byref(ig4),
        ctypes.byref(a),
        ctypes.byref(b),
        ctypes.byref(c),
        ctypes.byref(d),
        1,
    )
    return int(ig1.value), int(ig2.value), int(ig3.value), int(ig4.value)


def encode_e_igs(
    xlat1: float, xlon1: float, xlat2: float, xlon2: float
) -> Tuple[int, int, int, int]:
    """Encode E-grid poles via librmn ``cxgaig('E')``."""
    lib = _load_lib()
    ig1 = ctypes.c_int32()
    ig2 = ctypes.c_int32()
    ig3 = ctypes.c_int32()
    ig4 = ctypes.c_int32()
    a = ctypes.c_float(xlat1)
    b = ctypes.c_float(xlon1)
    c = ctypes.c_float(xlat2)
    d = ctypes.c_float(xlon2)
    lib.cxgaig_(
        b"E",
        ctypes.byref(ig1),
        ctypes.byref(ig2),
        ctypes.byref(ig3),
        ctypes.byref(ig4),
        ctypes.byref(a),
        ctypes.byref(b),
        ctypes.byref(c),
        ctypes.byref(d),
        1,
    )
    return int(ig1.value), int(ig2.value), int(ig3.value), int(ig4.value)


def gdxyfll(
    gdid: int, lat: np.ndarray, lon: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """librmn ``c_gdxyfll`` → **1-based** fractional indices (same shape as input)."""
    lib = _load_lib()
    lat_a = np.ascontiguousarray(np.asarray(lat, dtype=np.float32).ravel())
    lon_a = np.ascontiguousarray(np.asarray(lon, dtype=np.float32).ravel())
    n = int(lat_a.size)
    if int(lon_a.size) != n:
        raise ValueError(f"lat/lon size mismatch: {lat_a.size} vs {lon_a.size}")
    x_buf = (ctypes.c_float * n)()
    y_buf = (ctypes.c_float * n)()
    icode = int(
        lib.c_gdxyfll(
            int(gdid),
            x_buf,
            y_buf,
            lat_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            lon_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n,
        )
    )
    if icode != 0:
        raise RuntimeError(f"c_gdxyfll failed icode={icode}")
    shape = np.asarray(lat).shape
    x = np.ctypeslib.as_array(x_buf).astype(np.float64).reshape(shape)
    y = np.ctypeslib.as_array(y_buf).astype(np.float64).reshape(shape)
    return x, y


def gdllfxy(
    gdid: int, x: np.ndarray, y: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """librmn ``c_gdllfxy`` with **1-based** ``x,y`` → ``(lon, lat)`` aether-wrapped."""
    lib = _load_lib()
    x_a = np.ascontiguousarray(np.asarray(x, dtype=np.float32).ravel())
    y_a = np.ascontiguousarray(np.asarray(y, dtype=np.float32).ravel())
    n = int(x_a.size)
    if int(y_a.size) != n:
        raise ValueError(f"x/y size mismatch: {x_a.size} vs {y_a.size}")
    lat_buf = (ctypes.c_float * n)()
    lon_buf = (ctypes.c_float * n)()
    icode = int(
        lib.c_gdllfxy(
            int(gdid),
            lat_buf,
            lon_buf,
            x_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n,
        )
    )
    if icode != 0:
        raise RuntimeError(f"c_gdllfxy failed icode={icode}")
    shape = np.asarray(x).shape
    lat = np.ctypeslib.as_array(lat_buf).astype(np.float64).reshape(shape)
    lon = wrap_longitude(
        np.ctypeslib.as_array(lon_buf).astype(np.float64).reshape(shape)
    )
    return lon, lat


def ezgdef_fmem(
    ni: int,
    nj: int,
    grtyp: str,
    *,
    ig1: int = 0,
    ig2: int = 0,
    ig3: int = 0,
    ig4: int = 0,
    ax: Optional[np.ndarray] = None,
    ay: Optional[np.ndarray] = None,
    grref: str = "",
) -> int:
    """Define a grid in ezscint; return gdid (≥0)."""
    lib = _load_lib()
    ax_ptr = ay_ptr = None
    ax_buf = ay_buf = None
    if ax is not None:
        ax_buf = np.ascontiguousarray(np.asarray(ax, dtype=np.float32).ravel())
        ax_ptr = ax_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    if ay is not None:
        ay_buf = np.ascontiguousarray(np.asarray(ay, dtype=np.float32).ravel())
        ay_ptr = ay_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    gdid = int(
        lib.c_ezgdef_fmem(
            int(ni),
            int(nj),
            grtyp.encode("ascii")[:1],
            (grref or "").encode("ascii")[:1] if grref else b"",
            int(ig1),
            int(ig2),
            int(ig3),
            int(ig4),
            ax_ptr,
            ay_ptr,
        )
    )
    if gdid < 0:
        raise RuntimeError(f"c_ezgdef_fmem failed gdid={gdid} grtyp={grtyp!r}")
    if ax_buf is not None or ay_buf is not None:
        ezgdef_fmem._keepalive = getattr(ezgdef_fmem, "_keepalive", [])  # type: ignore[attr-defined]
        ezgdef_fmem._keepalive.append((ax_buf, ay_buf))  # type: ignore[attr-defined]
    return gdid


def ezgdef_ffile(
    ni: int,
    nj: int,
    grtyp: str,
    *,
    ig1: int,
    ig2: int,
    ig3: int,
    ig4: int,
    iunit: int,
) -> int:
    """Define a grid from FST navigational records (``##`` / ``>>`` / ``^^``)."""
    lib = _load_lib()
    gdid = int(
        lib.c_ezgdef_ffile(
            int(ni),
            int(nj),
            grtyp.encode("ascii")[:1],
            int(ig1),
            int(ig2),
            int(ig3),
            int(ig4),
            int(iunit),
        )
    )
    if gdid < 0:
        raise RuntimeError(
            f"c_ezgdef_ffile failed gdid={gdid} grtyp={grtyp!r} "
            f"igs=({ig1},{ig2},{ig3},{ig4}) iunit={iunit}"
        )
    return gdid


def fst_open_ro(path: Path | str) -> int:
    """``c_fnom`` + ``c_fstouv`` read-only; return Fortran unit number."""
    lib = _load_lib()
    key = str(Path(path).resolve())
    cache = getattr(fst_open_ro, "_cache", None)
    if cache is None:
        fst_open_ro._cache = {}  # type: ignore[attr-defined]
        cache = fst_open_ro._cache  # type: ignore[attr-defined]
    if key in cache:
        return int(cache[key])
    iun = ctypes.c_int32(0)
    ier = int(
        lib.c_fnom(
            ctypes.byref(iun),
            key.encode("utf-8"),
            b"RND+R/O",
            0,
        )
    )
    if ier < 0 or iun.value <= 0:
        raise RuntimeError(f"c_fnom failed ier={ier} path={path}")
    ier = int(lib.c_fstouv(iun.value, b"RND"))
    if ier < 0:
        lib.c_fclos(iun.value)
        raise RuntimeError(f"c_fstouv failed ier={ier} path={path}")
    cache[key] = int(iun.value)
    return int(iun.value)


def fst_close(iunit: int) -> None:
    """No-op for cached units (see ``fst_open_ro``)."""
    del iunit


def gdll_lonlat(gdid: int, ni: int, nj: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return aether-layout ``(lon, lat)`` each shaped ``(nj, ni)``, lon wrapped."""
    lib = _load_lib()
    n = int(ni) * int(nj)
    lat_buf = (ctypes.c_float * n)()
    lon_buf = (ctypes.c_float * n)()
    icode = int(lib.c_gdll(int(gdid), lat_buf, lon_buf))
    if icode != 0:
        raise RuntimeError(f"c_gdll failed icode={icode}")
    lat = np.ctypeslib.as_array(lat_buf).reshape(int(nj), int(ni)).astype(np.float64)
    lon = wrap_longitude(
        np.ctypeslib.as_array(lon_buf).reshape(int(nj), int(ni)).astype(np.float64)
    )
    return lon, lat


def gdll_from_params(
    ni: int,
    nj: int,
    grtyp: str,
    *,
    ig1: int = 0,
    ig2: int = 0,
    ig3: int = 0,
    ig4: int = 0,
    ax: Optional[np.ndarray] = None,
    ay: Optional[np.ndarray] = None,
    grref: str = "",
) -> Tuple[np.ndarray, np.ndarray]:
    gdid = ezgdef_fmem(
        ni, nj, grtyp, ig1=ig1, ig2=ig2, ig3=ig3, ig4=ig4, ax=ax, ay=ay, grref=grref
    )
    return gdll_lonlat(gdid, ni, nj)


def gdll_synth_l(
    ni: int,
    nj: int,
    *,
    lat0: float,
    lon0: float,
    dlat: float,
    dlon: float,
) -> Tuple[np.ndarray, np.ndarray]:
    igs = encode_l_igs(lat0, lon0, dlat, dlon)
    return gdll_from_params(ni, nj, "L", ig1=igs[0], ig2=igs[1], ig3=igs[2], ig4=igs[3])


def angular_max_abs(a: np.ndarray, b: np.ndarray, *, periodic: bool = False) -> float:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    d = np.abs(aa - bb)
    if periodic:
        d = np.minimum(d, 360.0 - d)
    return float(np.nanmax(d))


def assert_lonlat_close(
    lon_a: np.ndarray,
    lat_a: np.ndarray,
    lon_b: np.ndarray,
    lat_b: np.ndarray,
    *,
    atol: float = GEOMETRY_ATOL,
    label: str = "",
) -> None:
    dlon = angular_max_abs(lon_a, lon_b, periodic=True)
    dlat = angular_max_abs(lat_a, lat_b, periodic=False)
    assert dlon <= atol and dlat <= atol, (
        f"{label} max|Δlon|={dlon:.6g} max|Δlat|={dlat:.6g} (atol={atol})"
    )
