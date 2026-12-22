"""Dump vcode-5005 A/B/ip1 tables from an FST !! record (TestVI fixture source).

Requires SSM librmn + libvgrid (see tests/support/vgrid_oracle.py header).
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import numpy as np

_RMN_DIR = Path(
    "20250306/"
    "rmn_20.0.8-inteloneapi-2025.0.4_rhel-9-amd64-64/lib"
)
_VGD_SO = Path(
    "20250306/"
    "vgrid_6.9.6.1-inteloneapi-2025.0.4_rhel-9-amd64-64/lib/libvgrid.so"
)


def _load():
    ctypes.CDLL(str(_RMN_DIR / "libApp.so"), mode=ctypes.RTLD_GLOBAL)
    rmn = ctypes.CDLL(str(_RMN_DIR / "librmn.so"), mode=ctypes.RTLD_GLOBAL)
    vgd = ctypes.CDLL(str(_VGD_SO), mode=ctypes.RTLD_GLOBAL)

    rmn.c_fnom.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    rmn.c_fnom.restype = ctypes.c_int
    rmn.c_fstouv.argtypes = [ctypes.c_int, ctypes.c_char_p]
    rmn.c_fstouv.restype = ctypes.c_int
    rmn.c_fstfrm.argtypes = [ctypes.c_int]
    rmn.c_fclos.argtypes = [ctypes.c_int]

    vgd.Cvgd_new_read.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    vgd.Cvgd_new_read.restype = ctypes.c_int
    vgd.Cvgd_get_double_1d.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_double)),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
    ]
    vgd.Cvgd_get_double_1d.restype = ctypes.c_int
    vgd.Cvgd_get_int_1d.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_int)),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
    ]
    vgd.Cvgd_get_int_1d.restype = ctypes.c_int
    vgd.Cvgd_get_float.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    vgd.Cvgd_get_float.restype = ctypes.c_int
    return rmn, vgd


def _get_f64(vgd, self_p, key):
    ptr = ctypes.POINTER(ctypes.c_double)()
    nk = ctypes.c_int(0)
    ier = vgd.Cvgd_get_double_1d(self_p, key.encode(), ctypes.byref(ptr), ctypes.byref(nk), 0)
    if ier != 0:
        raise RuntimeError(f"Cvgd_get_double_1d({key}) ier={ier}")
    return np.array([ptr[i] for i in range(nk.value)], dtype=np.float64)


def _get_i32(vgd, self_p, key):
    ptr = ctypes.POINTER(ctypes.c_int)()
    nk = ctypes.c_int(0)
    ier = vgd.Cvgd_get_int_1d(self_p, key.encode(), ctypes.byref(ptr), ctypes.byref(nk), 0)
    if ier != 0:
        raise RuntimeError(f"Cvgd_get_int_1d({key}) ier={ier}")
    return np.array([ptr[i] for i in range(nk.value)], dtype=np.int64)


def main(path: str) -> int:
    rmn, vgd = _load()
    unit = ctypes.c_int(0)
    ier = rmn.c_fnom(ctypes.byref(unit), path.encode(), b"STD+RND+OLD+R/O", 0)
    if ier < 0:
        raise RuntimeError(f"c_fnom ier={ier}")
    if rmn.c_fstouv(unit, b"RND") < 0:
        raise RuntimeError("c_fstouv failed")

    self_p = ctypes.c_void_p()
    ier = vgd.Cvgd_new_read(ctypes.byref(self_p), unit.value, -1, -1, -1, -1)
    if ier != 0:
        raise RuntimeError(f"Cvgd_new_read ier={ier}")

    pref = ctypes.c_float(0.0)
    vgd.Cvgd_get_float(self_p, b"PREF", ctypes.byref(pref), 0)

    out = {
        "PREF": float(pref.value),
        "VIPM": _get_i32(vgd, self_p, "VIPM"),
        "VIPT": _get_i32(vgd, self_p, "VIPT"),
        "CA_M": _get_f64(vgd, self_p, "CA_M"),
        "CB_M": _get_f64(vgd, self_p, "CB_M"),
        "CA_T": _get_f64(vgd, self_p, "CA_T"),
        "CB_T": _get_f64(vgd, self_p, "CB_T"),
    }
    np.set_printoptions(precision=17, suppress=False, linewidth=200)
    for k, v in out.items():
        print(f"{k} =", v)

    rmn.c_fstfrm(unit)
    rmn.c_fclos(unit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
