"""Optional georef / rmn oracle helpers for parity tests.

Requires SSM packages on ``LD_LIBRARY_PATH`` / ``PYTHONPATH``. Recommended::

    . r.load.dot rpn/libs/20260316-beta/vgrid_6.9.11.1-inteloneapi-2025.1.0_rhel-9-graniterapids-64
    . r.load.dot rpn/libs/20260316-beta/rmn_20.1.0-b6-inteloneapi-2025.1.0_rhel-9-graniterapids-64
    . r.load.dot rpn/libs/20260316-beta/georef_1.6.0-inteloneapi-2025.1.0_rhel-9-graniterapids-64
    . r.load.dot 
    pixi run test-georef
"""

from __future__ import annotations

from aether.site_config import get as site_get, join as site_join
import ctypes
import importlib
import importlib.util
import sys
import tempfile
import types
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

import numpy as np
import pytest

if TYPE_CHECKING:
    from aether.grid import Grid

CI_GEOREF_GRIDS = Path((site_get('georef_ci_grids') or ".cmc-no-site-root"))

AETHER_TO_GEOREF_IR: Dict[str, str] = {
    "nearest": "IR_NEAREST",
    "linear": "IR_LINEAR",
    "bilinear": "IR_LINEAR",
    "cubic": "IR_CUBIC",
    "normalized_conservative": "IR_NORMALIZED_CONSERVATIVE",
    "conservative": "IR_CONSERVATIVE",
    "average": "IR_AVERAGE",
    "maximum": "IR_MAXIMUM",
    "minimum": "IR_MINIMUM",
    "sum": "IR_SUM",
    "subnearest": "IR_SUBNEAREST",
    "sublinear": "IR_SUBLINEAR",
}

_GEOREF_PKG: Optional[types.ModuleType] = None

_GEOREF_SSM_CANDIDATES = (
    Path(
        "20260316-beta/"
        "georef_1.6.0-inteloneapi-2025.1.0_rhel-9-graniterapids-64/lib/python"
    ),
    Path(
        "20260316-beta/"
        "georef_1.6.0-inteloneapi-2025.1.0_rhel-9-amd64-64/lib/python"
    ),
    Path(
        "20260427-beta/"
        "georef_1.7.0-inteloneapi-2025.1.0_rhel-9-amd64-64/lib/python"
    ),
)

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


def _georef_python_root() -> Optional[Path]:
    """Locate ``.../lib/python`` that contains ``georef/``."""
    for entry in sys.path:
        p = Path(entry)
        if (p / "georef" / "shared_lib.py").is_file():
            return p
    for ssm in _GEOREF_SSM_CANDIDATES:
        if (ssm / "georef" / "shared_lib.py").is_file():
            return ssm
    return None


def georef_available() -> bool:
    try:
        import_georef()
        import rmn  # noqa: F401

        return True
    except Exception:
        return False


def require_georef():
    if not georef_available():
        pytest.skip(
            "georef/rmn/vgrid not available — load SSM "
            "vgrid + rmn + georef 1.6.0 (graniterapids), then pixi Python"
        )


def import_georef():
    """Import georef; prefer stock package, fall back to circular-import shim."""
    global _GEOREF_PKG
    if _GEOREF_PKG is not None:
        return _GEOREF_PKG
    if "georef" in sys.modules and hasattr(sys.modules["georef"], "GeoRef"):
        _GEOREF_PKG = sys.modules["georef"]
        return _GEOREF_PKG

    root = _georef_python_root()
    if root is not None and str(root) not in sys.path:
        sys.path.insert(0, str(root))

    # georef 1.6.0 imports cleanly; try stock first
    try:
        import georef as pkg  # type: ignore

        if hasattr(pkg, "GeoRef") and hasattr(pkg, "GeoOptions"):
            _GEOREF_PKG = pkg
            return _GEOREF_PKG
    except Exception:
        pass

    return _import_georef_with_shim(root)


def _import_georef_with_shim(root: Optional[Path]):
    """Shim path for builds where ``structs`` circular-imports GeoOptions."""
    global _GEOREF_PKG
    if root is None:
        raise ImportError("georef package not found on sys.path / SSM")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    pkg_dir = root / "georef"
    for name in list(sys.modules):
        if name == "georef" or name.startswith("georef."):
            del sys.modules[name]

    pkg = types.ModuleType("georef")
    pkg.__path__ = [str(pkg_dir)]  # type: ignore[attr-defined]
    pkg.__file__ = str(pkg_dir / "__init__.py")
    sys.modules["georef"] = pkg

    def _load(modname: str, filename: str):
        path = pkg_dir / filename
        spec = importlib.util.spec_from_file_location(modname, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {modname} from {path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[modname] = mod
        spec.loader.exec_module(mod)
        return mod

    _load("georef.shared_lib", "shared_lib.py")

    fixed_structs = Path(__file__).resolve().parent / "georef_structs_fix.py"
    spec = importlib.util.spec_from_file_location("georef.structs", fixed_structs)
    assert spec and spec.loader
    structs = importlib.util.module_from_spec(spec)
    sys.modules["georef.structs"] = structs
    try:
        spec.loader.exec_module(structs)
    except AttributeError as exc:
        raise ImportError(
            "georef structs shim failed (need get_default_GeoOptions or stock import)"
        ) from exc

    for modname, filename in (
        ("georef.constants", "constants.py"),
        ("georef.enums", "enums.py"),
        ("georef._georef_c_bindings", "_georef_c_bindings.py"),
        ("georef.georef", "georef.py"),
    ):
        _load(modname, filename)

    core = sys.modules["georef.georef"]
    enums = sys.modules["georef.enums"]
    for name in getattr(core, "__all__", dir(core)):
        if not name.startswith("_"):
            setattr(pkg, name, getattr(core, name))
    for name in dir(enums):
        if name.startswith("Ref") or name.startswith("IR_") or name.startswith("IV_"):
            setattr(pkg, name, getattr(enums, name))
    pkg.GeoOptions = structs.GeoOptions
    pkg.GeoRefError = structs.GeoRefError
    pkg.get_default_GeoOptions = structs._get_default_GeoOptions

    _GEOREF_PKG = pkg
    return pkg


def georef_interp_code(method: str) -> int:
    georef = import_georef()
    attr = AETHER_TO_GEOREF_IR.get(str(method).strip().lower())
    if attr is None:
        raise KeyError(f"no georef IR_* mapping for method={method!r}")
    return int(getattr(georef.RefInterpR, attr))


def georef_regrid(
    refin,
    refout,
    field_ni_nj: np.ndarray,
    *,
    method: str = "linear",
    nodata: float = -999.0,
) -> np.ndarray:
    """Run georef interp; ``field_ni_nj`` is Fortran (ni, nj) float32.

    Uses ``ER_VALUE`` + finite ``NoData`` — ``NaN`` NoData can SEGV in libgeoref
    on some grids/methods.
    """
    georef = import_georef()
    zin = np.asfortranarray(np.asarray(field_ni_nj, dtype=np.float32))
    opt = georef.GeoOptions(
        Interp=georef_interp_code(method),
        Extrap=int(georef.RefExtrapR.ER_VALUE),
        NoData=float(nodata),
    )
    zout = refout.interp(refin, zin, options=opt)
    out = np.asarray(zout, dtype=np.float64)
    out = np.where(np.isclose(out, nodata, equal_nan=False), np.nan, out)
    return out


def georef_interpuv(
    refin,
    refout,
    uu_ni_nj: np.ndarray,
    vv_ni_nj: np.ndarray,
    *,
    method: str = "linear",
    nodata: float = -999.0,
    polar_correct: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run georef ``GeoRef_InterpUV``; arrays are Fortran (ni, nj) float32.

    Calls the C binding directly so ``vv`` is not dropped (stock Python
    ``interpuv`` historically passed ``uu`` twice). ``PolarCorrect`` defaults
    off to match aether (no polar-row CorrectVector); set True to match raw
    georef 1.6.0 defaults when needed.
    """
    georef = import_georef()
    # Prefer package-bound symbols (shim or stock)
    try:
        from georef._georef_c_bindings import _interpuv  # type: ignore
    except Exception:
        _interpuv = georef._interpuv  # type: ignore[attr-defined]

    uu_in = np.asfortranarray(np.asarray(uu_ni_nj, dtype=np.float32))
    vv_in = np.asfortranarray(np.asarray(vv_ni_nj, dtype=np.float32))
    uu_out = np.empty(refout.shape, dtype=np.float32, order="F")
    vv_out = np.empty(refout.shape, dtype=np.float32, order="F")
    opt = georef.GeoOptions(
        Interp=georef_interp_code(method),
        Extrap=int(georef.RefExtrapR.ER_VALUE),
        NoData=float(nodata),
        PolarCorrect=1 if polar_correct else 0,
    )
    val = _interpuv(
        refout._ptr,
        refin._ptr,
        ctypes.byref(opt),
        uu_out,
        vv_out,
        uu_in,
        vv_in,
    )
    success = getattr(georef, "GEOREF_SUCCESS", 1)
    if int(val) != int(success) and int(val) == 0:
        raise RuntimeError(f"GeoRef_InterpUV failed (status={val})")
    uu = np.asarray(uu_out, dtype=np.float64)
    vv = np.asarray(vv_out, dtype=np.float64)
    uu = np.where(np.isclose(uu, nodata, equal_nan=False), np.nan, uu)
    vv = np.where(np.isclose(vv, nodata, equal_nan=False), np.nan, vv)
    return uu, vv


def open_georef_pair(
    src_fst: Path | str,
    dst_fst: Path | str,
    *,
    src_nomvar: Optional[str] = None,
    src_prefer_grid: bool = False,
):
    """Return (refin, refout, rec_in, grid_rec, fin, fgrid)."""
    require_georef()
    georef = import_georef()
    import rmn

    fin = rmn.fst24_file(filename=str(src_fst))
    fgrid = rmn.fst24_file(filename=str(dst_fst))
    grid_rec = next(fgrid.new_query(nomvar="GRID"))
    refout = georef.GeoRef(
        grid_rec.ni,
        grid_rec.nj,
        grid_rec.grtyp,
        grid_rec.ig1,
        grid_rec.ig2,
        grid_rec.ig3,
        grid_rec.ig4,
        fgrid,
    )
    q: Dict[str, Any] = {}
    if src_nomvar:
        q["nomvar"] = src_nomvar
    rec_in = None
    if src_prefer_grid or (src_nomvar is None and src_prefer_grid):
        rec_in = next(fin.new_query(nomvar="GRID"))
    elif src_nomvar:
        rec_in = next(fin.new_query(**q))
    else:
        for rec in fin.new_query():
            nv = str(rec.nomvar).strip()
            if nv not in {">>", "^^", "!!", "GRID", "^>", "!!"} and not nv.startswith("^"):
                rec_in = rec
                break
        if rec_in is None:
            # Prefer GRID over positional axes
            try:
                rec_in = next(fin.new_query(nomvar="GRID"))
            except StopIteration:
                rec_in = next(fin.new_query())
    refin = georef.GeoRef(
        rec_in.ni,
        rec_in.nj,
        rec_in.grtyp,
        rec_in.ig1,
        rec_in.ig2,
        rec_in.ig3,
        rec_in.ig4,
        fin,
    )
    return refin, refout, rec_in, grid_rec, fin, fgrid


def aether_grid_from_georef(ref, fin=None) -> "Grid":
    """Build aether Grid from a live GeoRef (lon/lat via getll)."""
    from aether.grid import Grid
    from aether.rpn_grids import wrap_longitude

    lat, lon = ref.getll()
    lon = wrap_longitude(np.asarray(lon, dtype=np.float64))
    lat = np.asarray(lat, dtype=np.float64)
    ni, nj = ref.shape
    # getll typically (ni, nj) → aether (ny, nx)=(nj, ni)
    if lon.shape == (ni, nj):
        lon2 = lon.T
        lat2 = lat.T
    else:
        lon2, lat2 = lon, lat
    grtyp = str(getattr(ref, "grtyp", "L") or "L").strip().upper() or "Y"
    x_axis = y_axis = None
    if grtyp == "L" and lon2.ndim == 2:
        x_axis = lon2[0, :].copy()
        y_axis = lat2[:, 0].copy()
    return Grid(
        lon2,
        lat2,
        grtyp=grtyp,
        attrs={"ni": ni, "nj": nj},
        x_axis=x_axis,
        y_axis=y_axis,
    )


def ci_grid(name: str) -> Path:
    p = CI_GEOREF_GRIDS / name
    if not p.is_file():
        pytest.skip(f"CI georef grid missing: {p}")
    return p


def _librmn() -> ctypes.CDLL:
    for path in _RMN_SO_CANDIDATES:
        if path.is_file():
            return ctypes.CDLL(str(path))
    # Fall back to already-loaded librmn via process
    return ctypes.CDLL("librmn.so")


def encode_l_igs(
    lat0: float, lon0: float, dlat: float, dlon: float
) -> Tuple[int, int, int, int]:
    """Encode L-grid parameters via librmn ``cxgaig_``."""
    lib = _librmn()
    cxgaig = lib.cxgaig_
    ig1 = ctypes.c_int32()
    ig2 = ctypes.c_int32()
    ig3 = ctypes.c_int32()
    ig4 = ctypes.c_int32()
    a = ctypes.c_float(lat0)
    b = ctypes.c_float(lon0)
    c = ctypes.c_float(dlat)
    d = ctypes.c_float(dlon)
    cxgaig(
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


def write_l_grid_fst(
    path: Path | str,
    *,
    ni: int,
    nj: int,
    lat0: float,
    lon0: float,
    dlat: float,
    dlon: float,
) -> Path:
    """Write a minimal L ``GRID`` FST that georef can open."""
    igs = encode_l_igs(lat0, lon0, dlat, dlon)
    return write_grid_fst(
        path, grtyp="L", ni=ni, nj=nj, ig1=igs[0], ig2=igs[1], ig3=igs[2], ig4=igs[3]
    )


def write_grid_fst(
    path: Path | str,
    *,
    grtyp: str,
    ni: int,
    nj: int,
    ig1: int = 0,
    ig2: int = 0,
    ig3: int = 0,
    ig4: int = 0,
) -> Path:
    """Write a minimal regular ``GRID`` FST (L/A/B/G/N/…) for georef."""
    require_georef()
    import rmn

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    data = np.zeros((ni, nj), dtype=np.float32, order="F")
    rec = rmn.fst_record(
        data=data,
        nomvar="GRID",
        typvar="X",
        etiket="PARITY",
        data_type=rmn.FstDataType.FST_TYPE_REAL_IEEE,
        data_bits=32,
        ni=ni,
        nj=nj,
        nk=1,
        grtyp=str(grtyp).strip().upper()[:1],
        ig1=int(ig1),
        ig2=int(ig2),
        ig3=int(ig3),
        ig4=int(ig4),
        deet=0,
        npas=0,
        dateo=0,
        datev=0,
        ip1=0,
        ip2=0,
        ip3=0,
    )
    fout = rmn.fst24_file(filename=str(path), options="RND+R/W")
    try:
        fout.write(rec, False)
    finally:
        fout.close()
    return path


def make_synth_ag_to_l(
    *,
    grtyp: str,
    tmp_dir: Optional[Path] = None,
) -> Tuple[Path, Path, Dict[str, Any]]:
    """Temp A/B/G source + regional L dest for stencil H2 scenarios."""
    require_georef()
    base = Path(tmp_dir) if tmp_dir is not None else Path(tempfile.mkdtemp(prefix="aether_parity_"))
    base.mkdir(parents=True, exist_ok=True)
    gt = str(grtyp).strip().upper()
    if gt == "A":
        ni, nj = 72, 37
    elif gt == "B":
        ni, nj = 72, 37
    elif gt == "G":
        ni, nj = 64, 32
    else:
        raise ValueError(f"make_synth_ag_to_l supports A/B/G only, got {grtyp!r}")
    src = write_grid_fst(base / f"{gt.lower()}_src.fst", grtyp=gt, ni=ni, nj=nj)
    # Dest: regional L covering mid-latitudes
    dst = write_l_grid_fst(
        base / "l_dst.fst",
        ni=37,
        nj=19,
        lat0=-45.0,
        lon0=0.0,
        dlat=5.0,
        dlon=10.0,
    )
    return src, dst, {"grtyp": gt, "ni": ni, "nj": nj}


def make_synth_l_pair(
    *,
    identity: bool = False,
    tmp_dir: Optional[Path] = None,
) -> Tuple[Path, Path, Dict[str, float]]:
    """Create temp fine (+ optional coarse) L FSTs for L↔L parity.

    Returns ``(src_fst, dst_fst, params)`` where ``params`` has keys
    ``ni,nj,lat0,lon0,dlat,dlon`` for the **source** and ``dst_*`` for dest.
    """
    require_georef()
    base = Path(tmp_dir) if tmp_dir is not None else Path(tempfile.mkdtemp(prefix="aether_parity_"))
    base.mkdir(parents=True, exist_ok=True)

    # Regional L (lon stored 0–360 style for cxgaig; getll wraps to [-180,180))
    ni, nj = 41, 21
    lat0, lon0, dlat, dlon = 30.0, 220.0, 1.0, 1.0
    src = write_l_grid_fst(
        base / "l_fine.fst",
        ni=ni,
        nj=nj,
        lat0=lat0,
        lon0=lon0,
        dlat=dlat,
        dlon=dlon,
    )
    params: Dict[str, float] = {
        "ni": float(ni),
        "nj": float(nj),
        "lat0": lat0,
        "lon0": lon0,
        "dlat": dlat,
        "dlon": dlon,
        "dst_ni": float(ni),
        "dst_nj": float(nj),
        "dst_lat0": lat0,
        "dst_lon0": lon0,
        "dst_dlat": dlat,
        "dst_dlon": dlon,
    }
    if identity:
        return src, src, params

    # Coarsen ~2× (same SW corner)
    ni_c, nj_c = 21, 11
    dlat_c, dlon_c = 2.0, 2.0
    dst = write_l_grid_fst(
        base / "l_coarse.fst",
        ni=ni_c,
        nj=nj_c,
        lat0=lat0,
        lon0=lon0,
        dlat=dlat_c,
        dlon=dlon_c,
    )
    params.update(
        {
            "dst_ni": float(ni_c),
            "dst_nj": float(nj_c),
            "dst_dlat": dlat_c,
            "dst_dlon": dlon_c,
        }
    )
    return src, dst, params


def aether_l_from_params(
    ni: int,
    nj: int,
    lat0: float,
    lon0: float,
    dlat: float,
    dlon: float,
) -> "Grid":
    """Match georef L getll: lon may be encoded 0–360; wrap for aether."""
    from aether.grid import Grid
    from aether.rpn_grids import wrap_longitude

    # cxgaig often wants lon in [0,360); aether stores wrapped centers
    lon0_w = float(wrap_longitude(np.array([lon0]))[0])
    lon1d = wrap_longitude(lon0_w + dlon * np.arange(ni, dtype=np.float64))
    lat1d = lat0 + dlat * np.arange(nj, dtype=np.float64)
    lon2d, lat2d = np.meshgrid(lon1d, lat1d, indexing="xy")
    return Grid(
        lon2d,
        lat2d,
        grtyp="L",
        x_axis=lon1d,
        y_axis=lat1d,
        attrs={"ni": ni, "nj": nj, "lat0": lat0, "lon0": lon0, "dlat": dlat, "dlon": dlon},
    )
