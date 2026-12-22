"""GESPS wind U→O interp parity helpers (aether vs d.cstintrp gold)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from support.parity_harness import DiffReport, compare_fields

DEFAULT_DATA_DIR = (
    Path(__file__).resolve().parents[1] / "data" / "gesps_wind_interp"
)
SRC_NAME = "src_wind_0_masked"
GRID_NAME = "grid_eorca12.fst"
GOLD_NAME = "gold_interpolated"
WEIGHTS_NAME = "aether_weights_mixt.parquet"


@dataclass(frozen=True)
class FieldKey:
    dateo: int
    ip1: int
    ip2: int

    def label(self) -> str:
        return f"dateo={self.dateo} ip1={self.ip1} ip2={self.ip2}"


@dataclass
class CompareSummary:
    reports_uu: List[DiffReport]
    reports_vv: List[DiffReport]
    keys: List[FieldKey]
    max_abs_uu: float
    max_abs_vv: float
    max_abs: float
    rmse_uu: float
    rmse_vv: float

    def summary_line(self) -> str:
        return (
            f"n={len(self.keys)} max|Δ|={self.max_abs:.6g} "
            f"(UU={self.max_abs_uu:.6g} VV={self.max_abs_vv:.6g}) "
            f"rmse UU={self.rmse_uu:.6g} VV={self.rmse_vv:.6g}"
        )


def fixture_paths(data_dir: Path) -> Dict[str, Path]:
    return {
        "src": data_dir / SRC_NAME,
        "grid": data_dir / GRID_NAME,
        "gold": data_dir / GOLD_NAME,
        "weights": data_dir / WEIGHTS_NAME,
    }


def fixtures_ready(data_dir: Path = DEFAULT_DATA_DIR) -> bool:
    paths = fixture_paths(data_dir)
    return all(paths[k].is_file() for k in ("src", "grid", "gold"))


def _uv_keys(path: Path) -> List[FieldKey]:
    from boreal.io.xarray.headers import index_headers

    hdr = index_headers(str(path))
    uu = hdr[hdr.nomvar.astype(str).str.strip() == "UU"]
    keys = [
        FieldKey(dateo=int(r.dateo), ip1=int(r.ip1), ip2=int(r.ip2))
        for _, r in uu.iterrows()
    ]
    return sorted(keys, key=lambda k: (k.dateo, k.ip2, k.ip1))


def _find_row(hdr, nomvar: str, key: FieldKey):
    m = (
        (hdr.nomvar.astype(str).str.strip() == nomvar)
        & (hdr.dateo.astype(int) == key.dateo)
        & (hdr.ip1.astype(int) == key.ip1)
        & (hdr.ip2.astype(int) == key.ip2)
    )
    rows = hdr.loc[m]
    if rows.empty:
        raise KeyError(f"{nomvar} not found for {key.label()} in headers")
    return rows.iloc[0]


def _unpack_field(path: Path, row) -> np.ndarray:
    from boreal.io.xarray.decode import unpack_record_from_path

    ni = int(row.ni)
    nj = int(row.nj)
    datyp = int(row.datyp)
    if datyp == 0:
        datyp = 5
    payload = unpack_record_from_path(
        str(row.get("path", path)),
        addr=int(row.addr),
        lng=int(row.lng),
        ni=ni,
        nj=nj,
        nk=int(row.get("nk", 1) or 1),
        datyp=datyp,
        nbits=int(row.nbits),
    )
    return np.asarray(payload, dtype=np.float64).reshape(nj, ni)


def load_uv_pair(path: Path, key: FieldKey) -> Tuple[np.ndarray, np.ndarray]:
    from boreal.io.xarray.headers import index_headers

    hdr = index_headers(str(path))
    uu = _unpack_field(path, _find_row(hdr, "UU", key))
    vv = _unpack_field(path, _find_row(hdr, "VV", key))
    return uu, vv


def load_btmy_mask(grid_path: Path) -> np.ndarray:
    """Dest wet mask from BTMY (True = ocean / keep)."""
    from boreal.io.xarray.decode import unpack_record_from_path
    from boreal.io.xarray.headers import index_headers

    hdr = index_headers(str(grid_path))
    rows = hdr[hdr.nomvar.astype(str).str.strip() == "BTMY"]
    if rows.empty:
        raise ValueError(f"{grid_path}: missing BTMY")
    row = rows.iloc[0]
    ni, nj = int(row.ni), int(row.nj)
    datyp = int(row.datyp)
    if datyp == 0:
        datyp = 5
    payload = unpack_record_from_path(
        str(row.get("path", grid_path)),
        addr=int(row.addr),
        lng=int(row.lng),
        ni=ni,
        nj=nj,
        nk=int(row.get("nk", 1) or 1),
        datyp=datyp,
        nbits=int(row.nbits),
    )
    btmy = np.asarray(payload, dtype=np.float64).reshape(nj, ni)
    return np.isfinite(btmy) & (btmy > 0.0)


def yin_yang_from_src(src_path: Path, nomvar: str = "UU"):
    """Build yin/yang Grid panels from a U-grid source FST."""
    from boreal.io import open_fst

    from aether.fst_io import pick_open_dataset
    from aether.gallery.io import _grid_from_ops_ds
    from aether.grid import Grid

    ds = pick_open_dataset(
        open_fst([str(src_path)], nomvars=[nomvar], chunks=False)
    )
    gu = _grid_from_ops_ds(ds, path=src_path)
    if "yin_ny" not in gu.attrs or "yin_pole" not in gu.attrs:
        raise RuntimeError(f"{src_path}: missing yin_ny / yin_pole on U grid")
    yin_ny = int(gu.attrs["yin_ny"])
    yin_pole = tuple(float(v) for v in gu.attrs["yin_pole"])
    yang_pole = tuple(float(v) for v in gu.attrs["yang_pole"])
    yin = Grid(
        gu.lon[:yin_ny],
        gu.lat[:yin_ny],
        grtyp="Y",
        attrs={
            "panel_pole": yin_pole,
            "yin_pole": yin_pole,
            "xlat1": yin_pole[0],
            "xlon1": yin_pole[1],
            "xlat2": yin_pole[2],
            "xlon2": yin_pole[3],
            "grref": "E",
        },
    )
    yang = Grid(
        gu.lon[yin_ny:],
        gu.lat[yin_ny:],
        grtyp="Y",
        attrs={
            "panel_pole": yang_pole,
            "yang_pole": yang_pole,
            "xlat1": yang_pole[0],
            "xlon1": yang_pole[1],
            "xlat2": yang_pole[2],
            "xlon2": yang_pole[3],
            "grref": "E",
        },
    )
    return yin, yang


class GespsWindRegridder:
    """U→O UV remapper matching ``Regridder.apply_uv`` Yin–Yang path.

    Panel remappers are cached on this instance after the first call.
    ``nsprd`` is applied per Yin/Yang panel before SpMV. Pass ``uwgdir`` to
    load cstintrp Fortran weight files instead of building mixt in-process.
    Pass ``yy_uv_cache`` to reuse a warmed cache (e.g. shared with pressure).
    """

    def __init__(
        self,
        grid_in,
        grid_out,
        *,
        method: str = "mixt",
        dst_mask: Optional[np.ndarray] = None,
        mtrsh: float = 0.5,
        nsprd: int = 0,
        src_mask: Optional[np.ndarray] = None,
        uwgdir: Optional[Path] = None,
        yy_uv_cache=None,
    ) -> None:
        self.grid_in = grid_in
        self.grid_out = grid_out
        self.method = method
        self.dst_mask = dst_mask
        self.mtrsh = float(mtrsh)
        self.nsprd = int(nsprd)
        self.src_mask = src_mask
        self.uwgdir = Path(uwgdir) if uwgdir is not None else None
        self._yy_uv_cache = yy_uv_cache

    @property
    def yy_uv_cache(self):
        return self._yy_uv_cache

    def apply_uv(
        self,
        uu: np.ndarray,
        vv: np.ndarray,
        *,
        mode: str = "interpuv",
    ) -> Tuple[np.ndarray, np.ndarray]:
        from aether.errors import MethodError
        from aether.uv import YyUvCache, apply_uv_interpuv_yy

        m = str(mode).strip().lower()
        if m == "auto":
            m = "interpuv"
        if m != "interpuv":
            raise MethodError(
                f"unknown UV mode {mode!r} for U panels; use auto|interpuv",
                method=str(mode),
            )
        if self._yy_uv_cache is None:
            self._yy_uv_cache = YyUvCache()
            if self.uwgdir is not None:
                from aether.cstintrp_weights import load_yy_uv_cache_from_uwgdir

                load_yy_uv_cache_from_uwgdir(
                    self._yy_uv_cache,
                    self.grid_in,
                    self.grid_out,
                    self.uwgdir,
                    method=self.method,
                )
        uu_o, vv_o = apply_uv_interpuv_yy(
            self.grid_in,
            self.grid_out,
            uu,
            vv,
            method=self.method,
            extrap_value=np.nan,
            cache=self._yy_uv_cache,
            nsprd=self.nsprd,
            src_mask=self.src_mask,
            dst_mask=self.dst_mask,
        )
        if self.dst_mask is not None:
            land = ~np.asarray(self.dst_mask, dtype=bool)
            uu_o = np.array(uu_o, copy=True)
            vv_o = np.array(vv_o, copy=True)
            uu_o[land] = np.nan
            vv_o[land] = np.nan
        return uu_o, vv_o


def build_regridder(
    src_path: Path,
    grid_path: Path,
    *,
    weights_path: Path,
    reuse_weights: bool = False,
    nsprd: int = 4,
    mtrsh: float = 0.5,
    use_dst_mask: bool = True,
    method: str = "mixt",
    uwgdir: Optional[Path] = None,
    yy_uv_cache=None,
) -> GespsWindRegridder:
    """Yin–Yang → eORCA12 UV remapper for the ops interp_forcings wind job."""
    del weights_path, reuse_weights

    from aether.fst_io import grid_from_o_fst
    from aether.grid import Grid

    yin, yang = yin_yang_from_src(src_path)
    lon = np.concatenate([yin.lon, yang.lon], axis=0)
    lat = np.concatenate([yin.lat, yang.lat], axis=0)
    attrs: Dict[str, Any] = {
        "subgrids": 2,
        "yin_ny": yin.ny,
        "yin_pole": yin.attrs["yin_pole"],
        "yang_pole": yang.attrs["yang_pole"],
    }
    stacked = Grid(lon, lat, grtyp="U", attrs=attrs)
    dst = grid_from_o_fst(grid_path)
    dst.attrs.update(
        {
            "nbdy": "T",
            "webdy": True,
            "nrepeat": 1,
            "werepeat": 2,
        }
    )
    dst_mask = load_btmy_mask(grid_path) if use_dst_mask else None
    return GespsWindRegridder(
        stacked,
        dst,
        method=method,
        dst_mask=dst_mask,
        mtrsh=mtrsh,
        nsprd=nsprd,
        uwgdir=uwgdir,
        yy_uv_cache=yy_uv_cache,
    )


def iter_common_keys(
    src_path: Path,
    gold_path: Path,
    *,
    limit: Optional[int] = None,
) -> List[FieldKey]:
    src_keys = set(_uv_keys(src_path))
    gold_keys = set(_uv_keys(gold_path))
    common = sorted(src_keys & gold_keys, key=lambda k: (k.dateo, k.ip2, k.ip1))
    if not common:
        raise RuntimeError("no shared UU keys between source and gold")
    if limit is not None:
        return common[: max(0, int(limit))]
    return common


def compare_one(
    rg: GespsWindRegridder,
    src_path: Path,
    gold_path: Path,
    key: FieldKey,
    *,
    halo: int = 2,
    ocean_mask: Optional[np.ndarray] = None,
) -> Tuple[DiffReport, DiffReport]:
    uu_s, vv_s = load_uv_pair(src_path, key)
    uu_g, vv_g = load_uv_pair(gold_path, key)
    uu_a, vv_a = rg.apply_uv(uu_s, vv_s, mode="interpuv")
    if ocean_mask is not None:
        land = ~ocean_mask
        uu_a = np.array(uu_a, copy=True)
        vv_a = np.array(vv_a, copy=True)
        uu_g = np.array(uu_g, copy=True)
        vv_g = np.array(vv_g, copy=True)
        uu_a[land] = np.nan
        vv_a[land] = np.nan
        uu_g[land] = np.nan
        vv_g[land] = np.nan
    return (
        compare_fields(uu_a, uu_g, halo=halo),
        compare_fields(vv_a, vv_g, halo=halo),
    )


def run_compare(
    data_dir: Path = DEFAULT_DATA_DIR,
    *,
    limit: Optional[int] = None,
    reuse_weights: bool = False,
    halo: int = 2,
    nsprd: int = 4,
    mtrsh: float = 0.5,
    use_dst_mask: bool = True,
    method: str = "mixt",
    uwgdir: Optional[Path] = None,
    yy_uv_cache=None,
) -> CompareSummary:
    import time

    if not fixtures_ready(data_dir):
        raise FileNotFoundError(
            f"fixtures missing under {data_dir}; "
            "run scripts/fetch_gesps_wind_interp_fixtures.sh"
        )
    paths = fixture_paths(data_dir)
    keys = iter_common_keys(paths["src"], paths["gold"], limit=limit)
    rg = build_regridder(
        paths["src"],
        paths["grid"],
        weights_path=paths["weights"],
        reuse_weights=reuse_weights,
        nsprd=nsprd,
        mtrsh=mtrsh,
        use_dst_mask=use_dst_mask,
        method=method,
        uwgdir=uwgdir,
        yy_uv_cache=yy_uv_cache,
    )
    ocean = load_btmy_mask(paths["grid"]) if use_dst_mask else None
    reports_uu: List[DiffReport] = []
    reports_vv: List[DiffReport] = []
    apply_times: List[float] = []
    for key in keys:
        uu_s, vv_s = load_uv_pair(paths["src"], key)
        uu_g, vv_g = load_uv_pair(paths["gold"], key)
        t0 = time.perf_counter()
        uu_a, vv_a = rg.apply_uv(uu_s, vv_s, mode="interpuv")
        apply_times.append(time.perf_counter() - t0)
        if ocean is not None:
            land = ~ocean
            uu_a = np.array(uu_a, copy=True)
            vv_a = np.array(vv_a, copy=True)
            uu_g = np.array(uu_g, copy=True)
            vv_g = np.array(vv_g, copy=True)
            uu_a[land] = np.nan
            vv_a[land] = np.nan
            uu_g[land] = np.nan
            vv_g[land] = np.nan
        reports_uu.append(compare_fields(uu_a, uu_g, halo=halo))
        reports_vv.append(compare_fields(vv_a, vv_g, halo=halo))
    max_abs_uu = max(r.max_abs for r in reports_uu)
    max_abs_vv = max(r.max_abs for r in reports_vv)
    rmse_uu = float(np.sqrt(np.mean([r.rmse**2 for r in reports_uu])))
    rmse_vv = float(np.sqrt(np.mean([r.rmse**2 for r in reports_vv])))
    summary = CompareSummary(
        reports_uu=reports_uu,
        reports_vv=reports_vv,
        keys=keys,
        max_abs_uu=max_abs_uu,
        max_abs_vv=max_abs_vv,
        max_abs=max(max_abs_uu, max_abs_vv),
        rmse_uu=rmse_uu,
        rmse_vv=rmse_vv,
    )
    summary.apply_times = apply_times  # type: ignore[attr-defined]
    summary.regridder = rg  # type: ignore[attr-defined]
    return summary
