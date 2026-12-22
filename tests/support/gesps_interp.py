"""GESPS interp_forcings parity helpers (pressure, ice, current, i_vel, T/S)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from support.gesps_wind_interp import (
    FieldKey,
    load_btmy_mask,
    yin_yang_from_src,
)
from support.parity_harness import DiffReport, compare_fields

GESPS_CONST = Path(
    "local-path"
    "cmde/surge/gesps/v1.0.0"
)
DEFAULT_YY_UWGDIR = GESPS_CONST / "weights_yy25_eorca12"
DEFAULT_ORCA_UWGDIR = GESPS_CONST / "weights_orca025_eorca12"
DEFAULT_TMASK = GESPS_CONST / "tmask_eORCA12.fst"
DEFAULT_GRID = GESPS_CONST / "bathy69.nc.fst"

# Ops-matching abs tols (ocean+halo) when default ``uwgdir`` is used.
# Always also report Pearson r and max|Δ|/σ (see DiffReport).
# Force mixt: --no-uwgdir / AETHER_GESPS_NO_UWGDIR=1.
DEFAULT_TOL = {
    "wind": 20.0,
    "pressure": 46.0,  # early-lead peak; late gold notches ~61 Pa — see pressure docs
    "ice": 20.0,
    "current": 20.0,
    "i_vel": 20.0,
    "w_temp": 20.0,
    "salinity": 20.0,  # after P@/@@ mask-correct compare (was falsely ~34)
}

# Field-wide RMSE budgets (validity). Pressure abs peaks are sparse gold notches;
# listing/compare gate pressure on RMSE (audit: mixt≡uwgdir, nsprd no-op).
DEFAULT_RMSE_TOL: Dict[str, float] = {
    "pressure": 1.0,  # measured aggregate ~0.65–0.98 Pa across prog hours
}

# Data typvars (skip ``@@`` wet-mask records as field keys / payloads).
_DATA_TYPVARS = frozenset({"P@", "P", "PP", "X"})
_MASK_TYPVAR = "@@"


def default_uwgdir_for(kind: str) -> Optional[Path]:
    """Ops ``uwgdir`` for a forcing type, or None if unavailable / mixt forced."""
    import os

    raw = os.environ.get("AETHER_GESPS_NO_UWGDIR", "").strip().lower()
    if raw in {"1", "true", "yes"}:
        return None
    k = str(kind).strip().lower()
    if k in {"wind", "pressure"}:
        return DEFAULT_YY_UWGDIR if DEFAULT_YY_UWGDIR.is_dir() else None
    if k in {"ice", "current", "i_vel", "w_temp", "salinity"}:
        return DEFAULT_ORCA_UWGDIR if DEFAULT_ORCA_UWGDIR.is_dir() else None
    return None

TYPE_NOMS = {
    "pressure": ("PN",),
    "ice": ("GL",),
    "current": ("UUW", "VVW"),
    "i_vel": ("UUI", "VVI"),
    "w_temp": ("TM",),
    "salinity": ("SALW",),
}

DATA_ROOT = Path(__file__).resolve().parents[1] / "data"


def data_dir_for(kind: str) -> Path:
    return DATA_ROOT / f"gesps_{kind}_interp"


def fixture_paths(kind: str, data_dir: Optional[Path] = None) -> Dict[str, Path]:
    d = Path(data_dir) if data_dir is not None else data_dir_for(kind)
    return {
        "src": d / "src_masked",
        "grid": d / "grid_eorca12.fst",
        "gold": d / "gold_interpolated",
        "gold_before_vert": d / "gold_before_vert",
        "gold_after_vert": d / "gold_after_vert",
        "tmask": d / "tmask_eORCA12.fst",
    }


def fixtures_ready(kind: str, data_dir: Optional[Path] = None) -> bool:
    p = fixture_paths(kind, data_dir)
    if kind in {"w_temp", "salinity"}:
        vert = p["gold_after_vert"].is_file() or p["gold"].is_file()
        return p["src"].is_file() and p["grid"].is_file() and vert
    return all(p[k].is_file() for k in ("src", "grid", "gold"))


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


def _typvar_str(row) -> str:
    return str(getattr(row, "typvar", "") or "").strip()


def _find_row(hdr, nomvar: str, key: FieldKey, *, typvar: Optional[str] = None):
    m = (
        (hdr.nomvar.astype(str).str.strip() == nomvar)
        & (hdr.dateo.astype(int) == key.dateo)
        & (hdr.ip1.astype(int) == key.ip1)
        & (hdr.ip2.astype(int) == key.ip2)
    )
    rows = hdr.loc[m]
    if rows.empty:
        raise KeyError(f"{nomvar} not found for {key.label()} in headers")
    if typvar is not None:
        tv = rows["typvar"].astype(str).str.strip()
        hit = rows.loc[tv == str(typvar).strip()]
        if hit.empty:
            raise KeyError(
                f"{nomvar} typvar={typvar!r} not found for {key.label()}"
            )
        return hit.iloc[0]
    # Prefer data payloads over ``@@`` wet masks.
    tv = rows["typvar"].astype(str).str.strip()
    for prefer in ("P@", "P", "PP", "X"):
        hit = rows.loc[tv == prefer]
        if not hit.empty:
            return hit.iloc[0]
    data = rows.loc[tv != _MASK_TYPVAR]
    if not data.empty:
        return data.iloc[0]
    return rows.iloc[0]


def keys_for_nomvar(path: Path, nomvar: str) -> List[FieldKey]:
    from boreal.io.xarray.headers import index_headers

    hdr = index_headers(str(path))
    rows = hdr[hdr.nomvar.astype(str).str.strip() == nomvar]
    if "typvar" in rows.columns:
        tv = rows["typvar"].astype(str).str.strip()
        data = rows.loc[tv != _MASK_TYPVAR]
        rows = data if not data.empty else rows
    seen = set()
    keys: List[FieldKey] = []
    for _, r in rows.iterrows():
        k = FieldKey(dateo=int(r.dateo), ip1=int(r.ip1), ip2=int(r.ip2))
        if k in seen:
            continue
        seen.add(k)
        keys.append(k)
    return sorted(keys, key=lambda k: (k.dateo, k.ip2, k.ip1))


def load_field(path: Path, nomvar: str, key: FieldKey) -> np.ndarray:
    from boreal.io.xarray.headers import index_headers

    hdr = index_headers(str(path))
    return _unpack_field(path, _find_row(hdr, nomvar, key))


def load_typvar_mask(
    path: Path, nomvar: str, key: FieldKey, *, typvar: str = _MASK_TYPVAR
) -> Optional[np.ndarray]:
    """Load ``@@`` (or other) wet mask for ``nomvar``/key; None if absent."""
    from boreal.io.xarray.headers import index_headers

    hdr = index_headers(str(path))
    try:
        row = _find_row(hdr, nomvar, key, typvar=typvar)
    except KeyError:
        return None
    mask = _unpack_field(path, row)
    return np.isfinite(mask) & (mask != 0.0)


def load_uv_noms(
    path: Path, key: FieldKey, u_nom: str, v_nom: str
) -> Tuple[np.ndarray, np.ndarray]:
    return load_field(path, u_nom, key), load_field(path, v_nom, key)


@dataclass(frozen=True)
class CubeKey:
    dateo: int
    ip2: int

    def label(self) -> str:
        return f"dateo={self.dateo} ip2={self.ip2}"


def cube_keys(path: Path, nomvar: str) -> List[CubeKey]:
    seen = []
    got = set()
    for k in keys_for_nomvar(path, nomvar):
        ck = CubeKey(dateo=k.dateo, ip2=k.ip2)
        if ck not in got:
            got.add(ck)
            seen.append(ck)
    return seen


def load_cube(path: Path, nomvar: str, key: CubeKey) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(nz, ny, nx)``, ``ip1`` vector, and depths (m), depth-sorted."""
    from aether.ocean_vinterp import ip1_to_depth

    recs: List[Tuple[int, np.ndarray]] = []
    for fk in keys_for_nomvar(path, nomvar):
        if fk.dateo == key.dateo and fk.ip2 == key.ip2:
            recs.append((fk.ip1, load_field(path, nomvar, fk)))
    if not recs:
        raise KeyError(f"{nomvar} cube missing for {key.label()}")
    ip1s = np.array([r[0] for r in recs], dtype=np.int64)
    try:
        depths = ip1_to_depth(ip1s)
        order = np.argsort(depths)
    except Exception:
        order = np.argsort(ip1s)
        depths = ip1s.astype(np.float64)
    slabs = [recs[int(i)][1] for i in order]
    return np.stack(slabs, axis=0), ip1s[order], depths[order]


def load_tmask_wet(tmask_path: Path, nomvar: str = "_TMA") -> Tuple[np.ndarray, np.ndarray]:
    """Per-level wet mask ``(nz, ny, nx)`` and dest depths (m) from tmask FST."""
    keys = cube_keys(tmask_path, nomvar)
    if not keys:
        raise ValueError(f"{tmask_path}: no {nomvar} records")
    cube, _ip1, depths = load_cube(tmask_path, nomvar, keys[0])
    wet = np.isfinite(cube) & (cube > 0.0)
    return wet, depths


def dest_o_grid(grid_path: Path):
    from aether.fst_io import grid_from_o_fst

    dst = grid_from_o_fst(grid_path)
    dst.attrs.update(
        {
            "nbdy": "T",
            "webdy": True,
            "nrepeat": 1,
            "werepeat": 2,
        }
    )
    return dst


def src_o_grid(src_path: Path):
    from aether.fst_io import grid_from_o_fst

    src = grid_from_o_fst(src_path)
    src.attrs.update(
        {
            "nbdy": "T",
            "webdy": True,
            "nrepeat": 1,
            "werepeat": 2,
        }
    )
    return src


def stacked_u_from_src(src_path: Path, nomvar: str = "UU"):
    from aether.grid import Grid

    yin, yang = yin_yang_from_src(src_path, nomvar=nomvar)
    lon = np.concatenate([yin.lon, yang.lon], axis=0)
    lat = np.concatenate([yin.lat, yang.lat], axis=0)
    attrs: Dict[str, Any] = {
        "subgrids": 2,
        "yin_ny": yin.ny,
        "yin_pole": yin.attrs["yin_pole"],
        "yang_pole": yang.attrs["yang_pole"],
    }
    return Grid(lon, lat, grtyp="U", attrs=attrs)


class GespsScalarYyRegridder:
    """U Yin–Yang → O scalar (pressure). Optional ``uwgdir`` panel weights.

    Panel merge uses MaskYY ownership on ``YyUvCache`` (same as wind). Audit
    showed mixt≡uwgdir and ``nsprd`` no-op on all-wet PN — RMSE is field-wide
    vs ops gold, not a knob mis-set (see ``scripts/audit_gesps_pressure_rmse.py``).
    """

    def __init__(
        self,
        grid_in,
        grid_out,
        *,
        method: str = "mixt",
        dst_mask: Optional[np.ndarray] = None,
        nsprd: int = 4,
        src_mask: Optional[np.ndarray] = None,
        uwgdir: Optional[Path] = None,
        mtrsh: float = 0.5,
        yy_uv_cache=None,
    ) -> None:
        from aether.regridder import Regridder
        from aether.uv import YyUvCache

        self.dst_mask = dst_mask
        self.rg = Regridder(
            grid_in,
            grid_out,
            method=method,
            dst_mask=dst_mask,
            mtrsh=mtrsh,
            nsprd=nsprd,
            src_mask=src_mask,
            dnbdy="T",
            debdy=True,
            extrap="undef",
        )
        if yy_uv_cache is not None:
            self.rg._yy_uv_cache = yy_uv_cache
        elif uwgdir is not None:
            from aether.cstintrp_weights import load_yy_uv_cache_from_uwgdir

            cache = YyUvCache()
            load_yy_uv_cache_from_uwgdir(
                cache, grid_in, grid_out, uwgdir, method=method
            )
            self.rg._yy_uv_cache = cache

    @property
    def yy_uv_cache(self):
        return getattr(self.rg, "_yy_uv_cache", None)

    def __call__(
        self, field: np.ndarray, *, src_mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        src = np.asarray(field, dtype=np.float64)
        if src_mask is not None:
            # Per-record wet mask (same kw as GespsORegridder); land → NaN
            # before panel nsprd/SpMV when present.
            wet = np.asarray(src_mask, dtype=bool).reshape(src.shape[-2:])
            src = np.array(src, copy=True)
            src[~wet] = np.nan
        out = np.ma.filled(self.rg(src), np.nan)
        if self.dst_mask is not None:
            out = np.array(out, copy=True)
            out[~np.asarray(self.dst_mask, dtype=bool)] = np.nan
        return out


class GespsORegridder:
    """O025 → eORCA12 scalar or UV remapper (ice / current / i_vel / T/S horiz)."""

    def __init__(
        self,
        grid_in,
        grid_out,
        *,
        method: str = "mixt",
        dst_mask: Optional[np.ndarray] = None,
        src_mask: Optional[np.ndarray] = None,
        nsprd: int = 4,
        mtrsh: float = 0.5,
        uwgdir: Optional[Path] = None,
        snbdy: str = "T",
        sebdy: bool = True,
    ) -> None:
        from aether.regridder import Regridder

        self.dst_mask = dst_mask
        self._nsprd = int(nsprd) if uwgdir is not None else 0
        self._src_mask = src_mask if uwgdir is not None else None
        if uwgdir is not None:
            from aether.cstintrp_weights import regridder_from_uwgdir

            self.rg = regridder_from_uwgdir(
                grid_in, grid_out, uwgdir, method=method
            )
        else:
            self.rg = Regridder(
                grid_in,
                grid_out,
                method=method,
                dst_mask=dst_mask,
                src_mask=src_mask,
                nsprd=nsprd,
                mtrsh=mtrsh,
                snbdy=snbdy,
                sebdy=sebdy,
                dnbdy="T",
                debdy=True,
                extrap="undef",
            )

    def _spread(
        self, field: np.ndarray, *, src_mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        if self._nsprd <= 0:
            return field
        from aether.masks import near_coast_spread

        wet = src_mask if src_mask is not None else self._src_mask
        if wet is None:
            wet = np.isfinite(field)
        else:
            wet = np.asarray(wet, dtype=bool).reshape(field.shape[-2:])
        f, w = near_coast_spread(field, wet, self._nsprd, bdy=self.rg.src_bdy)
        out = np.array(f, dtype=np.float64, copy=True)
        out[~np.asarray(w, dtype=bool)] = np.nan
        return out

    def __call__(
        self, field: np.ndarray, *, src_mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        src = self._spread(np.asarray(field, dtype=np.float64), src_mask=src_mask)
        out = np.ma.filled(self.rg(src), np.nan)
        if self.dst_mask is not None:
            out = np.array(out, copy=True)
            out[~np.asarray(self.dst_mask, dtype=bool)] = np.nan
        return out

    def apply_uv(
        self,
        uu: np.ndarray,
        vv: np.ndarray,
        *,
        src_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        from aether.uv import apply_uv_interpuv
        from aether.uv_profile import uv_stage

        with uv_stage("nsprd"):
            uu_s = self._spread(np.asarray(uu, dtype=np.float64), src_mask=src_mask)
            vv_s = self._spread(np.asarray(vv, dtype=np.float64), src_mask=src_mask)
        uo, vo = apply_uv_interpuv(
            self.rg.weights,
            self.rg.grid_in,
            self.rg.grid_out,
            uu_s,
            vv_s,
            extrap_value=np.nan,
            dst_mask=self.dst_mask,
        )
        if self.dst_mask is not None:
            land = ~np.asarray(self.dst_mask, dtype=bool)
            uo = np.array(uo, copy=True)
            vo = np.array(vo, copy=True)
            uo[land] = np.nan
            vo[land] = np.nan
        return uo, vo


def build_yy_scalar(
    src_path: Path,
    grid_path: Path,
    *,
    nsprd: int = 4,
    mtrsh: float = 0.5,
    use_dst_mask: bool = True,
    method: str = "mixt",
    uwgdir: Optional[Path] = None,
    yy_uv_cache=None,
) -> GespsScalarYyRegridder:
    stacked = stacked_u_from_src(src_path, nomvar="PN")
    dst = dest_o_grid(grid_path)
    dst_mask = load_btmy_mask(grid_path) if use_dst_mask else None
    return GespsScalarYyRegridder(
        stacked,
        dst,
        method=method,
        dst_mask=dst_mask,
        nsprd=nsprd,
        uwgdir=uwgdir,
        mtrsh=mtrsh,
        yy_uv_cache=yy_uv_cache,
    )


def build_o_regridder(
    src_path: Path,
    grid_path: Path,
    *,
    nsprd: int = 4,
    mtrsh: float = 0.5,
    use_dst_mask: bool = True,
    method: str = "mixt",
    uwgdir: Optional[Path] = None,
) -> GespsORegridder:
    src = src_o_grid(src_path)
    dst = dest_o_grid(grid_path)
    dst_mask = load_btmy_mask(grid_path) if use_dst_mask else None
    return GespsORegridder(
        src,
        dst,
        method=method,
        dst_mask=dst_mask,
        nsprd=nsprd,
        mtrsh=mtrsh,
        uwgdir=uwgdir,
        snbdy="T",
        sebdy=True,
    )


@dataclass
class ScalarSummary:
    reports: List[DiffReport]
    keys: List[Any]
    max_abs: float
    rmse: float

    def summary_line(self) -> str:
        r0 = self.reports[0] if self.reports else None
        extra = ""
        if r0 is not None and np.isfinite(getattr(r0, "pearson_r", np.nan)):
            extra = (
                f" r={r0.pearson_r:.6g}"
                f" max|Δ|/σ={r0.max_abs_over_std:.6g}"
            )
        return (
            f"n={len(self.keys)} max|Δ|={self.max_abs:.6g} "
            f"rmse={self.rmse:.6g}{extra}"
        )


@dataclass
class UvSummary:
    reports_u: List[DiffReport]
    reports_v: List[DiffReport]
    keys: List[FieldKey]
    max_abs: float
    rmse_u: float
    rmse_v: float

    def summary_line(self) -> str:
        return (
            f"n={len(self.keys)} max|Δ|={self.max_abs:.6g} "
            f"rmse U={self.rmse_u:.6g} V={self.rmse_v:.6g}"
        )


def _ocean_nan(arr: np.ndarray, ocean: Optional[np.ndarray]) -> np.ndarray:
    if ocean is None:
        return arr
    out = np.array(arr, copy=True)
    out[~ocean] = np.nan
    return out


def run_scalar_compare(
    kind: str,
    data_dir: Optional[Path] = None,
    *,
    nomvar: Optional[str] = None,
    limit: Optional[int] = None,
    halo: int = 2,
    nsprd: int = 4,
    mtrsh: float = 0.5,
    use_dst_mask: bool = True,
    method: str = "mixt",
    uwgdir: Optional[Path] = None,
    gold_name: str = "gold",
    yy_uv_cache=None,
) -> ScalarSummary:
    import time

    paths = fixture_paths(kind, data_dir)
    nom = nomvar or TYPE_NOMS[kind][0]
    gold_path = paths.get(gold_name, paths["gold"])
    if not Path(gold_path).is_file():
        gold_path = paths["gold"]
    src_keys = set(keys_for_nomvar(paths["src"], nom))
    gold_keys = set(keys_for_nomvar(gold_path, nom))
    common = sorted(src_keys & gold_keys, key=lambda k: (k.dateo, k.ip2, k.ip1))
    if not common:
        raise RuntimeError(f"no shared {nom} keys between source and gold")
    if limit is not None:
        common = common[: max(0, int(limit))]
    if kind == "pressure":
        rg = build_yy_scalar(
            paths["src"],
            paths["grid"],
            nsprd=nsprd,
            mtrsh=mtrsh,
            use_dst_mask=use_dst_mask,
            method=method,
            uwgdir=uwgdir,
            yy_uv_cache=yy_uv_cache,
        )
    else:
        rg = build_o_regridder(
            paths["src"],
            paths["grid"],
            nsprd=nsprd,
            mtrsh=mtrsh,
            use_dst_mask=use_dst_mask,
            method=method,
            uwgdir=uwgdir,
        )
    ocean = load_btmy_mask(paths["grid"]) if use_dst_mask else None
    reports: List[DiffReport] = []
    apply_times: List[float] = []
    for key in common:
        src = load_field(paths["src"], nom, key)
        src_wet = load_typvar_mask(paths["src"], nom, key)
        t0 = time.perf_counter()
        pred = rg(src, src_mask=src_wet)
        apply_times.append(time.perf_counter() - t0)
        gold = load_field(gold_path, nom, key)
        gold_wet = load_typvar_mask(gold_path, nom, key)
        cmp_mask = ocean
        if gold_wet is not None:
            cmp_mask = gold_wet if ocean is None else (ocean & gold_wet)
        reports.append(
            compare_fields(
                _ocean_nan(pred, cmp_mask), _ocean_nan(gold, cmp_mask), halo=halo
            )
        )
    max_abs = max(r.max_abs for r in reports)
    rmse = float(np.sqrt(np.mean([r.rmse**2 for r in reports])))
    summary = ScalarSummary(reports=reports, keys=common, max_abs=max_abs, rmse=rmse)
    summary.apply_times = apply_times  # type: ignore[attr-defined]
    summary.regridder = rg  # type: ignore[attr-defined]
    return summary


def run_uv_compare(
    kind: str,
    data_dir: Optional[Path] = None,
    *,
    limit: Optional[int] = None,
    halo: int = 2,
    nsprd: int = 4,
    mtrsh: float = 0.5,
    use_dst_mask: bool = True,
    method: str = "mixt",
    uwgdir: Optional[Path] = None,
) -> UvSummary:
    u_nom, v_nom = TYPE_NOMS[kind]
    paths = fixture_paths(kind, data_dir)
    src_keys = set(keys_for_nomvar(paths["src"], u_nom))
    gold_keys = set(keys_for_nomvar(paths["gold"], u_nom))
    common = sorted(src_keys & gold_keys, key=lambda k: (k.dateo, k.ip2, k.ip1))
    if not common:
        raise RuntimeError(f"no shared {u_nom} keys between source and gold")
    if limit is not None:
        common = common[: max(0, int(limit))]
    rg = build_o_regridder(
        paths["src"],
        paths["grid"],
        nsprd=nsprd,
        mtrsh=mtrsh,
        use_dst_mask=use_dst_mask,
        method=method,
        uwgdir=uwgdir,
    )
    ocean = load_btmy_mask(paths["grid"]) if use_dst_mask else None
    ru_l: List[DiffReport] = []
    rv_l: List[DiffReport] = []
    apply_times: List[float] = []
    import time

    for key in common:
        uu, vv = load_uv_noms(paths["src"], key, u_nom, v_nom)
        ug, vg = load_uv_noms(paths["gold"], key, u_nom, v_nom)
        src_wet = load_typvar_mask(paths["src"], u_nom, key)
        t0 = time.perf_counter()
        uo, vo = rg.apply_uv(uu, vv, src_mask=src_wet)
        apply_times.append(time.perf_counter() - t0)
        gold_wet = load_typvar_mask(paths["gold"], u_nom, key)
        cmp_mask = ocean
        if gold_wet is not None:
            cmp_mask = gold_wet if ocean is None else (ocean & gold_wet)
        ru_l.append(
            compare_fields(_ocean_nan(uo, cmp_mask), _ocean_nan(ug, cmp_mask), halo=halo)
        )
        rv_l.append(
            compare_fields(_ocean_nan(vo, cmp_mask), _ocean_nan(vg, cmp_mask), halo=halo)
        )
    max_abs = max(max(r.max_abs for r in ru_l), max(r.max_abs for r in rv_l))
    rmse_u = float(np.sqrt(np.mean([r.rmse**2 for r in ru_l])))
    rmse_v = float(np.sqrt(np.mean([r.rmse**2 for r in rv_l])))
    summary = UvSummary(
        reports_u=ru_l,
        reports_v=rv_l,
        keys=common,
        max_abs=max_abs,
        rmse_u=rmse_u,
        rmse_v=rmse_v,
    )
    summary.apply_times = apply_times  # type: ignore[attr-defined]
    summary.regridder = rg  # type: ignore[attr-defined]
    return summary


def run_ts_compare(
    kind: str,
    data_dir: Optional[Path] = None,
    *,
    limit: Optional[int] = None,
    halo: int = 2,
    nsprd: int = 4,
    mtrsh: float = 0.5,
    use_dst_mask: bool = True,
    method: str = "mixt",
    uwgdir: Optional[Path] = None,
    nsprdh: int = 0,
    nsprdv: int = 0,
    stage: str = "horiz",
    max_levels: Optional[int] = None,
) -> ScalarSummary:
    """Horizontal O→O then optional ``apply_ocean_vinterp`` vs ops gold.

    ``stage="horiz"`` (default) compares to ``gold_before_vert`` when present —
    one SpMV per selected field, same cost as ice. ``stage="vert"`` remaps the
    full source cube then depth-overlap; that is minutes, not seconds.
    """
    from aether.ocean_vinterp import apply_ocean_vinterp

    nom = TYPE_NOMS[kind][0]
    paths = fixture_paths(kind, data_dir)
    st = str(stage).strip().lower()
    if st != "vert":
        gold_name = (
            "gold_before_vert" if paths["gold_before_vert"].is_file() else "gold"
        )
        return run_scalar_compare(
            kind,
            data_dir,
            nomvar=nom,
            limit=limit,
            halo=halo,
            nsprd=nsprd,
            mtrsh=mtrsh,
            use_dst_mask=use_dst_mask,
            method=method,
            uwgdir=uwgdir,
            gold_name=gold_name,
        )
    gold_vert = (
        paths["gold_after_vert"]
        if paths["gold_after_vert"].is_file()
        else paths["gold"]
    )
    tmask_path = paths["tmask"] if paths["tmask"].is_file() else None
    src_cks = cube_keys(paths["src"], nom)
    gold_cks = cube_keys(gold_vert, nom)
    gold_set = {(c.dateo, c.ip2) for c in gold_cks}
    common = [c for c in src_cks if (c.dateo, c.ip2) in gold_set]
    if not common:
        # Fall back to 2-D scalar compare of the first matching ip1.
        return run_scalar_compare(
            kind,
            data_dir,
            nomvar=nom,
            limit=limit,
            halo=halo,
            nsprd=nsprd,
            mtrsh=mtrsh,
            use_dst_mask=use_dst_mask,
            method=method,
            uwgdir=uwgdir,
        )
    if limit is not None:
        common = common[: max(0, int(limit))]
    rg = build_o_regridder(
        paths["src"],
        paths["grid"],
        nsprd=nsprd,
        mtrsh=mtrsh,
        use_dst_mask=use_dst_mask,
        method=method,
        uwgdir=uwgdir,
    )
    ocean = load_btmy_mask(paths["grid"]) if use_dst_mask else None
    dst_wet = dst_depths = None
    if tmask_path is not None:
        dst_wet, dst_depths = load_tmask_wet(tmask_path)
    reports: List[DiffReport] = []
    keys_out: List[Any] = []
    for ck in common:
        src_cube, src_ip1, src_z = load_cube(paths["src"], nom, ck)
        horiz = np.stack([rg(src_cube[k]) for k in range(src_cube.shape[0])])
        gold_cube, gold_ip1, gold_z = load_cube(gold_vert, nom, ck)
        if dst_depths is None:
            dst_z = gold_z
            d_wet = np.isfinite(gold_cube)
        else:
            dst_z = dst_depths
            d_wet = dst_wet
        src_wet = np.isfinite(horiz)
        out, _ow = apply_ocean_vinterp(
            horiz,
            src_z,
            dst_z,
            src_wet=src_wet,
            dst_wet=d_wet,
            nsprdh=nsprdh,
            nsprdv=nsprdv,
        )
        n = min(out.shape[0], gold_cube.shape[0])
        for k in range(n):
            reports.append(
                compare_fields(
                    _ocean_nan(out[k], ocean),
                    _ocean_nan(gold_cube[k], ocean),
                    halo=halo,
                )
            )
            keys_out.append(FieldKey(dateo=ck.dateo, ip1=int(gold_ip1[k]), ip2=ck.ip2))
    max_abs = max(r.max_abs for r in reports)
    rmse = float(np.sqrt(np.mean([r.rmse**2 for r in reports])))
    return ScalarSummary(reports=reports, keys=keys_out, max_abs=max_abs, rmse=rmse)
