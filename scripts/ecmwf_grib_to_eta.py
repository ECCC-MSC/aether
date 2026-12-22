#!/usr/bin/env python3
"""ECMWF GRIB → GDPS G0 ETA-grid FST (aether H+V, boreal.io write).

Opens GRIB with cfgrib, remaps horizontally onto a GDPS G0 ETA reference grid,
and writes FST with ``boreal.io.write_fst``. Hybrid fields are also remapped
vertically onto ETA sigma via Visint. Surface / other levels are horizontal-only
2D writes. Validation is **geometry-only** vs the ETA ref.

By default every ``shortName`` in the GRIB is discovered and remapped.
Use ``--include`` / ``--exclude`` (or ``--vars``) to subset. Known hall7 maps:
``t,u,v,w,q`` → ``TT,UU,VV,WW,HU`` (hybrid); ``2t,10u,10v`` → ``TT,UU,VV``
(surface). Values stay in ECMWF native units. UU/VV use ``Regridder.apply_uv``.

Horizontal OOB uses ``extrap="undef"`` (NaN). By default NaNs are kept on write;
pass ``--fill-value`` for a finite sentinel (georef-style NoData / SPI-friendly).

``--grib`` and ``--eta-ref`` are required. Hall7 hybrid feeds often lack surface
pressure; Visint builds lnP cubes with the ETA ``P0`` field.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

import numpy as np
import xarray as xr

DEFAULT_VARS = "all"

# Donor OpenData / nomvar names used when a synthesized field is absent from ETA.
_DONOR_CANDIDATES = ("AirTemp", "TT", "WindU", "UU")
_SURFACE_DONOR_CANDIDATES = ("Pressure_Sfc", "P0", "AirTemp", "TT")


@dataclass(frozen=True)
class FieldSpec:
    short_name: str
    nomvar: str
    opendata: tuple[str, ...]
    units: str
    type_of_level: str = "hybrid"
    uv_pair: bool = False  # part of a geographic U/V apply_uv pair
    uv_partner: str = ""  # shortName of the other wind component
    synthesized: bool = False  # not in FIELD_SPECS; may need donor template

    @property
    def is_hybrid(self) -> bool:
        return self.type_of_level == "hybrid"


# ECMWF shortName → CMC FST / OpenData template names (native units).
FIELD_SPECS: dict[str, FieldSpec] = {
    "t": FieldSpec("t", "TT", ("AirTemp", "TT"), "K"),
    "u": FieldSpec("u", "UU", ("WindU", "UU"), "m/s", uv_pair=True, uv_partner="v"),
    "v": FieldSpec("v", "VV", ("WindV", "VV"), "m/s", uv_pair=True, uv_partner="u"),
    "w": FieldSpec("w", "WW", ("VerticalVelocity", "WW"), "Pa/s"),
    "q": FieldSpec("q", "HU", ("SpecificHumidity", "HU"), "kg/kg"),
    "2t": FieldSpec("2t", "TT", ("AirTemp", "TT"), "K", type_of_level="surface"),
    "10u": FieldSpec(
        "10u",
        "UU",
        ("WindU", "UU"),
        "m/s",
        type_of_level="surface",
        uv_pair=True,
        uv_partner="10v",
    ),
    "10v": FieldSpec(
        "10v",
        "VV",
        ("WindV", "VV"),
        "m/s",
        type_of_level="surface",
        uv_pair=True,
        uv_partner="10u",
    ),
}


def _timer(label: str, t0: float) -> None:
    print(f"[timer] {label:20s} {time.perf_counter() - t0:8.2f}s")


def _split_csv(raw: Optional[str]) -> list[str]:
    if raw is None:
        return []
    return [s.strip() for s in str(raw).split(",") if s.strip()]


def _require_cmcio():
    try:
        from boreal.io import open_fst, write_fst
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            f"boreal.io is required (pixi add --feature dev boreal-io). Import failed: {exc}"
        ) from exc
    return open_fst, write_fst


def _require_cfgrib():
    try:
        import cfgrib  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            f"cfgrib/eccodes required (pixi add --feature dev cfgrib eccodes). Import failed: {exc}"
        ) from exc


def discover_short_names(path: str | Path) -> list[tuple[str, str]]:
    """Unique ``(shortName, typeOfLevel)``; hybrid wins if a name appears twice."""
    import eccodes as ec

    by_name: dict[str, str] = {}
    with open(path, "rb") as fh:
        while True:
            gid = ec.codes_grib_new_from_file(fh)
            if gid is None:
                break
            try:
                sn = str(ec.codes_get(gid, "shortName"))
                tl = str(ec.codes_get(gid, "typeOfLevel"))
                prev = by_name.get(sn)
                if prev is None or (tl == "hybrid" and prev != "hybrid"):
                    by_name[sn] = tl
            finally:
                ec.codes_release(gid)
    if not by_name:
        raise SystemExit(f"no shortNames in {path}")
    known = [(n, by_name[n]) for n in FIELD_SPECS if n in by_name]
    extra = sorted(
        ((n, tl) for n, tl in by_name.items() if n not in FIELD_SPECS),
        key=lambda x: x[0],
    )
    return known + extra


def discover_hybrid_short_names(path: str | Path) -> list[str]:
    """Unique ECMWF ``shortName`` values with ``typeOfLevel=hybrid``."""
    return [n for n, tl in discover_short_names(path) if tl == "hybrid"]


def _grib_units_for_short_name(
    path: str | Path,
    short_name: str,
    *,
    type_of_level: Optional[str] = None,
) -> str:
    """Read eccodes ``units`` from the first matching message."""
    import eccodes as ec

    with open(path, "rb") as fh:
        while True:
            gid = ec.codes_grib_new_from_file(fh)
            if gid is None:
                break
            try:
                if ec.codes_get(gid, "shortName") != short_name:
                    continue
                if type_of_level is not None and ec.codes_get(gid, "typeOfLevel") != type_of_level:
                    continue
                try:
                    return str(ec.codes_get(gid, "units"))
                except Exception:
                    return ""
            finally:
                ec.codes_release(gid)
    return ""


def _synthesize_field_spec(
    path: str | Path,
    short_name: str,
    *,
    type_of_level: str,
) -> FieldSpec:
    nomvar = short_name.upper()[:4]
    units = _grib_units_for_short_name(path, short_name, type_of_level=type_of_level) or ""
    return FieldSpec(
        short_name,
        nomvar,
        (nomvar,),
        units,
        type_of_level=type_of_level,
        synthesized=True,
    )


def _spec_for_name(
    path: str | Path,
    short_name: str,
    type_of_level: str,
) -> FieldSpec:
    if short_name in FIELD_SPECS:
        base = FIELD_SPECS[short_name]
        if base.type_of_level != type_of_level:
            return replace(base, type_of_level=type_of_level)
        return base
    return _synthesize_field_spec(path, short_name, type_of_level=type_of_level)


def resolve_field_specs(
    grib: str | Path,
    *,
    vars_arg: str = DEFAULT_VARS,
    include: Optional[str] = None,
    exclude: Optional[str] = None,
) -> list[FieldSpec]:
    """Resolve discovery / ``--vars`` / ``--include`` / ``--exclude`` into FieldSpecs."""
    discovered = discover_short_names(grib)
    discovered_map = {n: tl for n, tl in discovered}
    print("[grib] discovered shortNames: " + ",".join(f"{n}({tl})" for n, tl in discovered))

    include_list = _split_csv(include)
    vars_raw = (vars_arg or "").strip()
    vars_is_all = (not vars_raw) or vars_raw.lower() == "all"
    vars_list = [] if vars_is_all else _split_csv(vars_raw)

    if include_list and vars_list:
        raise SystemExit("use either --include or --vars (non-all), not both")

    if include_list:
        names = include_list
    elif vars_list:
        names = vars_list
    else:
        names = [n for n, _ in discovered]

    exclude_set = set(_split_csv(exclude))
    names = [n for n in names if n not in exclude_set]
    if not names:
        raise SystemExit(
            "no shortNames left after --include/--vars/--exclude; "
            f"discovered={list(discovered_map)}"
        )

    out: list[FieldSpec] = []
    for name in names:
        if name not in discovered_map:
            raise SystemExit(f"shortName={name!r} not in GRIB; discovered={list(discovered_map)}")
        tl = discovered_map[name]
        spec = _spec_for_name(grib, name, tl)
        if spec.synthesized:
            print(
                f"[grib] synthesizing FieldSpec {name!r} → nomvar={spec.nomvar!r} "
                f"typeOfLevel={tl!r} units={spec.units!r}"
            )
        out.append(spec)
    return out


def open_grib_field(
    path: str | Path,
    *,
    short_name: str = "t",
    type_of_level: str = "hybrid",
) -> xr.Dataset:
    """Open one GRIB hypercube with cfgrib filters."""
    _require_cfgrib()
    ds = xr.open_dataset(
        str(path),
        engine="cfgrib",
        backend_kwargs={
            "filter_by_keys": {
                "shortName": short_name,
                "typeOfLevel": type_of_level,
            },
            "indexpath": "",
        },
    )
    if not ds.data_vars:
        raise SystemExit(
            f"no variables for shortName={short_name!r} typeOfLevel={type_of_level!r} in {path}"
        )
    return ds


def hybrid_ab_from_grib(
    path: str | Path, *, short_name: str = "t"
) -> tuple[np.ndarray, np.ndarray]:
    """ECMWF half-level ``pv`` → full-level A (Pa) / B midpoints."""
    import eccodes as ec

    with open(path, "rb") as fh:
        while True:
            gid = ec.codes_grib_new_from_file(fh)
            if gid is None:
                break
            try:
                if (
                    ec.codes_get(gid, "shortName") == short_name
                    and ec.codes_get(gid, "typeOfLevel") == "hybrid"
                    and int(ec.codes_get(gid, "level")) == 1
                ):
                    pv = np.asarray(ec.codes_get_array(gid, "pv"), dtype=np.float64)
                    nh = pv.size // 2
                    a_h, b_h = pv[:nh], pv[nh:]
                    a = 0.5 * (a_h[:-1] + a_h[1:])
                    b = 0.5 * (b_h[:-1] + b_h[1:])
                    return a, b
            finally:
                ec.codes_release(gid)
    raise SystemExit(f"could not read hybrid pv for {short_name!r} from {path}")


def grid_from_regular_ll(ds: xr.Dataset):
    """Build an aether ``Grid`` from cfgrib regular lat/lon coords."""
    from aether.grid import Grid

    if "latitude" not in ds.coords or "longitude" not in ds.coords:
        raise SystemExit("GRIB dataset missing latitude/longitude coords")
    lat_1d = np.asarray(ds["latitude"].values, dtype=np.float64)
    lon_1d = np.asarray(ds["longitude"].values, dtype=np.float64)
    lon2, lat2 = np.meshgrid(lon_1d, lat_1d)
    return Grid.from_lonlat(lon2, lat2, grtyp="L")


def _template_has_field(ds: xr.Dataset, candidates: tuple[str, ...]) -> bool:
    return any(name in ds.data_vars for name in candidates)


def load_eta_template(eta_ref: str | Path, fields: list[FieldSpec]) -> xr.Dataset:
    """Load P0 + requested nomvars; pull a donor 3D field when cloning is needed."""
    open_fst, _ = _require_cmcio()
    nomvars = {f.nomvar for f in fields} | {"P0"}
    # Prefer TT so known fields and synthesized clones share one open_fst pass.
    if any(f.synthesized for f in fields) or any(not f.is_hybrid for f in fields):
        nomvars |= {"TT"}
    groups = open_fst([str(eta_ref)], vars=sorted(nomvars), chunks=False)
    if not groups:
        raise SystemExit(f"open_fst returned no groups for {eta_ref}")
    tmpl = groups[0]

    missing = [f for f in fields if not _template_has_field(tmpl, f.opendata)]
    need_donor = missing or any(not f.is_hybrid for f in fields)
    if need_donor and not _template_has_field(tmpl, _DONOR_CANDIDATES):
        nomvars |= set(_DONOR_CANDIDATES)
        groups = open_fst([str(eta_ref)], vars=sorted(nomvars), chunks=False)
        if not groups:
            raise SystemExit(f"open_fst returned no groups for {eta_ref}")
        tmpl = groups[0]
        if missing and not _template_has_field(tmpl, _DONOR_CANDIDATES):
            raise SystemExit(
                f"ETA ref missing donor template among {_DONOR_CANDIDATES}; "
                f"cannot clone {[f.nomvar for f in missing]}"
            )
    return tmpl


def _field_name(ds: xr.Dataset, candidates: tuple[str, ...]) -> str:
    for name in candidates:
        if name in ds.data_vars:
            return name
    raise SystemExit(f"none of {candidates} in dataset vars={list(ds.data_vars)}")


def _field_name_or_none(ds: xr.Dataset, candidates: tuple[str, ...]) -> Optional[str]:
    for name in candidates:
        if name in ds.data_vars:
            return name
    return None


def _donor_template_name(ds: xr.Dataset) -> str:
    name = _field_name_or_none(ds, _DONOR_CANDIDATES)
    if name is not None:
        return name
    for vname, da in ds.data_vars.items():
        if da.ndim == 4:
            return vname
    raise SystemExit(f"no 4D donor field in ETA template vars={list(ds.data_vars)}")


def _surface_template_name(ds: xr.Dataset) -> str:
    name = _field_name_or_none(ds, _SURFACE_DONOR_CANDIDATES)
    if name is not None:
        return name
    return _donor_template_name(ds)


def _grib_da(grib_ds: xr.Dataset, short_name: str) -> xr.DataArray:
    vname = _field_name(grib_ds, (short_name,))
    da = grib_ds[vname]
    keep = {
        "hybrid",
        "latitude",
        "longitude",
        "time",
        "step",
        "valid_time",
        "surface",
    }
    drop = [c for c in da.coords if c not in keep]
    return da.drop_vars([c for c in drop if c in da.coords], errors="ignore")


def _make_regridder(src_grid, dst_grid, *, weights: Path, reuse_weights: bool, method: str):
    from aether import Regridder

    return Regridder(
        src_grid,
        dst_grid,
        method=method,
        filename=weights,
        reuse_weights=reuse_weights and weights.is_file(),
        extrap="undef",
        input_dims=("latitude", "longitude"),
        apply_dtype="float32",
    )


def _to_ny_nx_nlev(remapped: xr.DataArray | np.ndarray) -> np.ndarray:
    """Normalize remapped (hybrid, y, x) → (ny, nx, nlev)."""
    if isinstance(remapped, xr.DataArray):
        if "hybrid" not in remapped.dims:
            raise SystemExit("no hybrid dim on remapped field")
        spatial = [d for d in remapped.dims if d not in ("hybrid", "time", "step", "valid_time")]
        if len(spatial) != 2:
            spatial = list(remapped.dims[-2:])
        leading = [d for d in remapped.dims if d not in spatial and d != "hybrid"]
        ordered = leading + ["hybrid"] + spatial
        arr = remapped.transpose(*[d for d in ordered if d in remapped.dims]).values
    else:
        arr = np.asarray(remapped)
    while arr.ndim > 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3:
        raise SystemExit(f"expected 3D after squeeze, got {arr.shape}")
    return np.transpose(arr, (1, 2, 0))  # (ny, nx, nlev)


def _to_ny_nx(remapped: xr.DataArray | np.ndarray) -> np.ndarray:
    """Normalize remapped surface / 2D field → (ny, nx)."""
    if isinstance(remapped, xr.DataArray):
        spatial = [
            d for d in remapped.dims if d not in ("time", "step", "valid_time", "surface", "hybrid")
        ]
        if len(spatial) != 2:
            spatial = list(remapped.dims[-2:])
        arr = remapped.transpose(*spatial).values
    else:
        arr = np.asarray(remapped)
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise SystemExit(f"expected 2D after squeeze, got {arr.shape}")
    return np.asarray(arr, dtype=np.float32)


def remap_scalar(
    rg,
    grib_ds: xr.Dataset,
    *,
    short_name: str,
    max_levels: Optional[int],
) -> np.ndarray:
    da = _grib_da(grib_ds, short_name)
    if max_levels is not None and "hybrid" in da.dims:
        da = da.isel(hybrid=slice(0, int(max_levels)))
    t0 = time.perf_counter()
    out = rg(da)
    _timer(f"h_remap_{short_name}", t0)
    return _to_ny_nx_nlev(out)


def remap_scalar_2d(
    rg,
    grib_ds: xr.Dataset,
    *,
    short_name: str,
) -> np.ndarray:
    da = _grib_da(grib_ds, short_name)
    t0 = time.perf_counter()
    out = rg(da)
    _timer(f"h_remap_{short_name}", t0)
    return _to_ny_nx(out)


def remap_uv(
    rg,
    u_ds: xr.Dataset,
    v_ds: xr.Dataset,
    *,
    u_name: str = "u",
    v_name: str = "v",
    max_levels: Optional[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Geographic U/V → grid-relative UU/VV via apply_uv (level loop)."""
    u_da = _grib_da(u_ds, u_name)
    v_da = _grib_da(v_ds, v_name)
    if max_levels is not None and "hybrid" in u_da.dims:
        u_da = u_da.isel(hybrid=slice(0, int(max_levels)))
        v_da = v_da.isel(hybrid=slice(0, int(max_levels)))
    u = np.asarray(u_da.transpose("hybrid", "latitude", "longitude").values, dtype=np.float64)
    v = np.asarray(v_da.transpose("hybrid", "latitude", "longitude").values, dtype=np.float64)
    if u.shape != v.shape:
        raise SystemExit(f"U/V shape mismatch {u.shape} vs {v.shape}")
    nlev = u.shape[0]
    ny_d, nx_d = int(rg.grid_out.ny), int(rg.grid_out.nx)
    uu = np.empty((nlev, ny_d, nx_d), dtype=np.float64)
    vv = np.empty((nlev, ny_d, nx_d), dtype=np.float64)
    t0 = time.perf_counter()
    for k in range(nlev):
        uu[k], vv[k] = rg.apply_uv(u[k], v[k])
    _timer("h_remap_uv", t0)
    # (nlev, y, x) → (ny, nx, nlev)
    return np.transpose(uu, (1, 2, 0)), np.transpose(vv, (1, 2, 0))


def remap_uv_2d(
    rg,
    u_ds: xr.Dataset,
    v_ds: xr.Dataset,
    *,
    u_name: str,
    v_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Geographic surface U/V → grid-relative via apply_uv."""
    u_da = _grib_da(u_ds, u_name)
    v_da = _grib_da(v_ds, v_name)
    # Drop leading singleton dims; keep lat/lon last.
    u = np.asarray(u_da.values, dtype=np.float64)
    v = np.asarray(v_da.values, dtype=np.float64)
    while u.ndim > 2 and u.shape[0] == 1:
        u = u[0]
        v = v[0]
    if u.ndim != 2 or v.ndim != 2:
        raise SystemExit(f"expected 2D U/V, got {u.shape} / {v.shape}")
    t0 = time.perf_counter()
    uu, vv = rg.apply_uv(u, v)
    _timer(f"h_remap_uv_{u_name}_{v_name}", t0)
    return np.asarray(uu, dtype=np.float32), np.asarray(vv, dtype=np.float32)


def _make_visint(
    *,
    a_src_pa: np.ndarray,
    b_src: np.ndarray,
    sigma_dst: np.ndarray,
    p0_mb: np.ndarray,
    n_src: int,
):
    """Build a Visint handle once (same hybrid→sigma / P0 for all fields)."""
    from aether.vertical import VerticalGrid, VerticalInterpolator

    if a_src_pa.size != n_src or b_src.size != n_src:
        raise ValueError(f"A/B length {a_src_pa.size}/{b_src.size} != field levels {n_src}")
    # ECMWF: P=A+B·Ps with A in Pa. Visint vcode 1001 — A in mb to match ETA P0.
    a_mb = np.asarray(a_src_pa, dtype=np.float64) * 0.01
    b = np.asarray(b_src, dtype=np.float64)
    n_dst = int(sigma_dst.size)
    src = VerticalGrid.from_ab(1001, a_mb, b)
    dst = VerticalGrid.from_ab(
        1001,
        np.zeros(n_dst, dtype=np.float64),
        np.asarray(sigma_dst, dtype=np.float64),
    )
    p0 = np.ascontiguousarray(p0_mb, dtype=np.float64).reshape(-1)
    vi = VerticalInterpolator()
    vi.visetopt("interptype", "linear")
    vi.visetopt("extraptype", "clamped")
    t0 = time.perf_counter()
    vi.videfset(dst, src, p0)
    _timer("vertical_videfset", t0)
    return vi


def vertical_to_eta(vi, field_yx_lev: np.ndarray) -> np.ndarray:
    """Apply an already-configured Visint: ``(ny,nx,n_src)`` → ``(ny,nx,n_dst)``."""
    ny, nx, n_src = field_yx_lev.shape
    state = np.ascontiguousarray(field_yx_lev.reshape(ny * nx, n_src), dtype=np.float64)
    t0 = time.perf_counter()
    out = vi.visint(state)
    _timer("vertical_visint", t0)
    return np.asarray(out, dtype=np.float32).reshape(ny, nx, -1)


def _spi_friendly_meta(attrs: dict) -> dict:
    """Keep only ``>>``/``^^`` axis meta — drop ``LA``/``LO`` for librmn/SPI.

    boreal-io re-encodes companions from ``fst_meta_records``. Re-packing ops
    ``LA``/``LO`` (datyp 133) has produced bodies that ``c_fstluk`` rejects
    while boreal-io still unpacks them. SPI builds Z/E grids from tic/tac.
    """
    import json

    out = dict(attrs)
    raw = out.get("fst_meta_records")
    if not raw:
        return out
    try:
        meta = json.loads(raw) if isinstance(raw, str) else list(raw)
    except (TypeError, json.JSONDecodeError):
        return out
    keep = [m for m in meta if str(m.get("nomvar", "")).strip() in (">>", "^^")]
    out["fst_meta_records"] = json.dumps(keep)
    return out


def apply_fill_value(
    vals: np.ndarray,
    fill_value: Optional[float],
    *,
    label: str = "",
) -> np.ndarray:
    """Optionally replace non-finite values; default keeps NaNs (georef NoData)."""
    arr = np.asarray(vals, dtype=np.float32)
    n_nan = int((~np.isfinite(arr)).sum())
    if n_nan == 0:
        return arr
    tag = f" ({label})" if label else ""
    if fill_value is None:
        print(f"[write] keeping {n_nan} NaNs{tag} (no --fill-value)")
        return arr
    print(f"[write] replacing {n_nan} NaNs{tag} with fill_value={float(fill_value):g}")
    return np.where(np.isfinite(arr), arr, np.float32(fill_value))


def _pack_level_cube(
    template_da: xr.DataArray,
    cube_yx_lev: np.ndarray,
    *,
    fill_value: Optional[float],
) -> np.ndarray:
    """``(rlat,rlon,vertical)`` → ``(time,vertical,rlat,rlon)``; optional NaN fill."""
    tt = np.asarray(cube_yx_lev, dtype=np.float32)
    if tt.shape != (
        template_da.sizes["rlat"],
        template_da.sizes["rlon"],
        template_da.sizes["vertical"],
    ):
        if tt.shape == (
            template_da.sizes["vertical"],
            template_da.sizes["rlat"],
            template_da.sizes["rlon"],
        ):
            tt = np.transpose(tt, (1, 2, 0))
        else:
            raise SystemExit(
                f"field shape {tt.shape} incompatible with template {template_da.shape}"
            )
    vals = np.transpose(tt, (2, 0, 1))[None, ...]
    return apply_fill_value(vals, fill_value)


def _as_surface_template(da: xr.DataArray) -> xr.DataArray:
    """Reduce a template DataArray to horizontal (+ optional time) surface shape."""
    drop = [d for d in da.dims if d not in ("time", "rlat", "rlon")]
    if not drop:
        return da
    return da.isel({d: 0 for d in drop}, drop=True)


def _pack_surface_field(
    template_da: xr.DataArray,
    field_yx: np.ndarray,
    *,
    fill_value: Optional[float],
) -> np.ndarray:
    """Pack ``(ny, nx)`` into a 2D/3D ETA surface-shaped array."""
    yy = np.asarray(field_yx, dtype=np.float32)
    if "rlat" not in template_da.sizes or "rlon" not in template_da.sizes:
        raise SystemExit(f"surface template missing rlat/rlon: dims={template_da.dims}")
    ny = int(template_da.sizes["rlat"])
    nx = int(template_da.sizes["rlon"])
    if yy.shape != (ny, nx):
        raise SystemExit(f"surface shape {yy.shape} incompatible with {(ny, nx)}")

    if template_da.ndim == 2:
        vals = yy
    elif template_da.ndim == 3:
        vals = np.broadcast_to(yy, template_da.shape).copy()
    else:
        raise SystemExit(
            f"unexpected surface template ndim={template_da.ndim} dims={template_da.dims}"
        )
    return apply_fill_value(vals, fill_value, label="surface")


def _stamp_field_attrs(
    out_da: xr.DataArray,
    spec: FieldSpec,
    *,
    etiket: str,
) -> xr.DataArray:
    out_da.attrs = dict(out_da.attrs)
    out_da.attrs["fst_nomvar"] = spec.nomvar
    out_da.attrs["nomvar"] = spec.nomvar
    out_da.attrs["fst_typvar"] = "P"
    out_da.attrs["typvar"] = "P"
    out_da.attrs["units"] = spec.units
    out_da.attrs.pop("fst_datyp", None)
    out_da.attrs.pop("fst_nbits", None)
    if etiket:
        out_da.attrs["fst_etiket"] = etiket[:12]
    return out_da


def build_output_dataset(
    template: xr.Dataset,
    fields: dict[str, np.ndarray],
    specs: list[FieldSpec],
    *,
    etiket: str = "AETHER",
    fill_value: Optional[float] = None,
) -> xr.Dataset:
    """Wrap remapped fields in an ETA-shaped Dataset for ``write_fst``.

    ``fields`` is keyed by ``short_name`` (unique even when nomvars collide).
    """
    keep_names: list[str] = []
    out = xr.Dataset(
        coords=template.coords,
        attrs=_spi_friendly_meta(dict(template.attrs)),
    )
    donor_name: Optional[str] = None
    surface_tmpl_name: Optional[str] = None

    for spec in specs:
        if spec.short_name not in fields:
            continue
        data = fields[spec.short_name]

        if spec.is_hybrid:
            tmpl_name = _field_name_or_none(template, spec.opendata)
            if tmpl_name is None or template[tmpl_name].ndim != 4:
                if donor_name is None:
                    donor_name = _donor_template_name(template)
                print(
                    f"[write] cloning donor {donor_name!r} → {spec.nomvar!r} "
                    f"(shortName={spec.short_name})"
                )
                da = template[donor_name]
            else:
                da = template[tmpl_name]
            if da.ndim != 4:
                raise SystemExit(f"unexpected hybrid template dims {da.dims}")
            vals = _pack_level_cube(da, data, fill_value=fill_value)
            out_da = da.copy(deep=True)
            out_da.data = vals
        else:
            tmpl_name = _field_name_or_none(template, spec.opendata)
            if tmpl_name is not None and template[tmpl_name].ndim in (2, 3):
                da = template[tmpl_name]
            else:
                if surface_tmpl_name is None:
                    surface_tmpl_name = _surface_template_name(template)
                print(
                    f"[write] surface template {surface_tmpl_name!r} → {spec.nomvar!r} "
                    f"(shortName={spec.short_name})"
                )
                da = _as_surface_template(template[surface_tmpl_name])
            vals = _pack_surface_field(da, data, fill_value=fill_value)
            out_da = da.copy(deep=True)
            out_da.data = vals

        out_da = _stamp_field_attrs(out_da, spec, etiket=etiket)
        out_key = spec.short_name
        out[out_key] = out_da
        keep_names.append(out_key)

    if not keep_names:
        raise SystemExit("no fields to write")
    return out[keep_names]


def _uv_pairs(specs: list[FieldSpec]) -> list[tuple[FieldSpec, FieldSpec]]:
    """Return (u_spec, v_spec) pairs present in specs."""
    by_name = {s.short_name: s for s in specs}
    pairs: list[tuple[FieldSpec, FieldSpec]] = []
    seen: set[str] = set()
    for spec in specs:
        if not spec.uv_pair or spec.short_name in seen:
            continue
        partner = by_name.get(spec.uv_partner)
        if partner is None or not partner.uv_pair:
            continue
        # Order so first is the "u-like" component (partner points at v).
        if spec.uv_partner.endswith("v") or spec.uv_partner == "v":
            u_spec, v_spec = spec, partner
        else:
            u_spec, v_spec = partner, spec
        pairs.append((u_spec, v_spec))
        seen.add(u_spec.short_name)
        seen.add(v_spec.short_name)
    return pairs


def _load_geometry_mod(repo: Path):
    scripts = repo / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    from grib_eta_geometry import compare_fst_geometry, summarize_scan

    return compare_fst_geometry, summarize_scan


def run_pipeline(args: argparse.Namespace) -> int:
    from aether.fst_io import grids_from_fst

    _, write_fst = _require_cmcio()
    grib = Path(args.grib)
    eta_ref = Path(args.eta_ref)
    output = Path(args.output)
    weights = Path(args.weights)
    output.parent.mkdir(parents=True, exist_ok=True)
    weights.parent.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[1]

    vars_arg = args.vars
    if args.var is not None:
        vars_arg = args.var
    specs = resolve_field_specs(
        grib,
        vars_arg=vars_arg if vars_arg is not None else DEFAULT_VARS,
        include=args.include,
        exclude=args.exclude,
    )
    hybrid_specs = [s for s in specs if s.is_hybrid]
    surface_specs = [s for s in specs if not s.is_hybrid]
    print(
        f"[grib] selected hybrid={[s.short_name for s in hybrid_specs]} "
        f"surface/other={[s.short_name for s in surface_specs]}"
    )

    if args.compare_only:
        compare_fst_geometry, summarize_scan = _load_geometry_mod(repo)
        print("[compare-only]", output, "vs", eta_ref)
        for line in summarize_scan(output):
            print(" ", line)
        report = compare_fst_geometry(output, eta_ref, atol_axis=args.atol)
        for m in report.messages:
            print("[geometry]", m)
        return 0 if report.ok else 1

    # Grid probe: prefer hybrid t, else first hybrid, else first surface.
    probe_spec = next(
        (s for s in hybrid_specs if s.short_name == "t"),
        hybrid_specs[0] if hybrid_specs else specs[0],
    )
    t0 = time.perf_counter()
    probe = open_grib_field(
        grib, short_name=probe_spec.short_name, type_of_level=probe_spec.type_of_level
    )
    _timer("open_grib_probe", t0)
    print(
        f"[grib] probe={probe_spec.short_name}/{probe_spec.type_of_level} "
        f"dims={dict(probe.sizes)} → {[s.nomvar for s in specs]}"
    )

    src_grid = grid_from_regular_ll(probe)
    t0 = time.perf_counter()
    dst_grid = grids_from_fst(eta_ref)[0]
    tmpl = load_eta_template(eta_ref, specs)
    _timer("open_eta", t0)
    print(
        f"[eta] grid={dst_grid.grtyp} {dst_grid.nx}x{dst_grid.ny} "
        f"vctype={tmpl.attrs.get('fst_vctype')} vertical={tmpl.sizes.get('vertical')}"
    )

    rg = _make_regridder(
        src_grid,
        dst_grid,
        weights=weights,
        reuse_weights=args.reuse_weights,
        method=args.method,
    )

    remapped: dict[str, np.ndarray] = {}  # short_name → array

    # --- Hybrid UV + scalars ---
    hybrid_pairs = _uv_pairs(hybrid_specs)
    paired_hybrid = {s.short_name for pair in hybrid_pairs for s in pair}
    for u_spec, v_spec in hybrid_pairs:
        t0 = time.perf_counter()
        u_ds = open_grib_field(
            grib, short_name=u_spec.short_name, type_of_level=u_spec.type_of_level
        )
        v_ds = open_grib_field(
            grib, short_name=v_spec.short_name, type_of_level=v_spec.type_of_level
        )
        _timer("open_grib_uv", t0)
        uu, vv = remap_uv(
            rg,
            u_ds,
            v_ds,
            u_name=u_spec.short_name,
            v_name=v_spec.short_name,
            max_levels=args.max_levels,
        )
        remapped[u_spec.short_name] = uu
        remapped[v_spec.short_name] = vv
        u_ds.close()
        v_ds.close()

    for spec in hybrid_specs:
        if spec.short_name in remapped:
            continue
        if spec.uv_pair and spec.short_name not in paired_hybrid:
            print(
                f"[warn] only one of {spec.short_name}/{spec.uv_partner} "
                "requested — scalar remap (no apply_uv)"
            )
        t0 = time.perf_counter()
        ds = open_grib_field(grib, short_name=spec.short_name, type_of_level=spec.type_of_level)
        _timer(f"open_grib_{spec.short_name}", t0)
        remapped[spec.short_name] = remap_scalar(
            rg, ds, short_name=spec.short_name, max_levels=args.max_levels
        )
        ds.close()
        print(f"[remap] {spec.nomvar}({spec.short_name}) shape={remapped[spec.short_name].shape}")

    # --- Surface UV + scalars ---
    surface_pairs = _uv_pairs(surface_specs)
    paired_surface = {s.short_name for pair in surface_pairs for s in pair}
    for u_spec, v_spec in surface_pairs:
        t0 = time.perf_counter()
        u_ds = open_grib_field(
            grib, short_name=u_spec.short_name, type_of_level=u_spec.type_of_level
        )
        v_ds = open_grib_field(
            grib, short_name=v_spec.short_name, type_of_level=v_spec.type_of_level
        )
        _timer(f"open_grib_{u_spec.short_name}_{v_spec.short_name}", t0)
        uu, vv = remap_uv_2d(
            rg,
            u_ds,
            v_ds,
            u_name=u_spec.short_name,
            v_name=v_spec.short_name,
        )
        remapped[u_spec.short_name] = uu
        remapped[v_spec.short_name] = vv
        u_ds.close()
        v_ds.close()
        print(f"[remap] {u_spec.nomvar}({u_spec.short_name}) shape={uu.shape}")
        print(f"[remap] {v_spec.nomvar}({v_spec.short_name}) shape={vv.shape}")

    for spec in surface_specs:
        if spec.short_name in remapped:
            continue
        if spec.uv_pair and spec.short_name not in paired_surface:
            print(
                f"[warn] only one of {spec.short_name}/{spec.uv_partner} "
                "requested — scalar remap (no apply_uv)"
            )
        t0 = time.perf_counter()
        ds = open_grib_field(grib, short_name=spec.short_name, type_of_level=spec.type_of_level)
        _timer(f"open_grib_{spec.short_name}", t0)
        remapped[spec.short_name] = remap_scalar_2d(rg, ds, short_name=spec.short_name)
        ds.close()
        print(f"[remap] {spec.nomvar}({spec.short_name}) shape={remapped[spec.short_name].shape}")

    probe.close()

    out_fields: dict[str, np.ndarray] = {}

    if hybrid_specs:
        pv_name = next(
            (s.short_name for s in hybrid_specs if s.short_name == "t"),
            hybrid_specs[0].short_name,
        )
        t0 = time.perf_counter()
        a_pa, b = hybrid_ab_from_grib(grib, short_name=pv_name)
        _timer("read_pv", t0)
        if args.max_levels is not None:
            a_pa = a_pa[: int(args.max_levels)]
            b = b[: int(args.max_levels)]

        sample = remapped[hybrid_specs[0].short_name]
        if args.max_levels is not None and sample.shape[-1] != a_pa.size:
            a_pa = a_pa[: sample.shape[-1]]
            b = b[: sample.shape[-1]]

        p0_name = _field_name(tmpl, ("Pressure_Sfc", "P0"))
        p0 = np.asarray(tmpl[p0_name].values, dtype=np.float64)
        while p0.ndim > 2 and p0.shape[0] == 1:
            p0 = p0[0]
        if p0.shape != sample.shape[:2]:
            raise SystemExit(f"P0 shape {p0.shape} != field horizontal {sample.shape[:2]}")

        sigma = np.asarray(tmpl["vertical"].values, dtype=np.float64)
        tmpl_h = tmpl
        if args.max_dst_levels is not None:
            sigma = sigma[: int(args.max_dst_levels)]
            tmpl_h = tmpl.isel(vertical=slice(0, int(args.max_dst_levels)))

        vi = None
        if not args.horizontal_only:
            vi = _make_visint(
                a_src_pa=a_pa,
                b_src=b,
                sigma_dst=sigma,
                p0_mb=p0,
                n_src=sample.shape[-1],
            )
        for spec in hybrid_specs:
            cube = remapped[spec.short_name]
            if args.horizontal_only:
                ny, nx, nlev = cube.shape
                n_out = min(nlev, sigma.size)
                out = np.zeros((ny, nx, sigma.size), dtype=np.float32)
                out[:, :, :n_out] = cube[:, :, :n_out]
                print(f"[warn] --horizontal-only: {spec.nomvar} copied into leading sigma")
            else:
                assert vi is not None
                out = vertical_to_eta(vi, cube)
            out_fields[spec.short_name] = np.asarray(out, dtype=np.float32)
            print(
                f"[field] {spec.nomvar}({spec.short_name}) eta "
                f"shape={out_fields[spec.short_name].shape} units={spec.units}"
            )
        tmpl_write = tmpl_h
    else:
        tmpl_write = tmpl

    for spec in surface_specs:
        out_fields[spec.short_name] = np.asarray(remapped[spec.short_name], dtype=np.float32)
        print(
            f"[field] {spec.nomvar}({spec.short_name}) surface "
            f"shape={out_fields[spec.short_name].shape} units={spec.units}"
        )

    out_ds = build_output_dataset(
        tmpl_write,
        out_fields,
        specs,
        etiket=args.etiket,
        fill_value=args.fill_value,
    )
    t0 = time.perf_counter()
    nrec = write_fst(out_ds, str(output), overwrite=True, pack="ieee")
    _timer("write_fst", t0)
    print(f"[write] {output} records={nrec} size={output.stat().st_size}")

    if args.compare:
        compare_fst_geometry, summarize_scan = _load_geometry_mod(repo)
        print("[scan] output:")
        for line in summarize_scan(output):
            print(" ", line)
        report = compare_fst_geometry(output, eta_ref, atol_axis=args.atol)
        for m in report.messages:
            print("[geometry]", m)
        return 0 if report.ok else 1
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grib", required=True, help="Source ECMWF GRIB path")
    p.add_argument(
        "--eta-ref",
        required=True,
        help="GDPS ETA reference FST (grid + sigma + P0 + templates)",
    )
    p.add_argument("--output", default="out/ecmwf_tt_eta.std")
    p.add_argument("--weights", default="out/ecmwf_ll_to_g0_eta.parquet")
    p.add_argument(
        "--vars",
        default=DEFAULT_VARS,
        help="Comma-separated ECMWF shortNames, or 'all' to discover every shortName "
        f"(default {DEFAULT_VARS}). Alias for --include when not 'all'.",
    )
    p.add_argument(
        "--include",
        default=None,
        help="Comma-separated shortNames to keep (mutually exclusive with --vars non-all)",
    )
    p.add_argument(
        "--exclude",
        default=None,
        help="Comma-separated shortNames to drop after discovery / include",
    )
    p.add_argument(
        "--var",
        default=None,
        help="Deprecated alias: single shortName (overrides --vars)",
    )
    p.add_argument("--method", default="linear")
    p.add_argument(
        "--max-levels",
        type=int,
        default=None,
        help="Limit source hybrid levels (smoke / memory)",
    )
    p.add_argument(
        "--max-dst-levels",
        type=int,
        default=None,
        help="Limit destination sigma levels written",
    )
    p.add_argument(
        "--horizontal-only",
        action="store_true",
        help="Skip Visint; copy remapped hybrid slabs into sigma slots",
    )
    p.add_argument(
        "--reuse-weights",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument(
        "--compare",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Geometry-only compare vs --eta-ref (default: true)",
    )
    p.add_argument(
        "--compare-only",
        action="store_true",
        help="Skip remap; compare existing --output to --eta-ref",
    )
    p.add_argument("--atol", type=float, default=1e-4)
    p.add_argument("--etiket", default="AETHER")
    p.add_argument(
        "--fill-value",
        type=float,
        default=None,
        help="Replace OOB NaNs before write (default: keep NaN, like georef NoData). "
        "Example: --fill-value -999 for SPI/librmn typvar P without @@ bitmaps",
    )
    args = p.parse_args(argv)
    return run_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())
