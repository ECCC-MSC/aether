#!/usr/bin/env python3
"""UV quiver triptychs: source | apply_uv | scalar remap.

Default: GDPS g1 ``usr_prog_pres`` UU/VV from the classifier catalog.
Synthetic E→L / L→L panels remain available via ``--synth``.

Examples::

    pixi run -e dev gallery-uv
    pixi run -e dev python scripts/uv_quiver_gallery.py --synth --pair e2l
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from aether import Regridder, grids
from aether.grid import Grid
from aether.rpn_grids import rotated_egrid_to_lonlat, wrap_longitude
from aether.uv import wd2uv
from aether.viz import plot_uv_triptych

# Preferred GDPS product (identity geographic Z; winds = EN).
_GDPS_UU_PRODUCT = "gdps_20260519_g1_gridpt_usr_prog_pres"


def _rotated_e_grid(
    *,
    ni: int = 41,
    nj: int = 21,
    xlat1: float = 60.0,
    xlon1: float = -100.0,
    xlat2: float = 0.0,
    xlon2: float = -10.0,
) -> Grid:
    ax = np.linspace(-25.0, 25.0, ni)
    ay = np.linspace(-12.0, 12.0, nj)
    lat, lon = rotated_egrid_to_lonlat(xlat1, xlon1, xlat2, xlon2, ay, ax)
    lon = wrap_longitude(np.asarray(lon, dtype=np.float64))
    lat = np.asarray(lat, dtype=np.float64)
    return Grid(
        lon,
        lat,
        grtyp="E",
        attrs={
            "xlat1": xlat1,
            "xlon1": xlon1,
            "xlat2": xlat2,
            "xlon2": xlon2,
            "ni": ni,
            "nj": nj,
        },
        x_axis=ax,
        y_axis=ay,
    )


def _smooth_geo_wind(grid: Grid) -> Tuple[np.ndarray, np.ndarray]:
    spd = 8.0 + 4.0 * np.cos(np.deg2rad(grid.lat))
    direction = 270.0 + 25.0 * np.sin(np.deg2rad(grid.lon))
    return wd2uv(grid, spd, direction, grid.lat, grid.lon)


def _dst_covering(src: Grid, *, pad: float = 2.0, step: float = 1.5) -> Grid:
    return grids.global_latlon(
        lon_min=float(np.nanmin(src.lon)) + pad,
        lon_max=float(np.nanmax(src.lon)) - pad,
        lat_min=float(np.nanmin(src.lat)) + pad,
        lat_max=float(np.nanmax(src.lat)) - pad,
        dlon=step,
        dlat=step,
    )


def _write_pair(
    *,
    src: Grid,
    dst: Grid,
    uu: np.ndarray,
    vv: np.ndarray,
    out: Path,
    title: str,
    quiver_stride_src: int,
    quiver_stride_dst: int,
) -> Path:
    rg = Regridder(src, dst, method="bilinear", extrap="undef")
    uu_uv, vv_uv = rg.apply_uv(uu, vv, mode="interpuv")
    uu_s = rg(uu)
    vv_s = rg(vv)
    return plot_uv_triptych(
        uu,
        vv,
        uu_uv,
        vv_uv,
        uu_s,
        vv_s,
        src_grid=src,
        dst_grid=dst,
        out=out,
        title=title,
        quiver_stride_src=quiver_stride_src,
        quiver_stride_dst=quiver_stride_dst,
    )


def _pick_uv_names(ds) -> Tuple[str, str]:
    """Resolve UU/VV data_var names (open_fst often uses WindU / WindV)."""
    by_nom: dict[str, str] = {}
    for name, da in ds.data_vars.items():
        if "grid_mapping_name" in da.attrs:
            continue
        nv = str(da.attrs.get("nomvar") or da.attrs.get("fst_nomvar") or name)
        nv = nv.strip().upper()
        if nv in {"UU", "VV"} and name not in by_nom.values():
            by_nom[nv] = str(name)
        elif str(name).upper() in {"WINDU", "WINDV"} and da.ndim >= 2:
            key = "UU" if "U" in str(name).upper()[-1:] or "WINDU" in str(name).upper() else "VV"
            if "WINDU" in str(name).upper():
                by_nom.setdefault("UU", str(name))
            if "WINDV" in str(name).upper():
                by_nom.setdefault("VV", str(name))
    if "UU" in by_nom and "VV" in by_nom:
        return by_nom["UU"], by_nom["VV"]
    # Fallback: long_name
    u = v = None
    for name, da in ds.data_vars.items():
        ln = str(da.attrs.get("long_name", "")).lower()
        if u is None and ("u-component" in ln or ln == "u-wind"):
            u = str(name)
        if v is None and ("v-component" in ln or ln == "v-wind"):
            v = str(name)
    if u and v:
        return u, v
    raise ValueError(f"could not find UU/VV in {list(ds.data_vars)}")


def _as_level_2d(da, *, level_hpa: Optional[float]) -> np.ndarray:
    """Squeeze time; pick nearest pressure level when vertical exists."""
    import xarray as xr

    x = da
    if not isinstance(x, xr.DataArray):
        return np.asarray(x, dtype=np.float64)
    drop = [d for d in ("time", "forecast_period") if d in x.dims]
    if drop:
        x = x.isel({d: 0 for d in drop})
    if "vertical" in x.dims:
        if level_hpa is not None and "vertical" in x.coords:
            lev = np.asarray(x["vertical"].values, dtype=np.float64)
            idx = int(np.argmin(np.abs(lev - float(level_hpa))))
            x = x.isel(vertical=idx)
            print(f"  level vertical[{idx}]={lev[idx]} (want {level_hpa} hPa)")
        else:
            x = x.isel(vertical=0)
    while x.ndim > 2:
        x = x.isel({x.dims[0]: 0})
    return np.asarray(x.values, dtype=np.float64)


def _load_gdps_uv(
    *,
    catalog: Path,
    product_key: str,
    level_hpa: float,
) -> Tuple[Grid, np.ndarray, np.ndarray, Path, str]:
    from boreal.io import open_fst

    from aether.fst_io import pick_open_dataset
    from aether.gallery import _grid_from_ops_ds
    from aether.ops_catalog import (
        DEFAULT_OUT_SUITES,
        _checkpoint_index,
        resolve_product_path,
    )

    cat = Path(catalog)
    index = _checkpoint_index(DEFAULT_OUT_SUITES)
    path = resolve_product_path(product_key, index=index)
    if path is None:
        raise FileNotFoundError(
            f"could not resolve {product_key!r} (catalog={cat}, "
            f"out_suites={DEFAULT_OUT_SUITES})"
        )
    ds = pick_open_dataset(
        open_fst([str(path)], prefer_mojo=True, nomvars=["UU", "VV"], chunks=False)
    )
    uu_name, vv_name = _pick_uv_names(ds)
    src = _grid_from_ops_ds(ds, path=path)
    uu = _as_level_2d(ds[uu_name], level_hpa=level_hpa)
    vv = _as_level_2d(ds[vv_name], level_hpa=level_hpa)
    if uu.shape != src.shape:
        # open_fst sometimes (ny,nx) vs grid (nj,ni)
        if uu.T.shape == src.shape:
            uu, vv = uu.T, vv.T
        else:
            raise ValueError(f"UU shape {uu.shape} != grid {src.shape}")
    label = f"{product_key} · {path.name} · {uu_name}/{vv_name}"
    return src, uu, vv, path, label


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("out/uv_quiver_gallery"),
    )
    p.add_argument(
        "--synth",
        action="store_true",
        help="Render synthetic E→L / L→L instead of GDPS ops",
    )
    p.add_argument(
        "--pair",
        choices=("e2l", "l2l", "both"),
        default="both",
        help="Synthetic pairs only",
    )
    p.add_argument(
        "--catalog",
        type=Path,
        default=Path(
            ".cmc-no-site-root"
            "maintainer/fst-classifier-mojo/all_unique.parquet"
        ),
        help="Classifier all_unique.parquet (for logging / AETHER_CATALOG override)",
    )
    p.add_argument(
        "--product-key",
        default=_GDPS_UU_PRODUCT,
        help="Ops product_key with UU/VV (default GDPS g1 usr_prog_pres)",
    )
    p.add_argument("--level-hpa", type=float, default=500.0)
    p.add_argument("--dst-dlon", type=float, default=2.0)
    p.add_argument("--dst-dlat", type=float, default=2.0)
    p.add_argument("--quiver-stride-src", type=int, default=40)
    p.add_argument("--quiver-stride-dst", type=int, default=4)
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    if not args.synth:
        print(f"resolving {args.product_key} …")
        src, uu, vv, fst_path, label = _load_gdps_uv(
            catalog=args.catalog,
            product_key=args.product_key,
            level_hpa=args.level_hpa,
        )
        print(f"  fst={fst_path}")
        print(f"  grid {src.grtyp} {src.nx}×{src.ny}  UU range "
              f"[{np.nanmin(uu):.1f}, {np.nanmax(uu):.1f}]")
        dst = grids.global_latlon(dlon=args.dst_dlon, dlat=args.dst_dlat)
        path = _write_pair(
            src=src,
            dst=dst,
            uu=uu,
            vv=vv,
            out=args.out_dir / "uv_GDPS_Z_to_L_bilinear.png",
            title=f"GDPS UU/VV → L: apply_uv vs scalar\n{label}",
            quiver_stride_src=args.quiver_stride_src,
            quiver_stride_dst=args.quiver_stride_dst,
        )
        written.append(path)
    else:
        if args.pair in {"e2l", "both"}:
            src = _rotated_e_grid()
            dst = _dst_covering(src)
            uu, vv = _smooth_geo_wind(src)
            path = _write_pair(
                src=src,
                dst=dst,
                uu=uu,
                vv=vv,
                out=args.out_dir / "uv_E_to_L_bilinear.png",
                title="E→L UV: apply_uv (InterpUV) vs scalar UU/VV remap",
                quiver_stride_src=max(args.quiver_stride_src // 20, 2),
                quiver_stride_dst=max(args.quiver_stride_dst // 2, 2),
            )
            written.append(path)

        if args.pair in {"l2l", "both"}:
            src = grids.global_latlon(
                lon_min=-40.0,
                lon_max=40.0,
                lat_min=20.0,
                lat_max=70.0,
                dlon=2.0,
                dlat=2.0,
            )
            dst = grids.global_latlon(
                lon_min=-38.0,
                lon_max=38.0,
                lat_min=22.0,
                lat_max=68.0,
                dlon=3.0,
                dlat=3.0,
            )
            uu, vv = _smooth_geo_wind(src)
            path = _write_pair(
                src=src,
                dst=dst,
                uu=uu,
                vv=vv,
                out=args.out_dir / "uv_L_to_L_bilinear.png",
                title="L→L UV: apply_uv ≈ scalar remap (geographic components)",
                quiver_stride_src=max(args.quiver_stride_src // 20, 2),
                quiver_stride_dst=max(args.quiver_stride_dst // 2, 2),
            )
            written.append(path)

    for path in written:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
