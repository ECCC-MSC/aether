#!/usr/bin/env python3
"""Coastline gallery for  ECMWF GRIB → GDPS ETA.

Produces PNG panels under ``out/ecmwf_grib_to_eta_gallery/`` (and optionally
copies into ``docs/use-cases/assets/grib-to-eta/``).

Examples::

    pixi run -e dev python scripts/plot_ecmwf_grib_to_eta.py
    pixi run -e dev python scripts/plot_ecmwf_grib_to_eta.py --copy-docs
"""

from __future__ import annotations

import os
import argparse
import shutil
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import xarray as xr

DEFAULT_GRIB = os.environ.get("ECMWF_GRIB_PATH", "")
DEFAULT_ETA = (
    ".cmc-no-site-root"
)
DEFAULT_WEIGHTS = Path("out/ecmwf_ll_to_g0_eta_smoke.parquet")
DEFAULT_OUT = Path("out/ecmwf_grib_to_eta_gallery")
DOCS_ASSETS = Path("docs/use-cases/assets/grib-to-eta")


def _timer(label: str, t0: float) -> None:
    print(f"[timer] {label:20s} {time.perf_counter() - t0:8.2f}s")


def _open_grib_t(path: str | Path) -> xr.Dataset:
    return xr.open_dataset(
        str(path),
        engine="cfgrib",
        backend_kwargs={
            "filter_by_keys": {"shortName": "t", "typeOfLevel": "hybrid"},
            "indexpath": "",
        },
    )


def _src_grid(ds: xr.Dataset):
    from aether.grid import Grid

    lon2, lat2 = np.meshgrid(
        np.asarray(ds["longitude"].values, dtype=np.float64),
        np.asarray(ds["latitude"].values, dtype=np.float64),
    )
    return Grid.from_lonlat(lon2, lat2, grtyp="L")


def _wrap_lon(lon: np.ndarray) -> np.ndarray:
    """Map longitudes into ``[-180, 180)`` for PlateCarree pcolormesh."""
    out = np.asarray(lon, dtype=np.float64).copy()
    out = np.mod(out + 180.0, 360.0) - 180.0
    return out


def _basemap(ax) -> None:
    import cartopy.feature as cfeature

    ax.coastlines(resolution="110m", linewidth=0.7, color="k", zorder=5)
    try:
        ax.add_feature(cfeature.BORDERS.with_scale("110m"), linewidth=0.3, zorder=5)
        ax.add_feature(cfeature.LAND.with_scale("110m"), facecolor="#e8e4dc", zorder=0)
        ax.add_feature(cfeature.OCEAN.with_scale("110m"), facecolor="#d9e6f2", zorder=0)
    except Exception:
        pass
    # Avoid cartopy Gridliner + shapely ring errors on wrapped lon extents.
    ax.grid(True, linewidth=0.3, color="gray", alpha=0.35)


def _pcolormesh(ax, lon, lat, field, *, cmap, vmin, vmax, transform=None):
    kw = dict(cmap=cmap, vmin=vmin, vmax=vmax, shading="auto")
    if transform is not None:
        kw["transform"] = transform
    return ax.pcolormesh(_wrap_lon(lon), lat, field, **kw)


def _finite_stats(a: np.ndarray) -> str:
    m = np.isfinite(a)
    if not m.any():
        return "all-NaN"
    return (
        f"finite={100 * m.mean():.1f}%  "
        f"min={np.nanmin(a):.1f}  max={np.nanmax(a):.1f}  mean={np.nanmean(a):.1f}"
    )


def plot_triptych(
    *,
    src_lon: np.ndarray,
    src_lat: np.ndarray,
    src_field: np.ndarray,
    dst_lon: np.ndarray,
    dst_lat: np.ndarray,
    dst_field: np.ndarray,
    title: str,
    out: Path,
    extent: Optional[list[float]] = None,
) -> Path:
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt

    out.parent.mkdir(parents=True, exist_ok=True)
    both = np.concatenate(
        [src_field[np.isfinite(src_field)], dst_field[np.isfinite(dst_field)]]
    )
    if both.size == 0:
        vmin, vmax = 0.0, 1.0
    else:
        vmin, vmax = float(np.percentile(both, 2)), float(np.percentile(both, 98))

    proj = ccrs.PlateCarree()
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(14.5, 4.6),
        subplot_kw={"projection": proj},
        constrained_layout=True,
    )

    ax = axes[0]
    if extent:
        ax.set_extent(extent, crs=proj)
    else:
        ax.set_global()
    _basemap(ax)
    m0 = _pcolormesh(
        ax,
        src_lon,
        src_lat,
        src_field,
        cmap="turbo",
        vmin=vmin,
        vmax=vmax,
        transform=proj,
    )
    ax.set_title(f"ECMWF GRIB\n{_finite_stats(src_field)}", fontsize=9)

    ax = axes[1]
    if extent:
        ax.set_extent(extent, crs=proj)
    else:
        ax.set_global()
    _basemap(ax)
    m1 = _pcolormesh(
        ax,
        dst_lon,
        dst_lat,
        dst_field,
        cmap="turbo",
        vmin=vmin,
        vmax=vmax,
        transform=proj,
    )
    ax.set_title(f"aether → G0 ETA grid\n{_finite_stats(dst_field)}", fontsize=9)

    ax = axes[2]
    if extent:
        ax.set_extent(extent, crs=proj)
    else:
        ax.set_global()
    _basemap(ax)
    cov = np.isfinite(dst_field).astype(np.float32)
    m2 = _pcolormesh(
        ax,
        dst_lon,
        dst_lat,
        cov,
        cmap="gray_r",
        vmin=0,
        vmax=1,
        transform=proj,
    )
    ax.set_title(
        f"finite mask on G0\n(coverage={100 * cov.mean():.1f}%)",
        fontsize=9,
    )

    fig.colorbar(m1, ax=axes[:2], fraction=0.046, pad=0.02, label="T (K)")
    fig.colorbar(m2, ax=axes[2], fraction=0.046, pad=0.02, label="finite")
    fig.suptitle(title, fontsize=11)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"[write] {out}")
    return out


def plot_single(
    *,
    lon: np.ndarray,
    lat: np.ndarray,
    field: np.ndarray,
    title: str,
    out: Path,
    extent: Optional[list[float]] = None,
    cmap: str = "turbo",
) -> Path:
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt

    out.parent.mkdir(parents=True, exist_ok=True)
    finite = field[np.isfinite(field)]
    if finite.size:
        vmin, vmax = float(np.percentile(finite, 2)), float(np.percentile(finite, 98))
    else:
        vmin, vmax = 0.0, 1.0

    proj = ccrs.PlateCarree()
    fig, ax = plt.subplots(1, 1, figsize=(9.5, 5.2), subplot_kw={"projection": proj})
    if extent:
        ax.set_extent(extent, crs=proj)
    else:
        ax.set_global()
    _basemap(ax)
    m = _pcolormesh(
        ax, lon, lat, field, cmap=cmap, vmin=vmin, vmax=vmax, transform=proj
    )
    ax.set_title(f"{title}\n{_finite_stats(field)}", fontsize=10)
    fig.colorbar(m, ax=ax, fraction=0.035, pad=0.02, label="T (K)")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"[write] {out}")
    return out


def remap_level(
    grib_ds: xr.Dataset,
    *,
    hybrid_index: int,
    dst_grid,
    weights: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from aether import Regridder

    src_grid = _src_grid(grib_ds)
    da = grib_ds["t"].isel(hybrid=hybrid_index)
    hyb = float(grib_ds["hybrid"].values[hybrid_index])
    rg = Regridder(
        src_grid,
        dst_grid,
        method="linear",
        filename=weights,
        reuse_weights=weights.is_file(),
        extrap="undef",
        input_dims=("latitude", "longitude"),
        apply_dtype="float32",
    )
    t0 = time.perf_counter()
    out = rg(da)
    _timer(f"remap hyb={hyb:g}", t0)

    src_lon, src_lat = np.meshgrid(
        np.asarray(grib_ds["longitude"].values, dtype=np.float64),
        np.asarray(grib_ds["latitude"].values, dtype=np.float64),
    )
    src_field = np.asarray(da.values, dtype=np.float32)
    dst_field = np.asarray(out.values, dtype=np.float32)
    # Regridder typically returns (y, x)
    while dst_field.ndim > 2 and dst_field.shape[0] == 1:
        dst_field = dst_field[0]
    return src_lon, src_lat, src_field, dst_field, np.asarray([hyb])


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grib", default=DEFAULT_GRIB)
    p.add_argument("--eta-ref", default=DEFAULT_ETA)
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument("--fst", type=Path, default=Path("out/ecmwf_tt_eta_smoke.std"))
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument(
        "--copy-docs",
        action="store_true",
        help=f"Copy PNGs into {DOCS_ASSETS}",
    )
    args = p.parse_args(argv)

    from aether.fst_io import grids_from_fst

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    grib = _open_grib_t(args.grib)
    _timer("open_grib", t0)
    n_hyb = int(grib.sizes["hybrid"])
    # Level 1 = model top; last = near surface for ECMWF hybrid.
    picks = {
        "model_top": 0,
        "mid": n_hyb // 2,
        "near_surface": n_hyb - 1,
    }

    dst_grid = grids_from_fst(args.eta_ref)[0]
    dst_lon = np.asarray(dst_grid.lon, dtype=np.float64)
    dst_lat = np.asarray(dst_grid.lat, dtype=np.float64)

    # Zoom extents in PlateCarree degrees (lon in [-180, 180]).
    lon_min = float(np.min(_wrap_lon(np.asarray(grib.longitude.values))))
    lon_max = float(np.max(_wrap_lon(np.asarray(grib.longitude.values))))
    # Wrapped ECMWF feed spans the date line (≈−175 … −24); use Canada-centric crop.
    extent_src = [lon_min - 2, lon_max + 2, float(grib.latitude.min()) - 2, float(grib.latitude.max()) + 2]
    extent_canada = [-140.0, -40.0, 35.0, 85.0]

    written: list[Path] = []

    for label, idx in picks.items():
        src_lon, src_lat, src_f, dst_f, hyb = remap_level(
            grib,
            hybrid_index=idx,
            dst_grid=dst_grid,
            weights=args.weights,
        )
        hyb_v = float(hyb[0])
        title = (
            f"ECMWF T hybrid={hyb_v:g} (index {idx}/{n_hyb - 1}) → GDPS G0 ETA grid  "
            f"[aether linear + coastline]"
        )
        written.append(
            plot_triptych(
                src_lon=src_lon,
                src_lat=src_lat,
                src_field=src_f,
                dst_lon=dst_lon,
                dst_lat=dst_lat,
                dst_field=dst_f,
                title=title,
                out=out_dir / f"triptych_{label}_hyb{int(hyb_v):03d}.png",
                extent=extent_canada if label != "model_top" else extent_src,
            )
        )
        written.append(
            plot_single(
                lon=dst_lon,
                lat=dst_lat,
                field=dst_f,
                title=f"Remapped T on G0 ETA · hybrid={hyb_v:g} ({label})",
                out=out_dir / f"remapped_{label}_hyb{int(hyb_v):03d}.png",
                extent=extent_canada,
            )
        )

    # Existing Visint smoke FST (few sigma levels from model-top hybrids)
    if args.fst.is_file():
        from boreal.io import open_fst

        t0 = time.perf_counter()
        ds = open_fst([str(args.fst)], vars=["TT"], chunks=False)[0]
        _timer("open_fst", t0)
        name = "AirTemp" if "AirTemp" in ds else "TT"
        da = ds[name]
        # (time, vertical, rlat, rlon)
        if "time" in da.dims:
            da = da.isel(time=0)
        lon = np.asarray(ds["lon"].values, dtype=np.float64)
        lat = np.asarray(ds["lat"].values, dtype=np.float64)
        for iv in range(min(2, da.sizes.get("vertical", 1))):
            field = np.asarray(da.isel(vertical=iv).values, dtype=np.float32)
            sig = float(ds["vertical"].values[iv])
            written.append(
                plot_single(
                    lon=lon,
                    lat=lat,
                    field=field,
                    title=(
                        f"Visint smoke FST · sigma={sig:g} "
                        f"(from ECMWF model-top hybrids + ETA P0)"
                    ),
                    out=out_dir / f"visint_smoke_sigma_{iv:02d}.png",
                    extent=extent_canada,
                )
            )

    # Domain context: source footprint only
    src_lon, src_lat = np.meshgrid(
        np.asarray(grib.longitude.values, dtype=np.float64),
        np.asarray(grib.latitude.values, dtype=np.float64),
    )
    src_near = np.asarray(grib["t"].isel(hybrid=-1).values, dtype=np.float32)
    written.append(
        plot_single(
            lon=src_lon,
            lat=src_lat,
            field=src_near,
            title="ECMWF source footprint (near-surface hybrid) — regional NH feed",
            out=out_dir / "source_footprint_near_surface.png",
            extent=extent_src,
        )
    )

    index = out_dir / "index.md"
    lines = [
        "# ECMWF GRIB → ETA gallery",
        "",
        "Coastline overlays (cartopy 110m). Generated by "
        "`scripts/plot_ecmwf_grib_to_eta.py`.",
        "",
    ]
    for path in written:
        lines.append(f"- [{path.name}]({path.name})")
    index.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[write] {index}")

    if args.copy_docs:
        DOCS_ASSETS.mkdir(parents=True, exist_ok=True)
        for path in written:
            dest = DOCS_ASSETS / path.name
            shutil.copy2(path, dest)
            print(f"[copy] {dest}")
        shutil.copy2(index, DOCS_ASSETS / "index.md")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
