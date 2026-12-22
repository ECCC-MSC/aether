#!/usr/bin/env python3
"""Synthetic Z→L normalized_conservative mass-residual gallery panel.

Constant field ``f=1`` → remapped ones; third panel is ``|out-1|`` on covered
cells. No ops FST dependency.

Examples::

    pixi run -e dev gallery-conservative
    pixi run -e dev python scripts/conservative_gallery.py --out-dir out/regrid_gallery
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from aether import Regridder, grids
from aether.grid import Grid
from aether.viz import plot_regrid_triptych


def _warped_z(nlon: int = 48, nlat: int = 32) -> Grid:
    lon = np.linspace(-30.0, 30.0, nlon)
    lat = np.linspace(20.0, 50.0, nlat)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    lon2d = lon2d + 0.15 * np.sin(np.deg2rad(lat2d))
    lat2d = lat2d + 0.05 * np.cos(np.deg2rad(lon2d))
    return Grid(lon2d, lat2d, grtyp="Z")


def _plot_mass_residual_triptych(
    native: np.ndarray,
    remapped: np.ndarray,
    residual: np.ndarray,
    *,
    src: Grid,
    dst: Grid,
    out: Path,
    timings: dict,
    residual_max: float,
) -> Path:
    """Native | remapped | |out−1| (residual uses diverging scale)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature

        use_cartopy = True
    except ImportError:
        use_cartopy = False

    from aether.viz.basemap import (
        _add_geo_basemap,
        _geo_extent_for_grid,
        _map_crs_for_grid,
    )
    from aether.viz.geo_mesh import _pcolormesh_geo
    from aether.viz.plots import _fmt_seconds

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(14.5, 4.6),
        subplot_kw={"projection": ccrs.PlateCarree()} if use_cartopy else None,
    )
    data_crs = ccrs.PlateCarree() if use_cartopy else None
    proj_src = _map_crs_for_grid(src, ccrs) if use_cartopy else None
    proj_dst = _map_crs_for_grid(dst, ccrs) if use_cartopy else None

    finite = remapped[np.isfinite(remapped)]
    vmin = float(np.nanpercentile(finite, 2)) if finite.size else 0.0
    vmax = float(np.nanpercentile(finite, 98)) if finite.size else 1.0
    if vmin == vmax:
        vmin, vmax = 0.0, 1.0
    norm = Normalize(vmin=vmin, vmax=vmax)
    rmax = max(residual_max, 1e-16)
    rnorm = Normalize(vmin=0.0, vmax=rmax)

    panels = (
        (axes[0], native, src, proj_src, "viridis", norm, f"Native Z {src.nx}×{src.ny}"),
        (
            axes[1],
            remapped,
            dst,
            proj_dst,
            "viridis",
            norm,
            f"Remapped L {dst.nx}×{dst.ny}",
        ),
        (
            axes[2],
            residual,
            dst,
            proj_dst,
            "magma",
            rnorm,
            f"|out−1|  max={residual_max:.2e}",
        ),
    )
    for ax, field, grid, proj, cmap, nrm, headline in panels:
        if use_cartopy:
            ax.set_extent(_geo_extent_for_grid(grid), crs=ccrs.PlateCarree())
            _add_geo_basemap(ax, cfeature, coastline=True)
            if proj is not None:
                # keep PlateCarree axes; extent already set
                pass
        m = _pcolormesh_geo(
            ax,
            np.asarray(grid.lon),
            np.asarray(grid.lat),
            field,
            grid=grid,
            transform=data_crs,
            cmap=cmap,
            norm=nrm,
        )
        ax.set_title(headline, fontsize=10)
        fig.colorbar(m, ax=ax, fraction=0.046, pad=0.04)

    build_s = timings.get("build", 0.0)
    apply_s = timings.get("apply", 0.0)
    fig.suptitle(
        "normalized_conservative Z→L · f=1 mass residual  "
        f"(build {_fmt_seconds(build_s)} · apply {_fmt_seconds(apply_s)})",
        fontsize=11,
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def run(*, out_dir: Path, force: bool = True) -> dict:
    out_dir = Path(out_dir)
    panels = out_dir / "panels"
    panels.mkdir(parents=True, exist_ok=True)
    key = "conservative_z_to_l_mass"
    png = panels / f"{key}.png"
    png_std = panels / f"{key}_triptych.png"

    src = _warped_z()
    dst = grids.global_latlon(
        lon_min=-28.0,
        lon_max=28.0,
        lat_min=22.0,
        lat_max=48.0,
        dlon=2.0,
        dlat=2.0,
    )
    field = np.ones(src.shape, dtype=np.float64)

    t0 = time.perf_counter()
    rg = Regridder(src, dst, method="normalized_conservative", extrap="value")
    t_build = time.perf_counter() - t0
    t1 = time.perf_counter()
    out = rg(field)
    t_apply = time.perf_counter() - t1

    covered = np.isfinite(out)
    assert covered.mean() > 0.4, f"low coverage {covered.mean():.3f}"
    residual = np.full_like(out, np.nan)
    residual[covered] = np.abs(out[covered] - 1.0)
    rmax = float(np.nanmax(residual))
    assert rmax < 1e-6, f"mass residual too large: {rmax}"

    timings = {"build": t_build, "apply": t_apply}
    if force or not png.exists():
        _plot_mass_residual_triptych(
            field,
            out,
            residual,
            src=src,
            dst=dst,
            out=png,
            timings=timings,
            residual_max=rmax,
        )
    if force or not png_std.exists():
        plot_regrid_triptych(
            field,
            out,
            src_grid=src,
            dst_grid=dst,
            timings=timings,
            sources={
                "src": "synthetic warped Z",
                "dst": "regional L (normalized_conservative)",
            },
            extra={
                "var": "ones",
                "method": "normalized_conservative",
                "residual_max": f"{rmax:.2e}",
            },
            out=png_std,
            mesh_stride_src=4,
            mesh_stride_dst=2,
            title=f"conservative_z_to_l_mass  |out−1|_max={rmax:.2e}",
        )

    return {
        "key": key,
        "png": str(png),
        "png_triptych": str(png_std),
        "coverage": float(covered.mean()),
        "residual_max": rmax,
        "build_s": t_build,
        "apply_s": t_apply,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("out/regrid_gallery"),
    )
    p.add_argument("--force", action="store_true", default=True)
    args = p.parse_args(argv)
    result = run(out_dir=args.out_dir, force=args.force)
    print(
        f"{result['key']} -> {result['png']}  "
        f"coverage={result['coverage']:.3f}  residual_max={result['residual_max']:.2e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
