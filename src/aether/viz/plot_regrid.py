"""Single-panel regrid field plot."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np
import xarray as xr

from aether.grid import Grid
from aether.viz.basemap import (
    _add_geo_basemap,
    _geo_extent_for_grid,
    _is_polar_stereo,
    _lon_has_wrap_jumps,
    _map_crs_for_grid,
)
from aether.viz.geo_mesh import _draw_mesh, _sort_lon_columns
from aether.viz.plot_common import _as_2d_field, _lonlat_from_field_or_grid


def plot_regrid(
    field: Union[xr.DataArray, np.ndarray],
    *,
    lon: Optional[np.ndarray] = None,
    lat: Optional[np.ndarray] = None,
    src_grid: Optional[Grid] = None,
    dst_grid: Optional[Grid] = None,
    title: str = "aether regrid",
    out: Optional[Union[str, Path]] = None,
    mesh_stride: int = 8,
    coastline: bool = True,
):
    """Plot a regridded field with optional source/dest mesh overlays."""
    import matplotlib.pyplot as plt

    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature

        use_cartopy = True
    except ImportError:
        use_cartopy = False

    data = _as_2d_field(field)
    lon, lat = _lonlat_from_field_or_grid(field, dst_grid, lon, lat)
    if not (_is_polar_stereo(dst_grid) or _lon_has_wrap_jumps(lon)):
        lon, lat, data = _sort_lon_columns(lon, lat, data)

    if use_cartopy:
        if dst_grid is not None:
            proj = _map_crs_for_grid(dst_grid, ccrs)
        elif src_grid is not None:
            proj = _map_crs_for_grid(src_grid, ccrs)
        else:
            proj = ccrs.PlateCarree()
        fig = plt.figure(figsize=(12, 5), layout="constrained")
        ax = fig.add_subplot(1, 1, 1, projection=proj)
        if dst_grid is not None:
            extent = _geo_extent_for_grid(dst_grid)
            ax.set_extent(extent, crs=ccrs.PlateCarree())
            if _is_polar_stereo(dst_grid):
                ax.set_aspect("equal")
        else:
            ax.set_global()
        if coastline:
            _add_geo_basemap(ax, cfeature, coastline=True)
        mesh = ax.pcolormesh(
            lon,
            lat,
            np.ma.masked_invalid(data),
            transform=ccrs.PlateCarree(),
            shading="nearest",
            cmap="viridis",
        )
        fig.colorbar(mesh, ax=ax, orientation="vertical", pad=0.02, fraction=0.025)
        if src_grid is not None:
            _draw_mesh(ax, src_grid, stride=mesh_stride, color="red", transform=ccrs.PlateCarree())
        if dst_grid is not None:
            _draw_mesh(
                ax,
                dst_grid,
                stride=max(mesh_stride * 2, 16),
                color="cyan",
                transform=ccrs.PlateCarree(),
            )
    else:
        fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
        mesh = ax.pcolormesh(lon, lat, data, shading="nearest", cmap="viridis")
        fig.colorbar(mesh, ax=ax, orientation="vertical", pad=0.02, fraction=0.025)
        ax.set_xlabel("lon")
        ax.set_ylabel("lat")
        if src_grid is not None:
            _draw_mesh(ax, src_grid, stride=mesh_stride, color="red")
        if dst_grid is not None:
            _draw_mesh(ax, dst_grid, stride=max(mesh_stride * 2, 16), color="cyan")

    ax.set_title(title)
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight", pad_inches=0.15)
        plt.close(fig)
        return Path(out)
    return fig, ax
