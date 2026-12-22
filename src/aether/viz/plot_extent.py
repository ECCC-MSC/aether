"""Grid mesh / extent plot on coastlines."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

from aether.grid import Grid
from aether.viz.basemap import (
    _add_geo_basemap,
    _geo_extent_for_grid,
    _is_polar_stereo,
    _map_crs_for_grid,
)
from aether.viz.geo_mesh import _draw_mesh


def plot_grid_extent(
    grid: Grid,
    *,
    title: Optional[str] = None,
    out: Optional[Union[str, Path]] = None,
    mesh_stride: int = 4,
):
    """Plot only the mesh / extent of a grid on coastlines."""
    import matplotlib.pyplot as plt

    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature

        fig = plt.figure(figsize=(10, 4.5), layout="constrained")
        proj = _map_crs_for_grid(grid, ccrs)
        ax = fig.add_subplot(1, 1, 1, projection=proj)
        ax.set_extent(_geo_extent_for_grid(grid), crs=ccrs.PlateCarree())
        if _is_polar_stereo(grid):
            ax.set_aspect("equal")
        _add_geo_basemap(ax, cfeature, coastline=True)
        _draw_mesh(ax, grid, stride=mesh_stride, color="crimson", transform=ccrs.PlateCarree())
    except ImportError:
        fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
        _draw_mesh(ax, grid, stride=mesh_stride, color="crimson")
        ax.set_xlabel("lon")
        ax.set_ylabel("lat")
    ax.set_title(title or f"grid {grid.grtyp} {grid.nx}x{grid.ny}")
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight", pad_inches=0.12)
        plt.close(fig)
        return Path(out)
    return fig, ax
