"""UV quiver triptych: source | apply_uv | scalar remap."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np

from aether.grid import Grid
from aether.viz.basemap import (
    _add_geo_basemap,
    _geo_extent_for_grid,
    _is_polar_stereo,
    _map_crs_for_grid,
)
from aether.viz.geo_mesh import _pcolormesh_geo
from aether.viz.plot_common import _as_2d_field


def _geo_en_from_grid_uv(
    grid: Grid, uu: np.ndarray, vv: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Grid-frame UU/VV → geographic east/north (``grid_uv_to_en`` / UV2UV)."""
    from aether.uv import grid_uv_to_en

    return grid_uv_to_en(grid, uu, vv)


def _quiver_subsample(
    lon: np.ndarray,
    lat: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    *,
    stride: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    s = max(int(stride), 1)
    return lon[::s, ::s], lat[::s, ::s], u[::s, ::s], v[::s, ::s]


def plot_uv_triptych(
    uu_src: np.ndarray,
    vv_src: np.ndarray,
    uu_uv: np.ndarray,
    vv_uv: np.ndarray,
    uu_scalar: np.ndarray,
    vv_scalar: np.ndarray,
    *,
    src_grid: Grid,
    dst_grid: Grid,
    out: Optional[Union[str, Path]] = None,
    title: Optional[str] = None,
    quiver_stride_src: int = 2,
    quiver_stride_dst: int = 2,
    coastline: bool = True,
    cmap: str = "turbo",
):
    """Triptych: source winds | ``apply_uv`` on dst | scalar UU/VV remap on dst.

    Quivers are **geographic** east/north. Source panel converts grid-frame UV
    via ``UV2WD``. The middle panel uses ``apply_uv`` outputs on an L/A/B/G
    destination (already geographic). The right panel plots naive scalar-remapped
    components as east/north — wrong on rotated grids, useful contrast.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.gridspec import GridSpec

    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature

        use_cartopy = True
    except ImportError:
        use_cartopy = False

    uu_s = _as_2d_field(uu_src)
    vv_s = _as_2d_field(vv_src)
    uu_m = _as_2d_field(uu_uv)
    vv_m = _as_2d_field(vv_uv)
    uu_x = _as_2d_field(uu_scalar)
    vv_x = _as_2d_field(vv_scalar)

    u_geo_s, v_geo_s = _geo_en_from_grid_uv(src_grid, uu_s, vv_s)
    # Dest assumed LABG / already geographic after InterpUV / scalar remap view.
    u_geo_m, v_geo_m = uu_m, vv_m
    u_geo_x, v_geo_x = uu_x, vv_x

    spd_s = np.hypot(u_geo_s, v_geo_s)
    spd_m = np.hypot(u_geo_m, v_geo_m)
    spd_x = np.hypot(u_geo_x, v_geo_x)
    finite = np.concatenate(
        [
            spd_s[np.isfinite(spd_s)].ravel(),
            spd_m[np.isfinite(spd_m)].ravel(),
            spd_x[np.isfinite(spd_x)].ravel(),
        ]
    )
    if finite.size:
        vmin = float(np.nanpercentile(finite, 2))
        vmax = float(np.nanpercentile(finite, 98))
        if vmin == vmax:
            vmin, vmax = float(np.nanmin(finite)), float(np.nanmax(finite) + 1e-6)
    else:
        vmin, vmax = 0.0, 1.0
    norm = Normalize(vmin=vmin, vmax=vmax)

    ref = float(np.nanpercentile(finite, 90)) if finite.size else 1.0
    # Matplotlib quiver ``scale``: larger → shorter arrows (data units / arrow length).
    quiver_scale = max(ref * 25.0, 50.0)

    fig = plt.figure(figsize=(15.0, 5.4))
    gs = GridSpec(
        1,
        4,
        figure=fig,
        width_ratios=[1.0, 1.0, 1.0, 0.04],
        wspace=0.12,
        left=0.04,
        right=0.96,
        top=0.88,
        bottom=0.08,
    )
    data_crs = ccrs.PlateCarree() if use_cartopy else None
    proj_src = _map_crs_for_grid(src_grid, ccrs) if use_cartopy else None
    proj_dst = _map_crs_for_grid(dst_grid, ccrs) if use_cartopy else None

    def _prep(ax, proj, grid: Grid) -> None:
        extent = _geo_extent_for_grid(grid)
        if use_cartopy:
            ax.set_extent(extent, crs=ccrs.PlateCarree())
            if _is_polar_stereo(grid):
                ax.set_aspect("equal")
            else:
                lon_span = extent[1] - extent[0]
                lat_span = extent[3] - extent[2]
                if lon_span > 1e-6:
                    ax.set_box_aspect(max(min(lat_span / lon_span, 1.2), 0.35))
            _add_geo_basemap(ax, cfeature, coastline=coastline)
        else:
            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
            ax.set_aspect("equal", adjustable="box")

    def _panel(
        ax,
        grid: Grid,
        lon: np.ndarray,
        lat: np.ndarray,
        u: np.ndarray,
        v: np.ndarray,
        spd: np.ndarray,
        *,
        stride: int,
        headline: str,
        subtitle: str,
    ):
        pcm = _pcolormesh_geo(
            ax,
            lon,
            lat,
            spd,
            grid=grid,
            transform=data_crs,
            cmap=cmap,
            norm=norm,
        )
        ql, qa, qu, qv = _quiver_subsample(lon, lat, u, v, stride=stride)
        mask = np.isfinite(ql) & np.isfinite(qa) & np.isfinite(qu) & np.isfinite(qv)
        # Drop near-zero so empty cells stay clean
        mask &= np.hypot(qu, qv) > 1e-6
        if np.any(mask):
            kw = dict(
                angles="uv",
                scale=quiver_scale,
                width=0.004,
                headwidth=3.5,
                headlength=4.0,
                headaxislength=3.5,
                pivot="tail",
                color="0.05",
                zorder=3,
            )
            if use_cartopy:
                ax.quiver(
                    np.asarray(ql)[mask],
                    np.asarray(qa)[mask],
                    np.asarray(qu)[mask],
                    np.asarray(qv)[mask],
                    transform=data_crs,
                    **kw,
                )
            else:
                ax.quiver(
                    np.asarray(ql)[mask],
                    np.asarray(qa)[mask],
                    np.asarray(qu)[mask],
                    np.asarray(qv)[mask],
                    **kw,
                )
        ax.set_title(f"{headline}\n{subtitle}", fontsize=10, pad=6)
        return pcm

    lon_s, lat_s = (
        np.asarray(src_grid.lon, dtype=np.float64),
        np.asarray(src_grid.lat, dtype=np.float64),
    )
    lon_d, lat_d = (
        np.asarray(dst_grid.lon, dtype=np.float64),
        np.asarray(dst_grid.lat, dtype=np.float64),
    )

    ax0 = (
        fig.add_subplot(gs[0, 0], projection=proj_src) if use_cartopy else fig.add_subplot(gs[0, 0])
    )
    if use_cartopy:
        _prep(ax0, proj_src, src_grid)
    else:
        _prep(ax0, None, src_grid)
    m0 = _panel(
        ax0,
        src_grid,
        lon_s,
        lat_s,
        u_geo_s,
        v_geo_s,
        spd_s,
        stride=quiver_stride_src,
        headline=f"Source  {src_grid.grtyp} {src_grid.nx}×{src_grid.ny}",
        subtitle="geographic EN from grid UV",
    )

    ax1 = (
        fig.add_subplot(gs[0, 1], projection=proj_dst) if use_cartopy else fig.add_subplot(gs[0, 1])
    )
    if use_cartopy:
        _prep(ax1, proj_dst, dst_grid)
    else:
        _prep(ax1, None, dst_grid)
    _panel(
        ax1,
        dst_grid,
        lon_d,
        lat_d,
        u_geo_m,
        v_geo_m,
        spd_m,
        stride=quiver_stride_dst,
        headline=f"apply_uv  {dst_grid.grtyp} {dst_grid.nx}×{dst_grid.ny}",
        subtitle="InterpUV / weightindex",
    )

    ax2 = (
        fig.add_subplot(gs[0, 2], projection=proj_dst) if use_cartopy else fig.add_subplot(gs[0, 2])
    )
    if use_cartopy:
        _prep(ax2, proj_dst, dst_grid)
    else:
        _prep(ax2, None, dst_grid)
    _panel(
        ax2,
        dst_grid,
        lon_d,
        lat_d,
        u_geo_x,
        v_geo_x,
        spd_x,
        stride=quiver_stride_dst,
        headline=f"scalar remap  {dst_grid.grtyp} {dst_grid.nx}×{dst_grid.ny}",
        subtitle="UU/VV as scalars (wrong on E)",
    )

    cax = fig.add_subplot(gs[0, 3])
    fig.colorbar(m0, cax=cax, label="speed")
    fig.suptitle(title or "UV regrid", fontsize=12, y=0.98)

    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
        plt.close(fig)
        return Path(out)
    return fig, None
