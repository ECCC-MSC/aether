"""Yin-Yang (U-grid) native panel helpers."""

from __future__ import annotations

import logging
from typing import Optional, Sequence, Tuple

import numpy as np

from aether.grid import Grid

logger = logging.getLogger(__name__)

def _u_yin_ny(grid: Optional[Grid]) -> Optional[int]:
    if grid is None or str(grid.grtyp).upper() != "U":
        return None
    yin_ny = grid.attrs.get("yin_ny")
    if yin_ny is None:
        return None
    yin_ny = int(yin_ny)
    if yin_ny <= 0 or yin_ny >= grid.ny:
        return None
    return yin_ny


def _u_has_native_poles(grid: Optional[Grid]) -> bool:
    return (
        _u_yin_ny(grid) is not None
        and grid is not None
        and "yin_pole" in grid.attrs
        and "yang_pole" in grid.attrs
    )


def _unwrap_to_center(x: np.ndarray, center: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x - 360.0 * np.round((x - float(center)) / 360.0)


def _cum_unwrap(x: np.ndarray) -> np.ndarray:
    out = np.asarray(x, dtype=np.float64).copy()
    for i in range(1, out.size):
        d = out[i] - out[i - 1]
        if d > 180.0:
            out[i:] -= 360.0
        elif d < -180.0:
            out[i:] += 360.0
    return out


def _u_panel_continuous_rotated(
    lon: np.ndarray,
    lat: np.ndarray,
    pole: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Centered continuous ``(rlon, rlat, center)`` for one U panel."""
    from aether.rpn_grids import geographic_to_rotated_egrid

    xlat1, xlon1, xlat2, xlon2 = (float(v) for v in pole)
    rlat, rlon = geographic_to_rotated_egrid(xlat1, xlon1, xlat2, xlon2, lat, lon)
    rlon_c = np.empty_like(rlon, dtype=np.float64)
    for j in range(rlon.shape[0]):
        row = _cum_unwrap(rlon[j, :])
        if j > 0:
            row = row + 360.0 * np.round((rlon_c[j - 1, 0] - row[0]) / 360.0)
        rlon_c[j, :] = row
    center = 0.5 * (float(np.nanmin(rlon_c)) + float(np.nanmax(rlon_c)))
    return rlon_c - center, np.asarray(rlat, dtype=np.float64), center


def _plot_rotated_land_coast(ax, geo_to_rot, *, xlim, ylim) -> None:
    """Land fill + coastlines in continuous rotated lon/lat (plain Matplotlib axes)."""
    try:
        import cartopy.io.shapereader as shpreader
        from matplotlib.collections import PatchCollection
        from matplotlib.patches import Polygon as MplPolygon
    except ImportError:
        return

    x0, x1 = xlim
    y0, y1 = ylim
    pad_x = 0.2 * (x1 - x0)
    pad_y = 0.2 * (y1 - y0)
    x0p, x1p = x0 - pad_x, x1 + pad_x
    y0p, y1p = y0 - pad_y, y1 + pad_y

    def _parts(geom):
        if geom is None or geom.is_empty:
            return
        if geom.geom_type == "Polygon":
            yield geom
        elif geom.geom_type == "MultiPolygon":
            yield from geom.geoms

    patches = []
    try:
        land_path = shpreader.natural_earth(
            resolution="110m", category="physical", name="land"
        )
        for geom in shpreader.Reader(land_path).geometries():
            for poly in _parts(geom):
                coords = np.asarray(poly.exterior.coords, dtype=np.float64)
                if coords.shape[0] < 3:
                    continue
                rlon, rlat = geo_to_rot(coords[:, 0], coords[:, 1])
                rlon = _unwrap_to_center(rlon, 0.0)
                if np.nanmax(np.abs(np.diff(rlon))) > 60.0:
                    rlon = _unwrap_to_center(_cum_unwrap(rlon), 0.0)
                if (
                    float(np.nanmax(rlon)) < x0p
                    or float(np.nanmin(rlon)) > x1p
                    or float(np.nanmax(rlat)) < y0p
                    or float(np.nanmin(rlat)) > y1p
                ):
                    continue
                patches.append(MplPolygon(np.column_stack([rlon, rlat]), closed=True))
    except (OSError, ValueError, ImportError) as exc:
        logger.debug("rotated land basemap unavailable: %s", exc)
        return
    if patches:
        ax.add_collection(
            PatchCollection(
                patches,
                facecolor="#e8e4dc",
                edgecolor="none",
                zorder=0,
            )
        )
    try:
        coast_path = shpreader.natural_earth(
            resolution="110m", category="physical", name="coastline"
        )
        for geom in shpreader.Reader(coast_path).geometries():
            lines = [geom] if geom.geom_type == "LineString" else list(getattr(geom, "geoms", []))
            for line in lines:
                coords = np.asarray(line.coords, dtype=np.float64)
                if coords.shape[0] < 2:
                    continue
                rlon, rlat = geo_to_rot(coords[:, 0], coords[:, 1])
                rlon = _unwrap_to_center(rlon, 0.0)
                # split on large rlon jumps
                cuts = np.where(np.abs(np.diff(rlon)) > 60.0)[0] + 1
                idxs = np.concatenate([[0], cuts, [rlon.size]])
                for a, b in zip(idxs[:-1], idxs[1:]):
                    if b - a < 2:
                        continue
                    ax.plot(
                        rlon[a:b],
                        rlat[a:b],
                        color="0.25",
                        linewidth=0.35,
                        zorder=3,
                    )
    except (OSError, ValueError, ImportError) as exc:
        logger.debug("rotated coastline basemap unavailable: %s", exc)


def _plot_u_native_panel(
    ax,
    lon: np.ndarray,
    lat: np.ndarray,
    data: Optional[np.ndarray],
    pole: Sequence[float],
    *,
    which: str,
    cmap: str,
    norm,
    draw_data: bool = True,
) -> object:
    """One yin/yang panel in native rotated coordinates (SPI panel view)."""
    from aether.rpn_grids import geographic_to_rotated_egrid

    rlon, rlat, center = _u_panel_continuous_rotated(lon, lat, pole)
    ax.set_facecolor("#d9e6f2")
    xmin, xmax = float(np.nanmin(rlon)), float(np.nanmax(rlon))
    ymin, ymax = float(np.nanmin(rlat)), float(np.nanmax(rlat))
    dx, dy = max(xmax - xmin, 1e-6), max(ymax - ymin, 1e-6)
    xlim = (xmin - 0.08 * dx, xmax + 0.08 * dx)
    ylim = (ymin - 0.08 * dy, ymax + 0.08 * dy)

    xlat1, xlon1, xlat2, xlon2 = (float(v) for v in pole)

    def _geo_to_rot(glo: np.ndarray, gla: np.ndarray):
        rr_lat, rr_lon = geographic_to_rotated_egrid(
            xlat1, xlon1, xlat2, xlon2, gla, glo
        )
        return _unwrap_to_center(rr_lon, center) - center, np.asarray(
            rr_lat, dtype=np.float64
        )

    _plot_rotated_land_coast(ax, _geo_to_rot, xlim=xlim, ylim=ylim)
    pcm = None
    if draw_data and data is not None:
        pcm = ax.pcolormesh(
            rlon,
            rlat,
            np.ma.masked_invalid(data),
            shading="auto",
            cmap=cmap,
            norm=norm,
            zorder=2,
        )
    else:
        # Target-only: light mesh in native frame
        step_j = max(lon.shape[0] // 12, 1)
        step_i = max(lon.shape[1] // 12, 1)
        for j in range(0, rlon.shape[0], step_j):
            ax.plot(rlon[j, :], rlat[j, :], color="crimson", linewidth=0.35, alpha=0.7, zorder=2)
        for i in range(0, rlon.shape[1], step_i):
            ax.plot(rlon[:, i], rlat[:, i], color="crimson", linewidth=0.35, alpha=0.7, zorder=2)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("auto")
    ax.tick_params(labelsize=6)
    ax.set_xlabel(f"{which} rlon", fontsize=6)
    ax.set_ylabel(f"{which} rlat", fontsize=6)
    return pcm


def _draw_u_native_dual(
    fig,
    subplot_spec,
    grid: Grid,
    data: Optional[np.ndarray],
    *,
    cmap: str,
    norm,
    headline: str,
    subtitle: str,
    draw_data: bool = True,
):
    """yin|yang side-by-side in native rotated coords under one panel title."""
    yin_ny = int(grid.attrs["yin_ny"])
    yin_pole = grid.attrs["yin_pole"]
    yang_pole = grid.attrs["yang_pole"]
    inner = subplot_spec.subgridspec(1, 2, wspace=0.18)
    ax_yin = fig.add_subplot(inner[0, 0])
    ax_yang = fig.add_subplot(inner[0, 1])
    data_yin = None if data is None else data[:yin_ny, :]
    data_yang = None if data is None else data[yin_ny:, :]
    pcm = _plot_u_native_panel(
        ax_yin,
        grid.lon[:yin_ny, :],
        grid.lat[:yin_ny, :],
        data_yin,
        yin_pole,
        which="yin",
        cmap=cmap,
        norm=norm,
        draw_data=draw_data,
    )
    pcm2 = _plot_u_native_panel(
        ax_yang,
        grid.lon[yin_ny:, :],
        grid.lat[yin_ny:, :],
        data_yang,
        yang_pole,
        which="yang",
        cmap=cmap,
        norm=norm,
        draw_data=draw_data,
    )
    # Title spans both axes via the left axis figure text relative to the pair
    ax_yin.set_title(f"{headline}\n{subtitle}", fontsize=10, pad=6, loc="left")
    return pcm or pcm2, (ax_yin, ax_yang)


def _iter_u_panels(
    lon: np.ndarray,
    lat: np.ndarray,
    data: Optional[np.ndarray],
    yin_ny: int,
):
    """Yield ``(lon, lat, data)`` for yin then yang without stitching across the gap.

    Do **not** column-sort U panels: yin/yang lon/lat are curvilinear, so sorting by
    the mid-row longitude shears other rows and paints horizontal stripes.
    """
    panels = [
        (lon[:yin_ny, :], lat[:yin_ny, :], None if data is None else data[:yin_ny, :]),
        (lon[yin_ny:, :], lat[yin_ny:, :], None if data is None else data[yin_ny:, :]),
    ]
    for plon, plat, pdata in panels:
        yield plon, plat, pdata


