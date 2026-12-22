"""Basemap / CRS / Natural Earth helpers for aether viz."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from aether.constants import LON_SPAN_GLOBAL_DEG
from aether.grid import Grid

logger = logging.getLogger(__name__)

def _geo_extent_for_grid(grid: Grid, *, pad_frac: float = 0.08) -> list[float]:
    """Lon/lat extent for a panel; regional grids zoom, near-global stay global."""
    lon = np.asarray(grid.lon, dtype=np.float64)
    lat = np.asarray(grid.lat, dtype=np.float64)
    lon0 = float(np.nanmin(lon))
    lon1 = float(np.nanmax(lon))
    lat0 = float(np.nanmin(lat))
    lat1 = float(np.nanmax(lat))
    if not np.isfinite([lon0, lon1, lat0, lat1]).all():
        return [-180.0, 180.0, -90.0, 90.0]
    # Polar stereo spans all longitudes by construction — keep the lat band.
    if str(grid.grtyp).upper() in {"N", "S"}:
        pad_lat = max((lat1 - lat0) * pad_frac, 1.0)
        if str(grid.grtyp).upper() == "N":
            return [-180.0, 180.0, max(lat0 - pad_lat, 0.0), min(lat1 + pad_lat, 90.0)]
        return [-180.0, 180.0, max(lat0 - pad_lat, -90.0), min(lat1 + pad_lat, 0.0)]
    dlon = lon1 - lon0
    dlat = lat1 - lat0
    if dlon > LON_SPAN_GLOBAL_DEG and dlat > 160.0:
        return [-180.0, 180.0, -90.0, 90.0]
    if dlon > 150.0 and dlat > 80.0:
        return [-180.0, 180.0, -90.0, 90.0]
    pad_lon = max(dlon * pad_frac, 1.0)
    pad_lat = max(dlat * pad_frac, 1.0)
    return [
        max(lon0 - pad_lon, -180.0),
        min(lon1 + pad_lon, 180.0),
        max(lat0 - pad_lat, -90.0),
        min(lat1 + pad_lat, 90.0),
    ]


def _is_polar_stereo(grid: Optional[Grid]) -> bool:
    return grid is not None and str(grid.grtyp).upper() in {"N", "S"}


def _lon_has_wrap_jumps(lon: np.ndarray, *, thresh: float = 90.0) -> bool:
    lon = np.asarray(lon, dtype=np.float64)
    if lon.ndim != 2 or lon.shape[1] < 2:
        return False
    return bool(np.any(np.abs(np.diff(lon, axis=1)) > thresh))


def _map_crs_for_grid(grid: Grid, ccrs):
    """Cartopy CRS for a panel: polar stereo for N/S, else PlateCarree."""
    g = str(grid.grtyp).upper()
    if g == "N":
        return ccrs.NorthPolarStereo()
    if g == "S":
        return ccrs.SouthPolarStereo()
    return ccrs.PlateCarree()


def _ll_to_axes_xy(ax, lon: np.ndarray, lat: np.ndarray, data_crs):
    """Project lon/lat into ``ax.projection`` so pcolormesh keeps mesh topology.

    Geographic pcolormesh on polar stereo shreds cells that cross ±180°; the same
    neighbors are adjacent in the stereo plane. The geographic pole has undefined
    lon — pin it to 0° before transforming.
    """
    lon = np.asarray(lon, dtype=np.float64).copy()
    lat = np.asarray(lat, dtype=np.float64).copy()
    if data_crs is None or not hasattr(ax, "projection"):
        return lon, lat
    pole = np.abs(lat) >= 90.0 - 1e-6
    if np.any(pole):
        lon[pole] = 0.0
        lat[pole] = np.sign(lat[pole]) * 90.0
    shape = lon.shape
    pts = ax.projection.transform_points(data_crs, lon.ravel(), lat.ravel())
    x = pts[:, 0].reshape(shape)
    y = pts[:, 1].reshape(shape)
    # Last-resort fill if a CRS still yields NaN at the pole.
    bad = ~np.isfinite(x) | ~np.isfinite(y)
    if np.any(bad):
        x = np.where(bad, 0.0, x)
        y = np.where(bad, 0.0, y)
    return x, y


def _add_geo_basemap(ax, cfeature, *, coastline: bool = True) -> None:
    """Land/ocean underlay so masked NaNs read as land, not remapping holes."""
    ax.add_feature(cfeature.OCEAN, facecolor="#d9e6f2", edgecolor="none", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="#e8e4dc", edgecolor="none", zorder=1)
    if coastline:
        ax.coastlines(linewidth=0.6, zorder=4)
        ax.add_feature(cfeature.BORDERS, linewidth=0.25, zorder=4)


