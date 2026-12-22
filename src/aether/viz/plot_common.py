"""Shared field / lon-lat helpers for viz plot entry points."""

from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np
import xarray as xr

from aether.grid import Grid


def _as_2d_field(field: Union[xr.DataArray, np.ndarray]) -> np.ndarray:
    data = np.asarray(
        field.values if isinstance(field, xr.DataArray) else field,
        dtype=np.float64,
    )
    while data.ndim > 2:
        data = data[0]
    return data


def _lonlat_from_field_or_grid(
    field: Optional[Union[xr.DataArray, np.ndarray]],
    grid: Optional[Grid],
    lon: Optional[np.ndarray] = None,
    lat: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    if lon is None and isinstance(field, xr.DataArray):
        if "lon" in field.coords:
            lon = np.asarray(field["lon"].values)
        elif "longitude" in field.coords:
            lon = np.asarray(field["longitude"].values)
    if lat is None and isinstance(field, xr.DataArray):
        if "lat" in field.coords:
            lat = np.asarray(field["lat"].values)
        elif "latitude" in field.coords:
            lat = np.asarray(field["latitude"].values)
    if (lon is None or lat is None) and grid is not None:
        lon, lat = grid.lon, grid.lat
    if lon is None or lat is None:
        raise ValueError("lon/lat required (coords, args, or grid)")
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    if lon.ndim == 1 and lat.ndim == 1:
        lon, lat = np.meshgrid(lon, lat, indexing="xy")
    return lon, lat


def _fmt_seconds(seconds: float) -> str:
    if seconds < 0.001:
        return f"{seconds * 1e6:.0f} µs"
    if seconds < 1.0:
        return f"{seconds * 1e3:.1f} ms"
    return f"{seconds:.2f} s"
