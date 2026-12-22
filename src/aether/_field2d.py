"""Shared 2-D field + Grid helpers for transect, isolines, extrema."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import xarray as xr

from aether.errors import GridError
from aether.grid import Grid

XY_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("rlon", "rlat"),
    ("x", "y"),
    ("lon", "lat"),
)
EARTH_RADIUS_M = 6.371e6
FST_FILL_ABS = 1.0e30


def grtyp(da: xr.DataArray) -> str:
    raw = da.attrs.get("grtyp")
    if raw is None:
        raw = da.encoding.get("grtyp")
    if raw is None:
        return ""
    return str(raw).strip().upper()


def horizontal_dims(
    da: xr.DataArray,
    x_dim: Optional[str] = None,
    y_dim: Optional[str] = None,
) -> Tuple[str, str]:
    if x_dim is not None and y_dim is not None:
        if x_dim not in da.dims or y_dim not in da.dims:
            raise GridError(
                "horizontal dims missing",
                shape=tuple(da.dims),
            )
        return str(x_dim), str(y_dim)
    dims = set(da.dims)
    for xd, yd in XY_PAIRS:
        if xd in dims and yd in dims:
            return xd if x_dim is None else str(x_dim), yd if y_dim is None else str(
                y_dim
            )
    raise GridError(
        "need horizontal dims rlon/rlat, x/y, or lon/lat",
        shape=tuple(da.dims),
    )


def grid_from_field(da: xr.DataArray) -> Grid:
    name = da.name if isinstance(da.name, str) and da.name else "__field__"
    obj = da.to_dataset(name=name)
    obj.attrs = {**dict(da.attrs), **dict(obj.attrs)}
    if "grtyp" not in obj.attrs:
        obj.attrs["grtyp"] = grtyp(da) or "L"
    return Grid.from_dataset(obj)


def finite_mask(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values)
    return np.isfinite(arr) & (np.abs(arr) < FST_FILL_ABS)


def field_yx(
    da: xr.DataArray,
    x_dim: str,
    y_dim: str,
) -> np.ndarray:
    """Return a C-contiguous ``(ny, nx)`` float64 array; extra dims are an error."""
    squeezed = da.squeeze(drop=True)
    extra = [d for d in squeezed.dims if d not in (x_dim, y_dim)]
    if extra or x_dim not in squeezed.dims or y_dim not in squeezed.dims:
        raise GridError(
            "expected a 2-D field (caller must squeeze extra dims)",
            shape=tuple(squeezed.dims),
        )
    return np.ascontiguousarray(
        squeezed.transpose(y_dim, x_dim).values, dtype=np.float64
    )


def lonlat_to_xyz(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    lon_r = np.deg2rad(np.asarray(lon, dtype=np.float64))
    lat_r = np.deg2rad(np.asarray(lat, dtype=np.float64))
    cl = np.cos(lat_r)
    return np.stack((cl * np.cos(lon_r), cl * np.sin(lon_r), np.sin(lat_r)), axis=-1)


def haversine_m(
    lon0: np.ndarray,
    lat0: np.ndarray,
    lon1: np.ndarray,
    lat1: np.ndarray,
    *,
    radius_m: float = EARTH_RADIUS_M,
) -> np.ndarray:
    a = lonlat_to_xyz(lon0, lat0)
    b = lonlat_to_xyz(lon1, lat1)
    if a.ndim == 1:
        a = a.reshape(1, 3)
        b = b.reshape(1, 3)
    an = np.linalg.norm(a, axis=-1, keepdims=True)
    bn = np.linalg.norm(b, axis=-1, keepdims=True)
    a = a / np.maximum(an, 1e-15)
    b = b / np.maximum(bn, 1e-15)
    dot = np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)
    return np.arccos(dot) * float(radius_m)
