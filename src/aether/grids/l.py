"""L — regular lat-lon."""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np

from aether.constants import LON_SPAN_GLOBAL_DEG
from aether.grids._common import monotonic_lon_axis, rectilinear_ll_to_xy, sample_axis_1d
from aether.grids.protocol import BaseGridHandler
from aether.registry import register
from aether.rpn_grids import wrap_longitude


@register("L")
class LHandler(BaseGridHandler):
    grtyp = "L"
    _family = "lat-lon"

    def from_rpn(self, ni: int, nj: int, **kwargs: Any):
        from aether.grid import Grid

        ig1 = int(kwargs.get("ig1", 0))
        ig2 = int(kwargs.get("ig2", 0))
        ig3 = int(kwargs.get("ig3", 0))
        ig4 = int(kwargs.get("ig4", 0))
        attrs = {"ig1": ig1, "ig2": ig2, "ig3": ig3, "ig4": ig4, "ni": ni, "nj": nj}

        ax = kwargs.get("ax")
        ay = kwargs.get("ay")
        if ax is not None and ay is not None:
            # Tip-tac >>/^^ payloads (SUBSEASON GEPS*: grtyp=L with geographic
            # axes in the record body; igs are not analytic-L encodes).
            ax_a = np.asarray(ax, dtype=np.float64)
            ay_a = np.asarray(ay, dtype=np.float64)
            if ax_a.ndim == 2 and 1 in ax_a.shape:
                ax_a = ax_a.reshape(-1)
            if ay_a.ndim == 2 and 1 in ay_a.shape:
                ay_a = ay_a.reshape(-1)
            if ax_a.ndim == 1 and ay_a.ndim == 1:
                x_axis = monotonic_lon_axis(ax_a)
                y_axis = ay_a.reshape(-1)
                lon2d, lat2d = np.meshgrid(x_axis, y_axis, indexing="xy")
                if float(np.nanmin(x_axis)) < 0.0:
                    lon2d = wrap_longitude(lon2d)
                return Grid(lon2d, lat2d, grtyp="L", attrs=attrs, x_axis=x_axis, y_axis=y_axis)
            lon2d = wrap_longitude(ax_a)
            lat2d = ay_a
            if lon2d.shape != lat2d.shape and lon2d.T.shape == lat2d.shape:
                lon2d = lon2d.T
            return Grid(lon2d, lat2d, grtyp="L", attrs=attrs)

        lon0 = float(kwargs.get("lon0", -180.0))
        lat0 = float(kwargs.get("lat0", -90.0))
        dlon = float(kwargs.get("dlon", 0.25))
        dlat = float(kwargs.get("dlat", 0.25))
        lon1d = lon0 + dlon * np.arange(ni, dtype=np.float64)
        lat1d = lat0 + dlat * np.arange(nj, dtype=np.float64)
        # g1_l / shared L1: lon0 >= 0 is a 0–360 axis. Do not rewrite 270 to -90.
        if lon0 >= 0.0:
            attrs["lon_convention"] = "0_360"
            lon2d, lat2d = np.meshgrid(lon1d, lat1d, indexing="xy")
        else:
            lon2d, lat2d = np.meshgrid(wrap_longitude(lon1d), lat1d, indexing="xy")
        return Grid(lon2d, lat2d, grtyp="L", attrs=attrs, x_axis=lon1d, y_axis=lat1d)

    def lon_periodic(self, grid) -> bool:
        if super().lon_periodic(grid):
            return True
        lon = np.asarray(grid.lon, dtype=np.float64)
        span = float(np.nanmax(lon) - np.nanmin(lon))
        return span > LON_SPAN_GLOBAL_DEG

    def xy_to_ll(self, grid, x, y) -> Tuple[np.ndarray, np.ndarray]:
        x_a = np.asarray(x, dtype=np.float64)
        y_a = np.asarray(y, dtype=np.float64)
        if grid.x_axis is not None and grid.y_axis is not None:
            lon = sample_axis_1d(grid.x_axis, x_a)
            lat = sample_axis_1d(grid.y_axis, y_a)
        else:
            lon, lat = super().xy_to_ll(grid, x, y)
        # g1_l: a 0–360 axis stays 270. pm180 still wraps.
        if str(grid.attrs.get("lon_convention", "")).replace("-", "_") == "0_360":
            return lon, lat
        return wrap_longitude(lon), lat

    def ll_to_xy(self, grid, lon, lat) -> Tuple[np.ndarray, np.ndarray]:
        lon = wrap_longitude(np.asarray(lon, dtype=np.float64))
        lat = np.asarray(lat, dtype=np.float64)
        if grid.x_axis is not None and grid.y_axis is not None:
            span = float(np.nanmax(grid.x_axis) - np.nanmin(grid.x_axis))
            return rectilinear_ll_to_xy(
                lon,
                lat,
                grid.x_axis,
                grid.y_axis,
                periodic=span > LON_SPAN_GLOBAL_DEG,
            )
        return super().ll_to_xy(grid, lon, lat)
