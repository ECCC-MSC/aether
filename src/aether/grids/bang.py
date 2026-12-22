"""! — Lambert conformal."""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np

from aether.gribtable import decode_lambert_ig_params
from aether.grid_attrs import lambert_attrs
from aether.grids.protocol import BaseGridHandler
from aether.registry import register
from aether.rpn_grids import (
    lambert_ll_to_xy_m,
    lambert_xy_m_to_ll,
    latlon_from_lambert,
    wrap_longitude,
)


@register("!")
class BangHandler(BaseGridHandler):
    grtyp = "!"
    _family = "Lambert conformal"

    def from_rpn(self, ni: int, nj: int, **kwargs: Any):
        from aether.grid import Grid

        ig1 = int(kwargs.get("ig1", 0))
        ig2 = int(kwargs.get("ig2", 0))
        ig3 = int(kwargs.get("ig3", 0))
        ig4 = int(kwargs.get("ig4", 0))
        latin1 = kwargs.get("latin1")
        latin2 = kwargs.get("latin2")
        yaxislon = kwargs.get("yaxislon")
        yaxislat = kwargs.get("yaxislat")
        xlat11 = kwargs.get("xlat11")
        xlon11 = kwargs.get("xlon11")
        dx_km = kwargs.get("dx_km")
        dy_km = kwargs.get("dy_km")
        missing = [
            n
            for n, v in (
                ("latin1", latin1),
                ("latin2", latin2),
                ("yaxislon", yaxislon),
                ("xlat11", xlat11),
                ("xlon11", xlon11),
                ("dx_km", dx_km),
                ("dy_km", dy_km),
            )
            if v is None
        ]
        if missing:
            decoded = decode_lambert_ig_params(ig1, ig2)
            # Explicit kwargs win; only fill gaps from gribtable.
            if latin1 is None:
                latin1 = decoded["latin1"]
            if latin2 is None:
                latin2 = decoded["latin2"]
            if yaxislon is None:
                yaxislon = decoded["yaxislon"]
            if yaxislat is None:
                yaxislat = decoded["yaxislat"]
            if xlat11 is None:
                xlat11 = decoded["xlat11"]
            if xlon11 is None:
                xlon11 = decoded["xlon11"]
            if dx_km is None:
                dx_km = decoded["dx_km"]
            if dy_km is None:
                dy_km = decoded["dy_km"]
        ya = yaxislat if yaxislat is not None else float(xlat11)
        attrs = lambert_attrs(
            ig1=ig1,
            ig2=ig2,
            ig3=ig3,
            ig4=ig4,
            ni=ni,
            nj=nj,
            latin1=float(latin1),
            latin2=float(latin2),
            yaxislon=float(yaxislon),
            yaxislat=ya,
            xlat11=float(xlat11),
            xlon11=float(xlon11),
            dx_km=float(dx_km),
            dy_km=float(dy_km),
        )
        lat2d, lon2d = latlon_from_lambert(
            ni,
            nj,
            latin1=float(latin1),
            latin2=float(latin2),
            yaxislon=float(yaxislon),
            xlat11=float(xlat11),
            xlon11=float(xlon11),
            dx_km=float(dx_km),
            dy_km=float(dy_km),
            yaxislat=ya,
        )
        return Grid(lon2d, lat2d, grtyp="!", attrs=dict(attrs))

    def ll_to_xy(self, grid, lon, lat) -> Tuple[np.ndarray, np.ndarray]:
        lon = wrap_longitude(np.asarray(lon, dtype=np.float64))
        lat = np.asarray(lat, dtype=np.float64)
        need = (
            "latin1",
            "latin2",
            "yaxislat",
            "yaxislon",
            "xlat11",
            "xlon11",
            "dx_km",
            "dy_km",
        )
        if all(k in grid.attrs for k in need):
            xm, ym = lambert_ll_to_xy_m(
                lat,
                lon,
                latin1=float(grid.attrs["latin1"]),
                latin2=float(grid.attrs["latin2"]),
                yaxislat=float(grid.attrs["yaxislat"]),
                yaxislon=float(grid.attrs["yaxislon"]),
            )
            x11, y11 = lambert_ll_to_xy_m(
                np.array([float(grid.attrs["xlat11"])]),
                np.array([float(grid.attrs["xlon11"])]),
                latin1=float(grid.attrs["latin1"]),
                latin2=float(grid.attrs["latin2"]),
                yaxislat=float(grid.attrs["yaxislat"]),
                yaxislon=float(grid.attrs["yaxislon"]),
            )
            dx = float(grid.attrs["dx_km"]) * 1000.0
            dy = float(grid.attrs["dy_km"]) * 1000.0
            return (xm - x11[0]) / dx, (ym - y11[0]) / dy
        return super().ll_to_xy(grid, lon, lat)

    def xy_to_ll(self, grid, x, y) -> Tuple[np.ndarray, np.ndarray]:
        need = (
            "latin1",
            "latin2",
            "yaxislat",
            "yaxislon",
            "xlat11",
            "xlon11",
            "dx_km",
            "dy_km",
        )
        if all(k in grid.attrs for k in need):
            x11, y11 = lambert_ll_to_xy_m(
                np.array([float(grid.attrs["xlat11"])]),
                np.array([float(grid.attrs["xlon11"])]),
                latin1=float(grid.attrs["latin1"]),
                latin2=float(grid.attrs["latin2"]),
                yaxislat=float(grid.attrs["yaxislat"]),
                yaxislon=float(grid.attrs["yaxislon"]),
            )
            dx = float(grid.attrs["dx_km"]) * 1000.0
            dy = float(grid.attrs["dy_km"]) * 1000.0
            xm = np.asarray(x, dtype=np.float64) * dx + x11[0]
            ym = np.asarray(y, dtype=np.float64) * dy + y11[0]
            lat, lon = lambert_xy_m_to_ll(
                xm,
                ym,
                latin1=float(grid.attrs["latin1"]),
                latin2=float(grid.attrs["latin2"]),
                yaxislat=float(grid.attrs["yaxislat"]),
                yaxislon=float(grid.attrs["yaxislon"]),
            )
            return wrap_longitude(lon), lat
        return super().xy_to_ll(grid, x, y)
