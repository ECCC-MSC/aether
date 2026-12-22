"""T — oblique stereographic."""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

from aether.errors import GridError
from aether.grid_attrs import oblique_stereo_attrs
from aether.grids.protocol import BaseGridHandler
from aether.registry import register
from aether.rpn_grids import latlon_from_t, t_ll_to_xy, t_xy_to_ll, wrap_longitude


@register("T")
class THandler(BaseGridHandler):
    grtyp = "T"
    _family = "oblique stereographic"

    def from_rpn(self, ni: int, nj: int, **kwargs: Any):
        from aether.grid import Grid

        ig1 = int(kwargs.get("ig1", 0))
        ig2 = int(kwargs.get("ig2", 0))
        ig3 = int(kwargs.get("ig3", 0))
        ig4 = int(kwargs.get("ig4", 0))
        clat: Optional[float] = kwargs.get("clat")
        clon: Optional[float] = kwargs.get("clon")
        d60: Optional[float] = kwargs.get("d60")
        dgrw = float(kwargs.get("dgrw", 0.0))
        _clat = clat if clat is not None else float(ig3)
        _clon = clon if clon is not None else float(ig4)
        _d60 = d60 if d60 is not None else (float(ig1) if ig1 else 100_000.0)
        if _clat == 0.0 and clat is None and ig3 == 0:
            raise GridError(
                "T-grid requires clat/clon/d60 (or non-zero ig3/ig4/ig1)", grtyp="T"
            )
        attrs = oblique_stereo_attrs(
            ig1=ig1,
            ig2=ig2,
            ig3=ig3,
            ig4=ig4,
            ni=ni,
            nj=nj,
            clat=_clat,
            clon=_clon,
            d60=_d60,
            dgrw=dgrw,
        )
        lat2d, lon2d = latlon_from_t(ni, nj, clat=_clat, clon=_clon, d60=_d60)
        return Grid(lon2d, lat2d, grtyp="T", attrs=dict(attrs))

    def ll_to_xy(self, grid, lon, lat) -> Tuple[np.ndarray, np.ndarray]:
        lon = wrap_longitude(np.asarray(lon, dtype=np.float64))
        lat = np.asarray(lat, dtype=np.float64)
        if all(k in grid.attrs for k in ("clat", "clon", "d60")):
            fx1, fy1 = t_ll_to_xy(
                lat,
                lon,
                clat=float(grid.attrs["clat"]),
                clon=float(grid.attrs["clon"]),
                d60=float(grid.attrs["d60"]),
                ni=grid.nx,
                nj=grid.ny,
            )
            return fx1 - 1.0, fy1 - 1.0
        return super().ll_to_xy(grid, lon, lat)

    def xy_to_ll(self, grid, x, y) -> Tuple[np.ndarray, np.ndarray]:
        if all(k in grid.attrs for k in ("clat", "clon", "d60")):
            x_a = np.asarray(x, dtype=np.float64) + 1.0
            y_a = np.asarray(y, dtype=np.float64) + 1.0
            lat, lon = t_xy_to_ll(
                x_a,
                y_a,
                clat=float(grid.attrs["clat"]),
                clon=float(grid.attrs["clon"]),
                d60=float(grid.attrs["d60"]),
                ni=grid.nx,
                nj=grid.ny,
            )
            return wrap_longitude(lon), lat
        return super().xy_to_ll(grid, x, y)
