"""N/S polar stereographic shared logic."""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np

from aether.grid_attrs import polar_stereo_attrs
from aether.grids.protocol import BaseGridHandler
from aether.rpn_grids import (
    decode_ps_ig_params,
    latlon_from_ps,
    ps_ll_to_xy,
    ps_xy_to_ll,
    wrap_longitude,
)


class _NSHandler(BaseGridHandler):
    _family = "polar stereographic"

    def from_rpn(self, ni: int, nj: int, **kwargs: Any):
        from aether.grid import Grid

        g = self.grtyp
        ig1 = int(kwargs.get("ig1", 0))
        ig2 = int(kwargs.get("ig2", 0))
        ig3 = int(kwargs.get("ig3", 0))
        ig4 = int(kwargs.get("ig4", 0))
        lat2d, lon2d = latlon_from_ps(g, ni, nj, ig1, ig2, ig3, ig4)
        xg1, xg2, xg3, dlon = decode_ps_ig_params(g, ig1, ig2, ig3, ig4)
        attrs = polar_stereo_attrs(
            ig1=ig1,
            ig2=ig2,
            ig3=ig3,
            ig4=ig4,
            ni=ni,
            nj=nj,
            ps_pi=float(xg1),
            ps_pj=float(xg2),
            ps_d60=float(xg3 if xg3 != 0 else 5000.0),
            ps_dlon=float(dlon),
        )
        return Grid(lon2d, lat2d, grtyp=g, attrs=dict(attrs))

    def ll_to_xy(self, grid, lon, lat) -> Tuple[np.ndarray, np.ndarray]:
        lon = wrap_longitude(np.asarray(lon, dtype=np.float64))
        lat = np.asarray(lat, dtype=np.float64)
        if all(k in grid.attrs for k in ("ps_pi", "ps_pj", "ps_d60", "ps_dlon")):
            return ps_ll_to_xy(
                lat,
                lon,
                pi=float(grid.attrs["ps_pi"]),
                pj=float(grid.attrs["ps_pj"]),
                d60=float(grid.attrs["ps_d60"]),
                dlon=float(grid.attrs["ps_dlon"]),
                grtyp=grid.grtyp,
                earth_radius=float(grid.attrs.get("ps_earth_radius", 6.371e6)),
            )
        return super().ll_to_xy(grid, lon, lat)

    def xy_to_ll(self, grid, x, y) -> Tuple[np.ndarray, np.ndarray]:
        if all(k in grid.attrs for k in ("ps_pi", "ps_pj", "ps_d60", "ps_dlon")):
            return ps_xy_to_ll(
                x,
                y,
                pi=float(grid.attrs["ps_pi"]),
                pj=float(grid.attrs["ps_pj"]),
                d60=float(grid.attrs["ps_d60"]),
                dlon=float(grid.attrs["ps_dlon"]),
                grtyp=grid.grtyp,
                earth_radius=float(grid.attrs.get("ps_earth_radius", 6.371e6)),
            )
        return super().xy_to_ll(grid, x, y)
