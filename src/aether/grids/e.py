"""E — rotated lat-lon (GEM).

Pure E (no regional ``>>``/``^^``, or axes matching ``ez_ll2ergd`` spacing) uses
analytic ``ll↔xy``. Regional E with positional axes uses ``ez_cherche`` axis
interpolation (same as Z/#), with rotated lon mapped to ``[0, 360)`` before
interp (#17/#21/#22). Off-axis queries extrapolate; they are not NaN.
"""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np

from aether.grid_attrs import rotated_attrs
from aether.grids._common import store_positional_axes
from aether.grids._rotated import (
    analytic_e_ll_to_xy,
    analytic_e_xy_to_ll,
    e_analytic_axes,
    rotated_egrid_ll_to_xy,
    rotated_egrid_xy_to_ll,
    uses_analytic_e,
)
from aether.grids.protocol import BaseGridHandler
from aether.registry import register
from aether.rpn_grids import decode_egrid_ig_params, rotated_egrid_to_lonlat, wrap_longitude


@register("E")
class EHandler(BaseGridHandler):
    grtyp = "E"
    _family = "rotated lat-lon (GEM)"

    def from_rpn(self, ni: int, nj: int, **kwargs: Any):
        from aether.grid import Grid

        ax = kwargs.get("ax")
        ay = kwargs.get("ay")
        positional = ax is not None and ay is not None
        if not positional:
            # librmn pure E has no positional records; synthesise analytic axes.
            ax, ay = e_analytic_axes(ni, nj)
        ig1 = int(kwargs.get("ig1", 0))
        ig2 = int(kwargs.get("ig2", 0))
        ig3 = int(kwargs.get("ig3", 0))
        ig4 = int(kwargs.get("ig4", 0))
        xlat1, xlon1, xlat2, xlon2 = decode_egrid_ig_params(ig1, ig2, ig3, ig4)
        attrs = store_positional_axes(
            dict(
                rotated_attrs(
                    ig1=ig1,
                    ig2=ig2,
                    ig3=ig3,
                    ig4=ig4,
                    ni=ni,
                    nj=nj,
                    xlat1=xlat1,
                    xlon1=xlon1,
                    xlat2=xlat2,
                    xlon2=xlon2,
                )
            ),
            ax,
            ay,
        )
        attrs["e_positional"] = bool(positional)
        attrs["e_analytic"] = not bool(positional)
        lat, lon = rotated_egrid_to_lonlat(xlat1, xlon1, xlat2, xlon2, ay, ax)
        return Grid(
            wrap_longitude(lon),
            lat,
            grtyp="E",
            attrs=dict(attrs),
            x_axis=np.asarray(ax, dtype=np.float64),
            y_axis=np.asarray(ay, dtype=np.float64),
        )

    def ll_to_xy(self, grid, lon, lat) -> Tuple[np.ndarray, np.ndarray]:
        lon = wrap_longitude(np.asarray(lon, dtype=np.float64))
        lat = np.asarray(lat, dtype=np.float64)
        if not all(k in grid.attrs for k in ("xlat1", "xlon1", "xlat2", "xlon2")):
            return super().ll_to_xy(grid, lon, lat)
        if uses_analytic_e(grid):
            nj, ni = int(grid.shape[0]), int(grid.shape[1])
            return analytic_e_ll_to_xy(
                grid.attrs["xlat1"],
                grid.attrs["xlon1"],
                grid.attrs["xlat2"],
                grid.attrs["xlon2"],
                lon,
                lat,
                ni,
                nj,
            )
        out = rotated_egrid_ll_to_xy(grid, lon, lat)
        if out is not None:
            return out
        return super().ll_to_xy(grid, lon, lat)

    def xy_to_ll(self, grid, x, y) -> Tuple[np.ndarray, np.ndarray]:
        if not all(k in grid.attrs for k in ("xlat1", "xlon1", "xlat2", "xlon2")):
            return super().xy_to_ll(grid, x, y)
        if uses_analytic_e(grid):
            nj, ni = int(grid.shape[0]), int(grid.shape[1])
            return analytic_e_xy_to_ll(
                grid.attrs["xlat1"],
                grid.attrs["xlon1"],
                grid.attrs["xlat2"],
                grid.attrs["xlon2"],
                x,
                y,
                ni,
                nj,
            )
        out = rotated_egrid_xy_to_ll(grid, x, y)
        if out is not None:
            return out
        return super().xy_to_ll(grid, x, y)
