"""Y — irregular / point set (or rotated panel when pole + axes known)."""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np

from aether.errors import GridError
from aether.grids._rotated import rotated_egrid_ll_to_xy
from aether.grids.protocol import BaseGridHandler
from aether.registry import register
from aether.rpn_grids import wrap_longitude


@register("Y")
class YHandler(BaseGridHandler):
    grtyp = "Y"
    _family = "arbitrary"

    def from_rpn(self, ni: int, nj: int, **kwargs: Any):
        from aether.grid import Grid

        ax = kwargs.get("ax")
        ay = kwargs.get("ay")
        if ax is None or ay is None:
            raise GridError(
                "Y-grid requires lon (ax) and lat (ay) point arrays", grtyp="Y"
            )
        ig1 = int(kwargs.get("ig1", 0))
        ig2 = int(kwargs.get("ig2", 0))
        ig3 = int(kwargs.get("ig3", 0))
        ig4 = int(kwargs.get("ig4", 0))
        attrs = {"ig1": ig1, "ig2": ig2, "ig3": ig3, "ig4": ig4, "ni": ni, "nj": nj}
        lon = wrap_longitude(np.asarray(ax, dtype=np.float64))
        lat = np.asarray(ay, dtype=np.float64)
        if lon.ndim == 1:
            lon = lon.reshape(1, -1)
            lat = lat.reshape(1, -1)
        return Grid(lon, lat, grtyp="Y", attrs=attrs)

    def ll_to_xy(self, grid, lon, lat) -> Tuple[np.ndarray, np.ndarray]:
        """Prefer analytic rotated-panel indices when pole + axes are present."""
        out = rotated_egrid_ll_to_xy(grid, lon, lat)
        if out is not None:
            return out
        return super().ll_to_xy(grid, lon, lat)
