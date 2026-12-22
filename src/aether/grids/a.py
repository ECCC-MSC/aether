"""A — analytic global lat-lon (no half-step)."""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np

from aether.grids._common import rectilinear_ll_to_xy
from aether.grids.protocol import BaseGridHandler
from aether.registry import register
from aether.rpn_grids import wrap_longitude


def _from_rpn_ab(grtyp: str, ni: int, nj: int, **kwargs: Any):
    from aether.grid import Grid

    ig1 = int(kwargs.get("ig1", 0))
    ig2 = int(kwargs.get("ig2", 0))
    ig3 = int(kwargs.get("ig3", 0))
    ig4 = int(kwargs.get("ig4", 0))
    attrs = {"ig1": ig1, "ig2": ig2, "ig3": ig3, "ig4": ig4, "ni": ni, "nj": nj}
    gt = str(grtyp).strip().upper()
    if gt == "B":
        # Pole-inclusive global B (georef GeoRef_DefRPNXG / librmn ez_defxg).
        if ni < 2 or nj < 2:
            raise ValueError(f"B-grid needs ni,nj >= 2; got ni={ni} nj={nj}")
        dlon = 360.0 / float(ni - 1)
        dlat = 180.0 / float(nj - 1)
        lon1d = wrap_longitude(dlon * np.arange(ni, dtype=np.float64))
        lat1d = -90.0 + dlat * np.arange(nj, dtype=np.float64)
    else:
        # A: cell-center latitudes, no lon half-step.
        dlon_g = 360.0 / float(ni)
        dlat_g = 180.0 / float(nj)
        lon1d = wrap_longitude(dlon_g * np.arange(ni, dtype=np.float64))
        lat1d = -90.0 + dlat_g * (np.arange(nj, dtype=np.float64) + 0.5)
    lon2d, lat2d = np.meshgrid(lon1d, lat1d, indexing="xy")
    return Grid(lon2d, lat2d, grtyp=gt, attrs=attrs, x_axis=lon1d, y_axis=lat1d)


class _ABHandler(BaseGridHandler):
    _family = "analytic global"

    def from_rpn(self, ni: int, nj: int, **kwargs: Any):
        return _from_rpn_ab(self.grtyp, ni, nj, **kwargs)

    def from_dataset(self, obj, *, attrs, lon, lat, x_axis, y_axis):
        if lon is None or lat is None:
            ni = int(attrs.get("ni") or obj.sizes.get("x") or obj.sizes.get("lon") or 0)
            nj = int(attrs.get("nj") or obj.sizes.get("y") or obj.sizes.get("lat") or 0)
            if ni > 1 and nj > 1:
                return self.from_rpn(
                    ni,
                    nj,
                    ig1=int(attrs.get("ig1") or 0),
                    ig2=int(attrs.get("ig2") or 0),
                    ig3=int(attrs.get("ig3") or 0),
                    ig4=int(attrs.get("ig4") or 0),
                )
        return super().from_dataset(
            obj, attrs=attrs, lon=lon, lat=lat, x_axis=x_axis, y_axis=y_axis
        )

    def lon_periodic(self, grid) -> bool:
        return True

    def ll_to_xy(self, grid, lon, lat) -> Tuple[np.ndarray, np.ndarray]:
        lon = wrap_longitude(np.asarray(lon, dtype=np.float64))
        lat = np.asarray(lat, dtype=np.float64)
        if grid.x_axis is not None and grid.y_axis is not None:
            return rectilinear_ll_to_xy(
                lon, lat, grid.x_axis, grid.y_axis, periodic=True
            )
        return super().ll_to_xy(grid, lon, lat)


@register("A")
class AHandler(_ABHandler):
    grtyp = "A"
