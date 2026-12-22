"""G — Gaussian latitude grid."""

from __future__ import annotations

from typing import Any

from aether.grids.protocol import BaseGridHandler
from aether.registry import register
from aether.rpn_grids import latlon_from_gaussian


@register("G")
class GHandler(BaseGridHandler):
    grtyp = "G"
    _family = "Gaussian"

    def from_rpn(self, ni: int, nj: int, **kwargs: Any):
        from aether.grid import Grid

        ig1 = int(kwargs.get("ig1", 0))
        ig2 = int(kwargs.get("ig2", 0))
        ig3 = int(kwargs.get("ig3", 0))
        ig4 = int(kwargs.get("ig4", 0))
        attrs = {"ig1": ig1, "ig2": ig2, "ig3": ig3, "ig4": ig4, "ni": ni, "nj": nj}
        lat2d, lon2d = latlon_from_gaussian(ni, nj)
        return Grid(lon2d, lat2d, grtyp="G", attrs=attrs)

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
