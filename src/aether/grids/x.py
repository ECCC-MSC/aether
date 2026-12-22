"""X — positional 2-D lon/lat mesh (georef sparse; no dedicated LL2XY).

CI / product FSTs often tag ORCA-like ``>>``/``^^`` meshes as ``X`` instead of
``O``. For 2-D axes we reuse the O WithinCell path; 1-D point sets fall back to
curvilinear nearest (Y-like).
"""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np

from aether.errors import GridError
from aether.grids._common import store_positional_axes
from aether.grids.o import OHandler
from aether.grids.protocol import BaseGridHandler
from aether.registry import register
from aether.rpn_grids import wrap_longitude

_o = OHandler()


@register("X")
class XHandler(BaseGridHandler):
    grtyp = "X"
    _family = "positional"

    def from_dataset(self, obj, *, attrs, lon, lat, x_axis, y_axis):
        if lon is None or lat is None:
            from aether.grid import Grid

            ni = int(
                attrs.get("ni")
                or obj.sizes.get("x")
                or obj.sizes.get("lon")
                or obj.sizes.get("ni")
                or 0
            )
            nj = int(
                attrs.get("nj")
                or obj.sizes.get("y")
                or obj.sizes.get("lat")
                or obj.sizes.get("nj")
                or 0
            )
            if ni > 0 and nj > 0:
                return Grid.from_index(
                    ni,
                    nj,
                    grtyp="X",
                    ig1=int(attrs.get("ig1") or 0),
                    ig2=int(attrs.get("ig2") or 0),
                    ig3=int(attrs.get("ig3") or 0),
                    ig4=int(attrs.get("ig4") or 0),
                )
        return super().from_dataset(
            obj, attrs=attrs, lon=lon, lat=lat, x_axis=x_axis, y_axis=y_axis
        )

    def from_rpn(self, ni: int, nj: int, **kwargs: Any):
        from aether.grid import Grid

        ax = kwargs.get("ax")
        ay = kwargs.get("ay")
        if ax is None or ay is None:
            raise GridError(
                "X-grid requires lon (ax/>>) and lat (ay/^^) arrays", grtyp="X"
            )
        lon = wrap_longitude(np.asarray(ax, dtype=np.float64))
        lat = np.asarray(ay, dtype=np.float64)
        if lon.ndim == 1 and lat.ndim == 1:
            if lon.size == ni * nj and nj > 1 and ni > 1:
                lon = lon.reshape(nj, ni)
                lat = lat.reshape(nj, ni)
            else:
                # Point-set / sparse row (Y-like).
                lon = lon.reshape(1, -1)
                lat = lat.reshape(1, -1)
                ig1 = int(kwargs.get("ig1", 0))
                ig2 = int(kwargs.get("ig2", 0))
                ig3 = int(kwargs.get("ig3", 0))
                ig4 = int(kwargs.get("ig4", 0))
                attrs = store_positional_axes(
                    {
                        "ig1": ig1,
                        "ig2": ig2,
                        "ig3": ig3,
                        "ig4": ig4,
                        "ni": ni,
                        "nj": nj,
                    },
                    ax,
                    ay,
                )
                return Grid(lon, lat, grtyp="X", attrs=attrs)

        if lon.ndim != 2 or lat.ndim != 2:
            raise GridError(
                f"X-grid axes must be 1D or 2D; got lon{lon.shape} lat{lat.shape}",
                grtyp="X",
            )
        if lon.shape != lat.shape:
            raise GridError(
                f"X-grid lon/lat shape mismatch: {lon.shape} vs {lat.shape}",
                grtyp="X",
            )
        if lon.shape != (nj, ni) and lon.shape != (ni, nj):
            if lon.size != ni * nj:
                raise GridError(
                    f"X-grid shape {lon.shape} incompatible with ni={ni} nj={nj}",
                    grtyp="X",
                )
        if lon.shape == (ni, nj) and (nj, ni) != (ni, nj):
            lon = lon.T
            lat = lat.T
        ig1 = int(kwargs.get("ig1", 0))
        ig2 = int(kwargs.get("ig2", 0))
        ig3 = int(kwargs.get("ig3", 0))
        ig4 = int(kwargs.get("ig4", 0))
        attrs = store_positional_axes(
            {"ig1": ig1, "ig2": ig2, "ig3": ig3, "ig4": ig4, "ni": ni, "nj": nj},
            ax,
            ay,
        )
        return Grid(lon, lat, grtyp="X", attrs=attrs)

    def lon_periodic(self, grid) -> bool:
        if np.asarray(grid.lon).ndim == 2:
            return _o.lon_periodic(grid)
        return super().lon_periodic(grid)

    def ll_to_xy(self, grid, lon, lat) -> Tuple[np.ndarray, np.ndarray]:
        if np.asarray(grid.lon).ndim == 2 and min(grid.lon.shape) > 1:
            return _o.ll_to_xy(grid, lon, lat)
        return super().ll_to_xy(grid, lon, lat)

    def xy_to_ll(self, grid, x, y) -> Tuple[np.ndarray, np.ndarray]:
        if np.asarray(grid.lon).ndim == 2 and min(grid.lon.shape) > 1:
            return _o.xy_to_ll(grid, x, y)
        return super().xy_to_ll(grid, x, y)
