"""O — ORCA / tripole curvilinear ocean grid (georef ``GeoRef_Type_O``)."""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np

from aether.errors import GridError
from aether.grids._o_math import (
    build_o_kdtree,
    nearest_seeds,
    o_ll_to_xy_from_seeds,
    o_xy_to_ll,
)
from aether.grids._common import store_positional_axes
from aether.grids.protocol import BaseGridHandler
from aether.registry import register
from aether.rpn_grids import wrap_longitude


@register("O")
class OHandler(BaseGridHandler):
    grtyp = "O"
    _family = "orca"

    def from_rpn(self, ni: int, nj: int, **kwargs: Any):
        from aether.grid import Grid

        ax = kwargs.get("ax")
        ay = kwargs.get("ay")
        if ax is None or ay is None:
            raise GridError(
                "O-grid requires 2D lon (ax/>>) and lat (ay/^^) arrays", grtyp="O"
            )
        lon = wrap_longitude(np.asarray(ax, dtype=np.float64))
        lat = np.asarray(ay, dtype=np.float64)
        if lon.ndim == 1 and lat.ndim == 1 and lon.size == ni * nj:
            lon = lon.reshape(nj, ni)
            lat = lat.reshape(nj, ni)
        if lon.ndim != 2 or lat.ndim != 2:
            raise GridError(
                f"O-grid axes must be 2D; got lon{lon.shape} lat{lat.shape}",
                grtyp="O",
            )
        if lon.shape != lat.shape:
            raise GridError(
                f"O-grid lon/lat shape mismatch: {lon.shape} vs {lat.shape}",
                grtyp="O",
            )
        if lon.shape != (nj, ni) and lon.shape != (ni, nj):
            if lon.size != ni * nj:
                raise GridError(
                    f"O-grid shape {lon.shape} incompatible with ni={ni} nj={nj}",
                    grtyp="O",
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
        return Grid(lon, lat, grtyp="O", attrs=attrs)

    def lon_periodic(self, grid) -> bool:
        if bool(grid.attrs.get("webdy", False)):
            return True
        if super().lon_periodic(grid):
            return True
        lat = np.asarray(grid.lat, dtype=np.float64)
        if lat.size and (
            float(np.nanmax(lat)) >= 89.0 or float(np.nanmin(lat)) <= -89.0
        ):
            return True
        return False

    @staticmethod
    def _cached_tree(grid):
        tree = getattr(grid, "_o_kdtree", None)
        if tree is None:
            tree = build_o_kdtree(grid.lon, grid.lat)
            object.__setattr__(grid, "_o_kdtree", tree)
        return tree

    def ll_to_xy(self, grid, lon, lat) -> Tuple[np.ndarray, np.ndarray]:
        lon_g = np.asarray(grid.lon, dtype=np.float64)
        lat_g = np.asarray(grid.lat, dtype=np.float64)
        lon_a = wrap_longitude(np.asarray(lon, dtype=np.float64))
        lat_a = np.asarray(lat, dtype=np.float64)
        tree = self._cached_tree(grid)
        seeds = nearest_seeds(lon_g, lat_g, lon_a, lat_a, tree=tree)
        from aether.ocean_bdy import OceanBdy

        bdy = OceanBdy.from_attrs(grid.attrs)
        try:
            from aether import _mojo

            if _mojo.available():
                return _mojo.o_ll_to_xy(
                    lon_g, lat_g, lon_a, lat_a, seeds, bdy=bdy
                )
        except Exception:
            pass
        return o_ll_to_xy_from_seeds(lon_g, lat_g, lon_a, lat_a, seeds, bdy=bdy)

    def xy_to_ll(self, grid, x, y) -> Tuple[np.ndarray, np.ndarray]:
        lon_g = np.asarray(grid.lon, dtype=np.float64)
        lat_g = np.asarray(grid.lat, dtype=np.float64)
        try:
            from aether import _mojo

            if _mojo.available():
                lon_o, lat_o = _mojo.o_xy_to_ll(lon_g, lat_g, x, y)
                return wrap_longitude(lon_o), lat_o
        except Exception:
            pass
        return o_xy_to_ll(lon_g, lat_g, x, y)
