"""Z / # shared deformed-axis construction."""

from __future__ import annotations

import warnings
from typing import Any, Tuple

import numpy as np

from aether.errors import GridError
from aether.constants import LON_SPAN_GLOBAL_DEG
from aether.grids._rotated import rotated_egrid_ll_to_xy
from aether.grids._common import lon_seam_repeated, store_positional_axes
from aether.grids.protocol import BaseGridHandler
from aether.rpn_grids import decode_egrid_ig_params, rotated_egrid_to_lonlat, wrap_longitude


class _ZHashHandler(BaseGridHandler):
    _family = "rotated lat-lon (GEM)"

    def from_rpn(self, ni: int, nj: int, **kwargs: Any):
        from aether.grid import Grid

        g = self.grtyp
        ax = kwargs.get("ax")
        ay = kwargs.get("ay")
        if ax is None or ay is None:
            raise GridError(f"{g}-grid requires ax/ay positional axes", grtyp=g)
        ig1 = int(kwargs.get("ig1", 0))
        ig2 = int(kwargs.get("ig2", 0))
        ig3 = int(kwargs.get("ig3", 0))
        ig4 = int(kwargs.get("ig4", 0))
        attrs = store_positional_axes(
            {"ig1": ig1, "ig2": ig2, "ig3": ig3, "ig4": ig4, "ni": ni, "nj": nj},
            ax,
            ay,
        )
        if ig1 or ig2 or ig3 or ig4:
            # Nonzero ig ⇒ E-rotation poles. USGS ``#`` *windows* use ig3/ig4 as
            # 1-based origin into a parent >>/^^ — pass ig*=0 with sliced ax/ay
            # (see ``grids_from_fst_hash_tiles`` / ``grid_from_hash_window``).
            if g == "#" and (ig3 or ig4) and not (ig1 or ig2):
                warnings.warn(
                    f"{g}-grid from_rpn: nonzero ig3/ig4={ig3}/{ig4} with ig1=ig2=0 "
                    "decoded as E poles; for USGS # windows use ig*=0 and sliced ax/ay",
                    stacklevel=2,
                )
            xlat1, xlon1, xlat2, xlon2 = decode_egrid_ig_params(ig1, ig2, ig3, ig4)
            attrs.update(xlat1=xlat1, xlon1=xlon1, xlat2=xlat2, xlon2=xlon2)
            lat, lon = rotated_egrid_to_lonlat(xlat1, xlon1, xlat2, xlon2, ay, ax)
        else:
            lon2d, lat2d = np.meshgrid(
                wrap_longitude(np.asarray(ax, dtype=np.float64)),
                np.asarray(ay, dtype=np.float64),
                indexing="xy",
            )
            lon, lat = lon2d, lat2d
        return Grid(
            wrap_longitude(np.asarray(lon)),
            np.asarray(lat),
            grtyp=g,
            attrs=attrs,
            x_axis=np.asarray(ax, dtype=np.float64),
            y_axis=np.asarray(ay, dtype=np.float64),
        )

    def ll_to_xy(self, grid, lon, lat) -> Tuple[np.ndarray, np.ndarray]:
        lon = wrap_longitude(np.asarray(lon, dtype=np.float64))
        lat = np.asarray(lat, dtype=np.float64)
        out = rotated_egrid_ll_to_xy(grid, lon, lat)
        if out is not None:
            return out
        return super().ll_to_xy(grid, lon, lat)

    def lon_periodic(self, grid) -> bool:
        if super().lon_periodic(grid):
            return True
        lon = np.asarray(grid.lon, dtype=np.float64)
        if lon_seam_repeated(lon):
            return True
        # Rotated E/Z meshes often cross the dateline after wrap_longitude, so
        # min/max lon can approach 360° without a global wrap — do not treat
        # that span as periodic (breaks bounds() / tile culls; issue #18 test).
        attrs = getattr(grid, "attrs", None) or {}
        if all(k in attrs for k in ("xlat1", "xlon1", "xlat2", "xlon2")):
            return False
        return float(np.nanmax(lon) - np.nanmin(lon)) > LON_SPAN_GLOBAL_DEG

    def xy_to_ll(self, grid, x, y) -> Tuple[np.ndarray, np.ndarray]:
        from aether.grids._rotated import rotated_egrid_xy_to_ll

        out = rotated_egrid_xy_to_ll(grid, x, y)
        if out is not None:
            return out
        return super().xy_to_ll(grid, x, y)
