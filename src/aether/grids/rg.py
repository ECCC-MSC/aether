"""RG — ECMWF reduced Gaussian (classic ``N*`` / octahedral ``O*``)."""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np

from aether.errors import GridError
from aether.grids._reduced_gg import build_reduced_gg_grid
from aether.grids.protocol import BaseGridHandler
from aether.registry import register
from aether.rpn_grids import wrap_longitude


@register("RG")
class RGHandler(BaseGridHandler):
    grtyp = "RG"
    _family = "reduced Gaussian"

    def from_rpn(self, ni: int, nj: int, **kwargs: Any):
        """Build from ``kind``+``N`` / ``grid='N320'`` / explicit ``pl``."""
        grid_name = kwargs.get("grid")
        kind = kwargs.get("kind")
        n = kwargs.get("N", kwargs.get("n"))
        pl = kwargs.get("pl")
        if grid_name is not None:
            return build_reduced_gg_grid(str(grid_name), pl=pl)
        if kind is not None and n is not None:
            return build_reduced_gg_grid(str(kind), int(n), pl=pl)
        if pl is not None:
            pl_a = np.asarray(pl, dtype=np.int64).reshape(-1)
            if pl_a.size % 2:
                raise GridError("pl length must be even (2N)", grtyp="RG")
            return build_reduced_gg_grid("N", pl_a.size // 2, pl=pl_a)
        raise GridError(
            "RG from_rpn needs grid='N320' / kind+N / or pl=",
            grtyp="RG",
        )

    def from_dataset(self, obj, *, attrs, lon, lat, x_axis, y_axis):
        grid_name = attrs.get("grid") or attrs.get("reduced_gg")
        if grid_name:
            return build_reduced_gg_grid(str(grid_name), pl=attrs.get("pl"))
        kind = attrs.get("kind")
        n = attrs.get("N", attrs.get("n"))
        if kind is not None and n is not None:
            return build_reduced_gg_grid(str(kind), int(n), pl=attrs.get("pl"))
        # Fall back: treat provided lon/lat as flat nodes if pl present.
        pl = attrs.get("pl")
        if lon is not None and lat is not None and pl is not None:
            from aether.grid import Grid

            lon_a = wrap_longitude(np.asarray(lon, dtype=np.float64)).ravel()
            lat_a = np.asarray(lat, dtype=np.float64).ravel()
            pl_a = np.asarray(pl, dtype=np.int64).reshape(-1)
            if lon_a.size != lat_a.size:
                raise GridError("RG lon/lat size mismatch", grtyp="RG")
            if int(pl_a.sum()) != int(lon_a.size):
                raise GridError(
                    f"sum(pl)={int(pl_a.sum())} != n_points={lon_a.size}",
                    grtyp="RG",
                )
            from aether.grids._reduced_gg import row_offsets

            n_val = int(pl_a.size // 2)
            kind_u = str(attrs.get("kind", "N")).strip().upper() or "N"
            return Grid(
                lon_a.reshape(1, -1),
                lat_a.reshape(1, -1),
                grtyp="RG",
                attrs={
                    **dict(attrs),
                    "kind": kind_u,
                    "N": n_val,
                    "pl": pl_a,
                    "offsets": row_offsets(pl_a),
                    "ni": int(lon_a.size),
                    "nj": 1,
                    "grid": attrs.get("grid", f"{kind_u}{n_val}"),
                },
            )
        return super().from_dataset(
            obj, attrs=attrs, lon=lon, lat=lat, x_axis=x_axis, y_axis=y_axis
        )

    def lon_periodic(self, grid) -> bool:
        return True

    def ll_to_xy(self, grid, lon, lat) -> Tuple[np.ndarray, np.ndarray]:
        """Not used for remapping — RG uses a dedicated weight builder.

        Returns NaN fractional indices so accidental stencil use fails loudly
        via empty/abort rather than silent wrong bilinear.
        """
        lon_a = np.asarray(lon, dtype=np.float64)
        shape = lon_a.shape
        nan = np.full(shape, np.nan, dtype=np.float64)
        return nan, nan.copy()
