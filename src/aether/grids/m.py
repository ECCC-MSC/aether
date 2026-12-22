"""M — TIN / unstructured triangular mesh (georef ``GeoRef_Type_M``)."""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np

from aether.errors import GridError
from aether.grids.protocol import BaseGridHandler
from aether.registry import register
from aether.rpn_grids import wrap_longitude


@register("M")
class MHandler(BaseGridHandler):
    grtyp = "M"
    _family = "TIN / unstructured"

    def from_rpn(self, ni: int, nj: int, **kwargs: Any):
        """Build an M-grid from node lon/lat + triangle connectivity.

        Parameters
        ----------
        ax, ay :
            Node longitudes / latitudes (length ``n_nodes``).
        idx :
            Triangle connectivity, shape ``(n_tri, 3)``, **0-based** node
            indices (cstintrp / Python convention).
        """
        from aether.grid import Grid

        ax = kwargs.get("ax")
        ay = kwargs.get("ay")
        idx = kwargs.get("idx")
        if ax is None or ay is None:
            raise GridError(
                "M-grid requires lon (ax) and lat (ay) node arrays", grtyp="M"
            )
        if idx is None:
            raise GridError(
                "M-grid requires triangle connectivity idx (n_tri, 3)",
                grtyp="M",
            )
        lon = wrap_longitude(np.asarray(ax, dtype=np.float64)).reshape(-1)
        lat = np.asarray(ay, dtype=np.float64).reshape(-1)
        if lon.size != lat.size:
            raise GridError(
                f"M-grid ax/ay length mismatch: {lon.size} vs {lat.size}",
                grtyp="M",
            )
        n_nodes = int(lon.size)
        tri = np.asarray(idx, dtype=np.int64)
        if tri.ndim != 2 or tri.shape[1] != 3:
            raise GridError(
                f"M-grid idx must be (n_tri, 3); got shape {tri.shape}",
                grtyp="M",
            )
        if tri.size and (tri.min() < 0 or tri.max() >= n_nodes):
            raise GridError(
                f"M-grid idx out of range for {n_nodes} nodes "
                f"(min={int(tri.min())}, max={int(tri.max())})",
                grtyp="M",
            )
        ig1 = int(kwargs.get("ig1", 0))
        ig2 = int(kwargs.get("ig2", 0))
        ig3 = int(kwargs.get("ig3", 0))
        ig4 = int(kwargs.get("ig4", 0))
        attrs = {
            "ig1": ig1,
            "ig2": ig2,
            "ig3": ig3,
            "ig4": ig4,
            "ni": int(ni) if ni else n_nodes,
            "nj": int(nj) if nj else 1,
            "idx": tri.copy(),
            "n_nodes": n_nodes,
            "n_tri": int(tri.shape[0]),
        }
        # Field layout: one row of nodes (same as irregular Y).
        return Grid(
            lon.reshape(1, -1),
            lat.reshape(1, -1),
            grtyp="M",
            attrs=attrs,
        )

    def ll_to_xy(self, grid, lon, lat) -> Tuple[np.ndarray, np.ndarray]:
        """M does not use lattice indices; weight build is connectivity-aware."""
        raise GridError(
            "M-grid ll_to_xy is unsupported; remapping uses triangle barycentric weights",
            grtyp="M",
        )
