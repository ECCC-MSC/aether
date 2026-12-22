"""Synthetic grids and fields for gallery demos / CI smoke."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from aether.grid import Grid


def _make_rotated_e_for_gallery(*, ni: int = 61, nj: int = 41) -> "Grid":
    import numpy as np

    from aether.grid import Grid
    from aether.rpn_grids import rotated_egrid_to_lonlat, wrap_longitude

    xlat1, xlon1, xlat2, xlon2 = 0.0, -100.0, 0.0, -10.0
    ax = np.linspace(-30.0, 30.0, ni)
    ay = np.linspace(-20.0, 20.0, nj)
    lat, lon = rotated_egrid_to_lonlat(xlat1, xlon1, xlat2, xlon2, ay, ax)
    return Grid(
        wrap_longitude(np.asarray(lon, dtype=np.float64)),
        np.asarray(lat, dtype=np.float64),
        grtyp="E",
        attrs={
            "xlat1": xlat1,
            "xlon1": xlon1,
            "xlat2": xlat2,
            "xlon2": xlon2,
            "ni": ni,
            "nj": nj,
        },
        x_axis=ax,
        y_axis=ay,
    )


def _make_yin_yang_for_gallery() -> tuple["Grid", "Grid"]:
    import numpy as np

    from aether import grids

    yin = grids.latlon(np.linspace(-120.0, -60.0, 61), np.linspace(20.0, 60.0, 41))
    yang = grids.latlon(np.linspace(60.0, 120.0, 61), np.linspace(-40.0, 0.0, 41))
    return yin, yang


def _regional_l(grid, *, pad: float = 4.0, dlon: float = 1.5, dlat: float = 1.5):
    import numpy as np

    from aether import grids

    return grids.global_latlon(
        lon_min=float(np.nanmin(grid.lon)) - pad,
        lon_max=float(np.nanmax(grid.lon)) + pad,
        lat_min=float(np.nanmin(grid.lat)) - pad,
        lat_max=float(np.nanmax(grid.lat)) + pad,
        dlon=dlon,
        dlat=dlat,
    )


def _smooth_field(lon, lat):
    import numpy as np

    return np.cos(np.deg2rad(lat)) * np.sin(np.deg2rad(lon))

def _synthetic_l_global():
    """Global L dest/src used when type id is ``L_global``."""
    import numpy as np

    from aether import grids

    g = grids.global_latlon(dlon=2.0, dlat=2.0)
    field = np.cos(np.deg2rad(g.lat)) * np.sin(np.deg2rad(g.lon))
    return g, field
