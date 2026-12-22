"""Aether — Mojo-accelerated xarray horizontal + vertical remapping."""

from aether._version import __version__
from aether.errors import (
    AetherError,
    ExtrapAbort,
    GridError,
    MethodError,
    WeightError,
)
from aether.celldim import method_for_celldim
from aether.cut import cut
from aether.merge import merge_grids
from aether.fst_io import (
    grids_from_fst,
    grids_from_fst_hash_tiles,
    grid_from_hash_window,
    HashTile,
)
from aether.grid import Grid, grids
from aether.ocean_vinterp import apply_ocean_vinterp
from aether.points import transform_points
from aether.reduced_gg import (
    MirMatrixRegridder,
    ReducedGGRegridder,
    interpolate_n320_to_latlon,
)
from aether.regridder import Regridder
from aether.spi_average import SpiAverageAccumulator
from aether.transect import bresenham_line, transect
from aether.extrema import extrema
from aether.barbs import barbs
from aether.isoline import isolines
from aether.spatial import spatial_weighted_average
from aether.filter import stenfilt
from aether.vertical import (
    Axis,
    VerticalRemapper,
    levels,
    to_pressure,
    vinterp,
)

__all__ = [
    "AetherError",
    "Axis",
    "ExtrapAbort",
    "Grid",
    "GridError",
    "MethodError",
    "MirMatrixRegridder",
    "ReducedGGRegridder",
    "Regridder",
    "SpiAverageAccumulator",
    "VerticalRemapper",
    "WeightError",
    "apply_ocean_vinterp",
    "barbs",
    "bresenham_line",
    "cut",
    "extrema",
    "merge_grids",
    "grids",
    "grids_from_fst",
    "grids_from_fst_hash_tiles",
    "grid_from_hash_window",
    "HashTile",
    "interpolate_n320_to_latlon",
    "isolines",
    "method_for_celldim",
    "levels",
    "to_pressure",
    "transect",
    "transform_points",
    "spatial_weighted_average",
    "stenfilt",
    "vinterp",
    "__version__",
]
