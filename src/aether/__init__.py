"""Aether — Mojo-accelerated xarray horizontal + vertical remapping."""

from aether import store as weights_store
from aether._version import __version__
from aether.barbs import barbs
from aether.celldim import method_for_celldim
from aether.cut import cut
from aether.errors import (
    AetherError,
    ExtrapAbort,
    GridError,
    MethodError,
    WeightError,
)
from aether.extrema import extrema
from aether.filter import stenfilt
from aether.fst_io import (
    HashTile,
    grid_from_hash_window,
    grids_from_fst,
    grids_from_fst_hash_tiles,
)
from aether.grid import Grid, grids
from aether.isoline import isolines
from aether.merge import merge_grids
from aether.ocean_vinterp import apply_ocean_vinterp
from aether.points import transform_points
from aether.reduced_gg import (
    MirMatrixRegridder,
    ReducedGGRegridder,
    interpolate_n320_to_latlon,
)
from aether.regridder import Regridder
from aether.spatial import spatial_weighted_average
from aether.spi_average import SpiAverageAccumulator
from aether.store.identity import WEIGHT_ALGO_EPOCH, grid_id
from aether.transect import bresenham_line, transect
from aether.vertical import (
    Axis,
    VerticalRemapper,
    levels,
    to_pressure,
    vinterp,
)

__all__ = [
    "WEIGHT_ALGO_EPOCH",
    "AetherError",
    "Axis",
    "ExtrapAbort",
    "Grid",
    "GridError",
    "HashTile",
    "MethodError",
    "MirMatrixRegridder",
    "ReducedGGRegridder",
    "Regridder",
    "SpiAverageAccumulator",
    "VerticalRemapper",
    "WeightError",
    "__version__",
    "apply_ocean_vinterp",
    "barbs",
    "bresenham_line",
    "cut",
    "extrema",
    "grid_from_hash_window",
    "grid_id",
    "grids",
    "grids_from_fst",
    "grids_from_fst_hash_tiles",
    "interpolate_n320_to_latlon",
    "isolines",
    "levels",
    "merge_grids",
    "method_for_celldim",
    "spatial_weighted_average",
    "stenfilt",
    "to_pressure",
    "transect",
    "transform_points",
    "vinterp",
    "weights_store",
]
