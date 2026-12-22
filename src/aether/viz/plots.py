"""Public regrid plot entry points (thin facade over sibling modules)."""

from __future__ import annotations

from aether.viz.plot_extent import plot_grid_extent
from aether.viz.plot_regrid import plot_regrid
from aether.viz.plot_triptych import (
    plot_regrid_triptych,
)
from aether.viz.plot_uv import (
    plot_uv_triptych,
)

__all__ = [
    "plot_grid_extent",
    "plot_regrid",
    "plot_regrid_triptych",
    "plot_uv_triptych",
]
