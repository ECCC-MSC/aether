"""Vertical remapping: Tier-1/2 xarray UX + Tier-3 Visint/ZRef/kernels.

Tier 1/2 (recommended)::

    from aether import VerticalRemapper, levels, vinterp, to_pressure

Tier 3 (legacy / parity): ``VerticalInterpolator``, ``ZRefInterpolator``,
``find_pos`` / ``interp_*``, and ``level_cubes`` (vcode level cubes).
"""

from aether.vertical._api import (
    VerticalGrid,
    VerticalInterpolator,
    apply_extrap,
    find_pos,
    interp,
    interp_cubic_lagrange,
    interp_cubic_with_derivs,
    interp_linear,
    interp_nearest,
    levels_visint_lnp_mb,
    select_ab,
    select_abc,
)
from aether.vertical._api import (
    levels as level_cubes,
)
from aether.vertical._axis import Axis
from aether.vertical._levels_ns import levels
from aether.vertical._remapper import VerticalRemapper, to_pressure, vinterp
from aether.vertical._surface_extrap import (
    extrap_surface,
    extrap_surface_wind,
    surface_remap,
)
from aether.vertical._surface_sl import (
    sl_flux_gradient,
    sl_flux_gradient_wind,
    sl_state_value,
    sl_state_value_wind,
)
from aether.vertical._zref import (
    LVL_GALCHEN,
    LVL_HYBRID,
    LVL_MAGL,
    LVL_MASL,
    LVL_PRES,
    LVL_SIGMA,
    ZRefInterpolator,
    map_extrap_degree,
    map_interp_degree,
)

__all__ = [
    "LVL_GALCHEN",
    "LVL_HYBRID",
    "LVL_MAGL",
    "LVL_MASL",
    "LVL_PRES",
    "LVL_SIGMA",
    "Axis",
    "VerticalGrid",
    "VerticalInterpolator",
    "VerticalRemapper",
    "ZRefInterpolator",
    "apply_extrap",
    "extrap_surface",
    "extrap_surface_wind",
    "find_pos",
    "interp",
    "interp_cubic_lagrange",
    "interp_cubic_with_derivs",
    "interp_linear",
    "interp_nearest",
    "level_cubes",
    "levels",
    "levels_visint_lnp_mb",
    "map_extrap_degree",
    "map_interp_degree",
    "select_ab",
    "select_abc",
    "sl_flux_gradient",
    "sl_flux_gradient_wind",
    "sl_state_value",
    "sl_state_value_wind",
    "surface_remap",
    "to_pressure",
    "vinterp",
]
