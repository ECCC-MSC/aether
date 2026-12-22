"""GridHandler protocol and default base implementation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Protocol, Tuple, runtime_checkable

import numpy as np

from aether.constants import LON_SPAN_GLOBAL_DEG, PERIODIC_WRAP_TOL_DEG
from aether.grids._common import (
    curvilinear_nearest_xy,
    looks_rectilinear,
    rectilinear_ll_to_xy,
    sample_axis_1d,
)
from aether.rpn_grids import wrap_longitude

if TYPE_CHECKING:
    from aether.grid import Grid


@runtime_checkable
class GridHandler(Protocol):
    grtyp: str

    def from_rpn(self, ni: int, nj: int, **kwargs: Any) -> "Grid": ...

    def from_dataset(
        self,
        obj: Any,
        *,
        attrs: dict[str, Any],
        lon: Optional[np.ndarray],
        lat: Optional[np.ndarray],
        x_axis: Optional[np.ndarray],
        y_axis: Optional[np.ndarray],
    ) -> "Grid": ...

    def ll_to_xy(
        self, grid: "Grid", lon: np.ndarray, lat: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]: ...

    def xy_to_ll(
        self, grid: "Grid", x: np.ndarray, y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]: ...

    def lon_periodic(self, grid: "Grid") -> bool: ...

    def family(self) -> str: ...


class BaseGridHandler:
    """Default GridHandler behaviour for generic / fallback grids."""

    grtyp: str = "?"
    _family: str = "unknown"

    def family(self) -> str:
        return self._family

    def from_dataset(
        self,
        obj: Any,
        *,
        attrs: dict[str, Any],
        lon: Optional[np.ndarray],
        lat: Optional[np.ndarray],
        x_axis: Optional[np.ndarray],
        y_axis: Optional[np.ndarray],
    ) -> "Grid":
        from aether.errors import GridError
        from aether.grid import Grid

        if lon is None or lat is None:
            raise GridError("dataset must include lon/lat coordinates", grtyp=self.grtyp)
        return Grid(
            lon=lon,
            lat=lat,
            grtyp=self.grtyp,
            attrs=attrs,
            x_axis=x_axis,
            y_axis=y_axis,
        )

    def lon_periodic(self, grid: "Grid") -> bool:
        if grid.x_axis is not None and np.asarray(grid.x_axis).size >= 2:
            xa = np.asarray(grid.x_axis, dtype=np.float64).reshape(-1)
            span = float(np.nanmax(xa) - np.nanmin(xa))
            if span > LON_SPAN_GLOBAL_DEG:
                return True
            if xa.size >= 2:
                dlon = abs(float(xa[1] - xa[0]))
                if dlon > 0.0 and abs(span + dlon - 360.0) < PERIODIC_WRAP_TOL_DEG:
                    return True
        return False

    def ll_to_xy(
        self, grid: "Grid", lon: np.ndarray, lat: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        lon = wrap_longitude(np.asarray(lon, dtype=np.float64))
        lat = np.asarray(lat, dtype=np.float64)
        if (
            grid.x_axis is not None
            and grid.y_axis is not None
            and looks_rectilinear(grid.lon, grid.lat)
        ):
            span = float(np.nanmax(grid.x_axis) - np.nanmin(grid.x_axis))
            return rectilinear_ll_to_xy(
                lon,
                lat,
                grid.x_axis,
                grid.y_axis,
                periodic=span > LON_SPAN_GLOBAL_DEG,
            )
        # Cache curvilinear KD on the Grid instance (same idea as O `_o_kdtree`).
        tree = getattr(grid, "_curv_kdtree", None)
        gxyz = getattr(grid, "_curv_gxyz", None)
        if tree is None or gxyz is None:
            from aether.grids._common import build_curvilinear_kdtree

            tree, gxyz = build_curvilinear_kdtree(grid.lon, grid.lat)
            object.__setattr__(grid, "_curv_kdtree", tree)
            object.__setattr__(grid, "_curv_gxyz", gxyz)
        return curvilinear_nearest_xy(
            grid.lon, grid.lat, lon, lat, tree=tree, gxyz=gxyz
        )

    def xy_to_ll(
        self, grid: "Grid", x: np.ndarray, y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        x_a = np.asarray(x, dtype=np.float64)
        y_a = np.asarray(y, dtype=np.float64)
        if grid.x_axis is not None and grid.y_axis is not None:
            lon = sample_axis_1d(grid.x_axis, x_a)
            lat = sample_axis_1d(grid.y_axis, y_a)
            return wrap_longitude(lon), lat
        from scipy.ndimage import map_coordinates

        coords = np.vstack((y_a.ravel(), x_a.ravel()))
        lon = map_coordinates(
            np.asarray(grid.lon, dtype=np.float64),
            coords,
            order=1,
            mode="nearest",
        )
        lat = map_coordinates(
            np.asarray(grid.lat, dtype=np.float64),
            coords,
            order=1,
            mode="nearest",
        )
        return wrap_longitude(lon.reshape(x_a.shape)), lat.reshape(y_a.shape)
