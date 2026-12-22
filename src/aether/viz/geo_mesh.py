"""Geographic pcolormesh / mesh drawing helpers."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from aether.grid import Grid
from aether.viz.basemap import (
    _is_polar_stereo,
    _ll_to_axes_xy,
    _lon_has_wrap_jumps,
)
from aether.viz.u_panels import _iter_u_panels, _u_yin_ny

def _sort_lon_columns(
    lon: np.ndarray, lat: np.ndarray, data: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reorder longitude columns ascending for plate-carree pcolormesh."""
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    data = np.asarray(data, dtype=np.float64)
    if lon.ndim != 2:
        return lon, lat, data
    order = np.argsort(lon[lon.shape[0] // 2, :])
    if np.all(order == np.arange(order.size)):
        return lon, lat, data
    return lon[:, order], lat[:, order], data[:, order]


def _geographic_xy_axes(grid: Optional[Grid]) -> bool:
    """True when ``grid.x_axis`` / ``y_axis`` are geographic lon/lat, not rlon/rlat."""
    if grid is None or grid.x_axis is None or grid.y_axis is None:
        return False
    if grid.grtyp in {"L", "A", "B"}:
        return True
    # Z/# may carry a monotonic geographic lon axis (CMC 0…360) even when
    # labeled rotated lat-lon; only use it when it matches ``grid.lon``.
    from aether.rpn_grids import wrap_longitude

    x = wrap_longitude(np.asarray(grid.x_axis, dtype=np.float64).reshape(-1))
    if x.size != grid.nx:
        return False
    lon0 = wrap_longitude(np.asarray(grid.lon[grid.ny // 2, :], dtype=np.float64))
    return bool(np.allclose(x, lon0, equal_nan=True, atol=1e-4))


def _pcolormesh_geo(ax, lon, lat, data, *, grid: Optional[Grid] = None, transform=None, **kwargs):
    """Geographic pcolormesh (PlateCarree data coords; panel may be polar).

    Global rectilinear fields use 1-D lon/lat in ``[-180, 180]`` (sorted) — the
    reliable cartopy path. A ``0…360`` axis is wrapped first so the field lines up
    with coastlines (same as L). U without native dual poles uses two geographic
    panels (SPI SUPER). Polar stereo (N/S) and true curvilinear lon-wrapping meshes
    skip column sorting — mid-row argsort shreds the topology.

    Important: 2-D ``lon`` on geographic Z/A/B/G often has a dateline discontinuity
    in column order (``… 179.75, -180 …``). That must *not* force the curvilinear
    path — pcolormesh then draws cells spanning nearly 360°, which look like
    horizontal stripes. Prefer the geographic 1-D wrap+sort path whenever
    ``_geographic_xy_axes`` is true.

    ``data`` must be in the grid's native column order (matching ``grid.x_axis`` /
    ``grid.lon``). Callers must not pre-sort columns.
    """
    yin_ny = _u_yin_ny(grid)
    if yin_ny is None:
        geo_axes = _geographic_xy_axes(grid)
        # Geographic 1-D axes win over wrap-jump detection: the jump is why we sort.
        if (
            geo_axes
            and data is not None
            and grid is not None
            and data.shape == (grid.ny, grid.nx)
        ):
            from aether.rpn_grids import wrap_longitude

            x = np.asarray(grid.x_axis, dtype=np.float64).reshape(-1)
            y = np.asarray(grid.y_axis, dtype=np.float64).reshape(-1)
            data_p = np.asarray(data, dtype=np.float64)
            # CMC global axes often include both 0° and 360° (same meridian). After
            # wrap_longitude both become 0°, and argsort then duplicates/shreds
            # columns into horizontal stripes — drop the redundant endpoint.
            if x.size >= 2 and data_p.shape[1] == x.size:
                if abs(wrap_longitude(np.array([x[0]]))[0] - wrap_longitude(np.array([x[-1]]))[0]) < 1e-6:
                    x = x[:-1]
                    data_p = data_p[:, :-1]
            x = wrap_longitude(x)
            order = np.argsort(x)
            x = x[order]
            data_p = data_p[:, order]
            # Ensure latitude increases for pcolormesh/imshow conventions
            if y.size >= 2 and y[0] > y[-1]:
                y = y[::-1]
                data_p = data_p[::-1, :]
            kw = dict(kwargs)
            if transform is not None:
                kw["transform"] = transform
            return ax.pcolormesh(
                x, y, np.ma.masked_invalid(data_p), shading="nearest", zorder=2, **kw
            )
        skip_sort = _is_polar_stereo(grid) or _lon_has_wrap_jumps(lon)
        if not skip_sort:
            lon, lat, data = _sort_lon_columns(lon, lat, data)
        kw = dict(kwargs)
        # Polar / wrapping: draw in axes projection coords (no transform=).
        if skip_sort and transform is not None and hasattr(ax, "projection"):
            x, y = _ll_to_axes_xy(ax, lon, lat, transform)
            return ax.pcolormesh(
                x, y, np.ma.masked_invalid(data), shading="nearest", zorder=2, **kw
            )
        if transform is not None:
            kw["transform"] = transform
        return ax.pcolormesh(
            lon, lat, np.ma.masked_invalid(data), shading="nearest", zorder=2, **kw
        )

    pcm = None
    for plon, plat, pdata in _iter_u_panels(lon, lat, data, yin_ny):
        assert pdata is not None
        kw = dict(kwargs)
        if transform is not None:
            kw["transform"] = transform
        pcm = ax.pcolormesh(
            plon, plat, np.ma.masked_invalid(pdata), shading="nearest", zorder=2, **kw
        )
    return pcm


def _draw_mesh(
    ax, grid: Grid, *, stride: int, color: str, transform=None, alpha: float = 0.7
):
    """Draw a geographic lat/lon mesh (never rlon/rlat as if they were lon/lat).

    ``L``/``A``/``B`` may use 1-D lon/lat axes. Rotated / projected / U grids always
    use ``grid.lon`` / ``grid.lat``. U is split at ``yin_ny`` so yin|yang are not
    connected (matches SPI SUPER: two meshes, no stitch).
    """
    kwargs = {"color": color, "linewidth": 0.4, "alpha": alpha, "zorder": 10}
    if transform is not None:
        kwargs["transform"] = transform

    step = max(int(stride), 1)
    yin_ny = _u_yin_ny(grid)

    def _plot_seg(lo: np.ndarray, la: np.ndarray) -> None:
        """Plot a lon/lat polyline in axes coords, breaking at ±180 wrap jumps."""
        lo = np.asarray(lo, dtype=np.float64)
        la = np.asarray(la, dtype=np.float64)
        if lo.size < 2:
            return
        # Prefer projected coords on polar panels (neighbors stay neighbors).
        if transform is not None and hasattr(ax, "projection") and (
            _is_polar_stereo(grid) or _lon_has_wrap_jumps(np.atleast_2d(lo))
        ):
            x, y = _ll_to_axes_xy(ax, lo, la, transform)
            kw = {k: v for k, v in kwargs.items() if k != "transform"}
            ax.plot(x, y, **kw)
            return
        jumps = np.where(np.abs(np.diff(lo)) > 180.0)[0]
        starts = np.concatenate(([0], jumps + 1))
        ends = np.concatenate((jumps + 1, [lo.size]))
        for a, b in zip(starts, ends):
            if b - a >= 2:
                ax.plot(lo[a:b], la[a:b], **kwargs)

    def _mesh_geo(lon: np.ndarray, lat: np.ndarray) -> None:
        lon = np.asarray(lon, dtype=np.float64)
        lat = np.asarray(lat, dtype=np.float64)
        ny, nx = lon.shape
        # Polar / wrapping meshes must keep native index order.
        if not (_is_polar_stereo(grid) or _lon_has_wrap_jumps(lon)):
            order = np.argsort(lon[ny // 2, :])
            lon = lon[:, order]
            lat = lat[:, order]
        for j in range(0, ny, step):
            _plot_seg(lon[j, :], lat[j, :])
        for i in range(0, nx, step):
            _plot_seg(lon[:, i], lat[:, i])

    # True geographic 1-D axes (L/A/B, and Z/G when axes match lon/lat)
    if _geographic_xy_axes(grid):
        from aether.rpn_grids import wrap_longitude

        x = np.asarray(grid.x_axis, dtype=np.float64).reshape(-1)
        y = np.asarray(grid.y_axis, dtype=np.float64)
        if x.size >= 2 and abs(
            wrap_longitude(np.array([x[0]]))[0] - wrap_longitude(np.array([x[-1]]))[0]
        ) < 1e-6:
            x = x[:-1]
        x = wrap_longitude(x)
        order = np.argsort(x)
        x = x[order]
        y0, y1 = float(np.nanmin(y)), float(np.nanmax(y))
        x0, x1 = float(np.nanmin(x)), float(np.nanmax(x))
        for lo in x[::step]:
            ax.plot([lo, lo], [y0, y1], **kwargs)
        for la in y[::step]:
            ax.plot([x0, x1], [la, la], **kwargs)
        return

    if yin_ny is not None:
        # Geographic SUPER mesh — do not sort (curvilinear).
        for plon, plat, _ in _iter_u_panels(grid.lon, grid.lat, None, yin_ny):
            lon = np.asarray(plon, dtype=np.float64)
            lat = np.asarray(plat, dtype=np.float64)
            for j in range(0, lon.shape[0], step):
                ax.plot(lon[j, :], lat[j, :], **kwargs)
            for i in range(0, lon.shape[1], step):
                ax.plot(lon[:, i], lat[:, i], **kwargs)
        return

    _mesh_geo(grid.lon, grid.lat)


