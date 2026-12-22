"""Yin–Yang MaskYY (georef ``GeoRef_MaskYY*`` / librmn ``ezgdef_yymask``).

Panel ownership: restricted yin core on rotated axes
``AX ∈ [45, 315]``, ``AY ∈ [-45, 45]``. Nearest of zeros from that core onto
``dst`` with ``extrap=undef``: dests that hit the core index box are yin;
dests whose nearest index is outside (NaN) are yang. Do not use
``extrap=value`` here — that clamps finite ``ez_cherche`` indices onto the
core edge and would mark the MaskYY outside as yin (#22).
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from aether.errors import GridError
from aether.grid import Grid

# librmn / georef constants — do not invent new thresholds.
_AX0, _AX1 = 45.0, 315.0
_AY0, _AY1 = -45.0, 45.0


def maskyy_define_window(
    ax: np.ndarray, ay: np.ndarray
) -> Optional[Tuple[int, int, int, int]]:
    """Return ``(i0, i1, j0, j1)`` inclusive indices of the yin MaskYY core.

    Axes are wrapped to ``[0, 360)`` for AX before the window test (CMC stores
    0–360; aether ``ll_to_xy`` axes may be ``[-180, 180)``).

    Returns ``None`` if either window is empty.
    """
    ax_a = np.mod(np.asarray(ax, dtype=np.float64).reshape(-1), 360.0)
    ay_a = np.asarray(ay, dtype=np.float64).reshape(-1)
    i0 = i1 = -1
    k = 0
    for i in range(ax_a.size):
        if _AX0 <= ax_a[i] <= _AX1:
            k += 1
            if k == 1:
                i0 = i
            i1 = i
    if k == 0:
        return None
    j0 = j1 = -1
    k = 0
    for j in range(ay_a.size):
        if _AY0 <= ay_a[j] <= _AY1:
            k += 1
            if k == 1:
                j0 = j
            j1 = j
    if k == 0:
        return None
    return i0, i1, j0, j1


def maskyy_core_grid(yin_panel: Grid) -> Grid:
    """Build the geographic Grid for the yin MaskYY core subgrid."""
    from aether.rpn_grids import rotated_egrid_to_lonlat, wrap_longitude

    if yin_panel.x_axis is None or yin_panel.y_axis is None:
        raise GridError("MaskYY core requires yin panel x_axis/y_axis")
    pole = yin_panel.attrs.get("panel_pole") or yin_panel.attrs.get("yin_pole")
    if pole is None or len(pole) != 4:
        raise GridError("MaskYY core requires yin panel_pole / yin_pole")
    win = maskyy_define_window(yin_panel.x_axis, yin_panel.y_axis)
    if win is None:
        raise GridError("MaskYY Define window empty on yin axes")
    i0, i1, j0, j1 = win
    ax = np.asarray(yin_panel.x_axis, dtype=np.float64).reshape(-1)
    ay = np.asarray(yin_panel.y_axis, dtype=np.float64).reshape(-1)
    # Match georef: contiguous slice of stored axes (wrap AX for the subgrid).
    ax_s = np.mod(ax[i0 : i1 + 1], 360.0)
    ay_s = ay[j0 : j1 + 1]
    xlat1, xlon1, xlat2, xlon2 = (float(v) for v in pole)
    lat, lon = rotated_egrid_to_lonlat(xlat1, xlon1, xlat2, xlon2, ay_s, ax_s)
    lon = wrap_longitude(np.asarray(lon, dtype=np.float64))
    lat = np.asarray(lat, dtype=np.float64)
    attrs = dict(yin_panel.attrs)
    attrs["maskyy_window"] = (i0, i1, j0, j1)
    attrs["panel_pole"] = (xlat1, xlon1, xlat2, xlon2)
    return Grid(
        lon,
        lat,
        grtyp="Y",
        attrs=attrs,
        x_axis=ax_s,
        y_axis=ay_s,
    )


def maskyy_can_apply(yin_panel: Grid) -> bool:
    """True when Define can run (poles + axes + non-empty window)."""
    if yin_panel.x_axis is None or yin_panel.y_axis is None:
        return False
    pole = yin_panel.attrs.get("panel_pole") or yin_panel.attrs.get("yin_pole")
    if pole is None or len(pole) != 4:
        return False
    return maskyy_define_window(yin_panel.x_axis, yin_panel.y_axis) is not None


def maskyy_ownership(dst: Grid, yin_panel: Grid) -> np.ndarray:
    """Yang-owned mask (``True`` where georef ``maskout == 1``).

    Nearest-interp zeros from the yin core onto ``dst`` with ``extrap=undef``.
    Dest cells that hit the core index box (value ~0) are yin; dests whose
    nearest index is outside ``[0, nx) × [0, ny)`` stay NaN and are yang.

    ``extrap=value`` would clamp finite ``ez_cherche`` indices onto the core
    edge (#22) and incorrectly mark the AY/AX outside as yin.
    """
    from aether import Regridder

    core = maskyy_core_grid(yin_panel)
    zeros = np.zeros(core.shape, dtype=np.float64)
    out = Regridder(
        core,
        dst,
        method="nearest",
        extrap="undef",
    )(zeros)
    out = np.asarray(out, dtype=np.float64)
    return ~np.isfinite(out)
