"""H0: Yin–Yang MaskYY Define / ownership (georef / librmn semantics)."""

from __future__ import annotations

import numpy as np
import pytest

from aether import Regridder, grids
from aether.grid import Grid
from aether.grids.u import regrid_u_panels, y_panel_from_u
from aether.grids.yymask import (
    maskyy_can_apply,
    maskyy_core_grid,
    maskyy_define_window,
    maskyy_ownership,
)
from aether.rpn_grids import rotated_egrid_to_lonlat, wrap_longitude

pytestmark = pytest.mark.h0

def _smooth(lon, lat):
    return np.cos(np.deg2rad(lat)) * np.sin(np.deg2rad(lon))


def _full_yin_panel(
    *,
    ni: int = 72,
    nj: int = 45,
    xlat1: float = 0.0,
    xlon1: float = 0.0,
    xlat2: float = 0.0,
    xlon2: float = -90.0,
):
    """Yin-like panel whose rotated AX/AY contain the MaskYY window."""
    ax = np.linspace(0.0, 359.0, ni)
    ay = np.linspace(-89.0, 89.0, nj)
    lat, lon = rotated_egrid_to_lonlat(xlat1, xlon1, xlat2, xlon2, ay, ax)
    lon = wrap_longitude(np.asarray(lon, dtype=np.float64))
    lat = np.asarray(lat, dtype=np.float64)
    pole = (xlat1, xlon1, xlat2, xlon2)
    return (
        Grid(
            lon,
            lat,
            grtyp="Y",
            attrs={
                "panel_pole": pole,
                "yin_pole": pole,
                "xlat1": xlat1,
                "xlon1": xlon1,
                "xlat2": xlat2,
                "xlon2": xlon2,
            },
            x_axis=ax,
            y_axis=ay,
        ),
        pole,
        ax,
        ay,
    )


def _yang_companion(*, ni: int = 36, nj: int = 25):
    """Yang panel on a rotated pole covering the MaskYY outside (AX≈0)."""
    # Orthogonal-ish companion pole (common YY style).
    xlat1, xlon1, xlat2, xlon2 = 0.0, -90.0, 0.0, 0.0
    ax = np.linspace(0.0, 359.0, ni)
    ay = np.linspace(-89.0, 89.0, nj)
    lat, lon = rotated_egrid_to_lonlat(xlat1, xlon1, xlat2, xlon2, ay, ax)
    lon = wrap_longitude(np.asarray(lon, dtype=np.float64))
    lat = np.asarray(lat, dtype=np.float64)
    pole = (xlat1, xlon1, xlat2, xlon2)
    return (
        Grid(
            lon,
            lat,
            grtyp="Y",
            attrs={"panel_pole": pole, "yang_pole": pole},
            x_axis=ax,
            y_axis=ay,
        ),
        pole,
    )


def test_maskyy_define_window_matches_c_loops():
    ax = np.linspace(0.0, 359.0, 72)
    ay = np.linspace(-89.0, 89.0, 45)
    win = maskyy_define_window(ax, ay)
    assert win is not None
    i0, i1, j0, j1 = win
    assert ax[i0] >= 45.0 - 1e-9
    if i0 > 0:
        assert ax[i0 - 1] < 45.0
    assert ax[i1] <= 315.0 + 1e-9
    if i1 + 1 < ax.size:
        assert ax[i1 + 1] > 315.0
    assert ay[j0] >= -45.0 - 1e-9
    assert ay[j1] <= 45.0 + 1e-9


def test_maskyy_define_empty_small_panel():
    ax = np.linspace(-25.0, 25.0, 11)
    ay = np.linspace(-15.0, 15.0, 9)
    assert maskyy_define_window(ax, ay) is None


def test_maskyy_ownership_core_vs_outside():
    yin, pole, ax, ay = _full_yin_panel()
    assert maskyy_can_apply(yin)
    core = maskyy_core_grid(yin)
    assert core.nx > 10 and core.ny > 5
    assert float(core.x_axis[0]) >= 45.0 - 1e-6
    assert float(core.x_axis[-1]) <= 315.0 + 1e-6

    xlat1, xlon1, xlat2, xlon2 = pole
    # Core center (yin) vs high latitude outside AY window (yang / OOB).
    lat_c, lon_c = rotated_egrid_to_lonlat(
        xlat1, xlon1, xlat2, xlon2, np.array([0.0]), np.array([180.0])
    )
    lat_o, lon_o = rotated_egrid_to_lonlat(
        xlat1, xlon1, xlat2, xlon2, np.array([80.0]), np.array([180.0])
    )
    dst = Grid(
        wrap_longitude(
            np.array(
                [
                    [
                        float(np.asarray(lon_c).ravel()[0]),
                        float(np.asarray(lon_o).ravel()[0]),
                    ]
                ]
            )
        ),
        np.array(
            [
                [
                    float(np.asarray(lat_c).ravel()[0]),
                    float(np.asarray(lat_o).ravel()[0]),
                ]
            ]
        ),
        grtyp="Y",
    )
    yang_owned = maskyy_ownership(dst, yin)
    assert yang_owned.shape == dst.shape
    assert not bool(yang_owned[0, 0]), "core center should be yin"
    assert bool(yang_owned[0, 1]), "outside AY window should be yang"


def test_maskyy_merge_yin_priority_on_overlap():
    yin, yin_pole, _, _ = _full_yin_panel(ni=48, nj=33)
    yang, yang_pole = _yang_companion(ni=yin.nx, nj=25)
    field = np.concatenate(
        [np.full(yin.shape, 10.0), np.full(yang.shape, 20.0)], axis=0
    )
    src = Grid(
        np.concatenate([yin.lon, yang.lon], axis=0),
        np.concatenate([yin.lat, yang.lat], axis=0),
        grtyp="U",
        attrs={
            "yin_ny": yin.ny,
            "yin_pole": yin_pole,
            "yang_pole": yang_pole,
        },
    )
    dst = grids.global_latlon(dlon=15.0, dlat=15.0)
    timings: dict = {}
    out = regrid_u_panels(src, field, dst, method="nearest", timings=timings)
    assert timings.get("merge") == "maskyy"
    assert np.isfinite(out).sum() > 10
    yin_panel = y_panel_from_u(yin.lon, yin.lat, src.attrs, yin_pole)
    yin_panel.x_axis = yin.x_axis
    yin_panel.y_axis = yin.y_axis
    yang_owned = maskyy_ownership(dst, yin_panel)
    bothish = np.isfinite(out)
    # Yin-priority: MaskYY yin-owned cells keep the yin constant.
    assert (bothish & ~yang_owned & np.isclose(out, 10.0)).sum() > 0
    # Yang-owned cells that both panels cover take yang's constant.
    yang_pick = bothish & yang_owned & np.isclose(out, 20.0)
    assert yang_pick.sum() > 0, f"yang_pick={yang_pick.sum()} yang_owned={yang_owned.sum()}"


def test_maskyy_fallback_without_poles_uses_kd():
    yin = grids.latlon(np.linspace(-120.0, -60.0, 21), np.linspace(20.0, 60.0, 15))
    yang = grids.latlon(np.linspace(60.0, 120.0, 21), np.linspace(-40.0, 0.0, 15))
    field = np.concatenate(
        [_smooth(yin.lon, yin.lat), _smooth(yang.lon, yang.lat)], axis=0
    )
    src = Grid(
        np.concatenate([yin.lon, yang.lon], axis=0),
        np.concatenate([yin.lat, yang.lat], axis=0),
        grtyp="U",
        attrs={"yin_ny": yin.ny},
    )
    dst = grids.global_latlon(dlon=20.0, dlat=20.0)
    timings: dict = {}
    out = regrid_u_panels(src, field, dst, method="bilinear", timings=timings)
    assert timings.get("merge") == "closer_kd"
    assert np.isfinite(out).sum() > 5


def test_from_yin_yang_with_poles_uses_maskyy():
    yin, yin_pole, _, _ = _full_yin_panel(ni=36, nj=25)
    yang, yang_pole = _yang_companion(ni=yin.nx, nj=17)
    dst = grids.global_latlon(dlon=20.0, dlat=20.0)
    yin.attrs["yin_pole"] = yin_pole
    yang.attrs["yang_pole"] = yang_pole
    field = np.concatenate(
        [_smooth(yin.lon, yin.lat), _smooth(yang.lon, yang.lat)], axis=0
    )
    rg = Regridder.from_yin_yang(yin, yang, dst, method="nearest", extrap="undef")
    out = rg(field)
    assert out.shape == dst.shape
    assert np.isfinite(out).mean() > 0.2
