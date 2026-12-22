"""Issue #18: crude bounds AABB vs intersects_lonlat_bbox on rotated E/Z."""

from __future__ import annotations

import numpy as np
import pytest

from aether.grid import Grid
from aether.rpn_grids import rotated_egrid_to_lonlat, wrap_longitude

pytestmark = pytest.mark.h0

_TILTED = (60.0, -100.0, 0.0, -10.0)


def _regional_rotated_z(
    ax: np.ndarray,
    ay: np.ndarray,
    *,
    poles: tuple[float, float, float, float] = _TILTED,
) -> Grid:
    xlat1, xlon1, xlat2, xlon2 = poles
    lat, lon = rotated_egrid_to_lonlat(xlat1, xlon1, xlat2, xlon2, ay, ax)
    return Grid(
        wrap_longitude(np.asarray(lon, dtype=np.float64)),
        np.asarray(lat, dtype=np.float64),
        grtyp="Z",
        attrs={
            "xlat1": xlat1,
            "xlon1": xlon1,
            "xlat2": xlat2,
            "xlon2": xlon2,
            "ni": int(ax.size),
            "nj": int(ay.size),
            "ig1": 1,
            "ig2": 2,
            "ig3": 3,
            "ig4": 4,
        },
        x_axis=np.asarray(ax, dtype=np.float64),
        y_axis=np.asarray(ay, dtype=np.float64),
    )


def _aabb_contains(
    west: float, south: float, east: float, north: float, lon: float, lat: float
) -> bool:
    """Naive geographic AABB (no dateline); matches crude bounds use."""
    return west <= lon <= east and south <= lat <= north


def test_intersects_lonlat_bbox_l_sanity():
    g = Grid.from_rpn(
        "L",
        11,
        6,
        lon0=-80.0,
        lat0=40.0,
        dlon=2.0,
        dlat=2.0,
    )
    assert g.intersects_lonlat_bbox(-75.0, 42.0, -70.0, 48.0)
    assert not g.intersects_lonlat_bbox(10.0, -40.0, 20.0, -30.0)


def test_rotated_e_crude_aabb_false_exclude_or_include():
    """Crude bounds() AABB is unsafe; intersects_lonlat_bbox matches projectors."""
    # Wide rotated window: footprint unwrap spans >180° and ring undersamples
    # geographic north vs interior mesh (GenPhysX-style residual).
    ax = np.linspace(-30.0, 200.0, 116)
    ay = np.linspace(10.0, 50.0, 41)
    g = _regional_rotated_z(ax, ay)
    west, south, east, north = g.bounds()
    lon_span = east - west
    assert lon_span > 180.0

    ii = np.linspace(0.0, g.nx - 1, 30)
    jj = np.linspace(0.0, g.ny - 1, 30)
    ii2, jj2 = np.meshgrid(ii, jj, indexing="xy")
    lon_m, lat_m = g.xy_to_ll(ii2, jj2)
    lon_m = np.asarray(lon_m, dtype=np.float64).ravel()
    lat_m = np.asarray(lat_m, dtype=np.float64).ravel()
    mesh_north = float(np.nanmax(lat_m))
    assert mesh_north > north + 0.5

    # False exclude: tile around northernmost mesh sample above crude north.
    k = int(np.nanargmax(lat_m))
    tw, te = float(lon_m[k] - 0.25), float(lon_m[k] + 0.25)
    ts, tn = float(lat_m[k] - 0.05), float(lat_m[k] + 0.05)
    assert not _aabb_contains(west, south, east, north, lon_m[k], lat_m[k])
    assert g.intersects_lonlat_bbox(tw, ts, te, tn)

    # False include: midpoint of crude lon AABB often outside the footprint.
    mid_lon = 0.5 * (west + east)
    mid_lat = 0.5 * (south + north)
    di, dj = g.ll_to_xy(np.array([mid_lon]), np.array([mid_lat]))
    in_grid = (
        np.isfinite(di[0])
        and np.isfinite(dj[0])
        and 0.0 <= float(di[0]) < g.nx
        and 0.0 <= float(dj[0]) < g.ny
    )
    if not in_grid and _aabb_contains(west, south, east, north, mid_lon, mid_lat):
        assert not g.intersects_lonlat_bbox(
            mid_lon - 0.5, mid_lat - 0.5, mid_lon + 0.5, mid_lat + 0.5
        )

    # Interior mesh centre must hit.
    k = lon_m.size // 2
    assert g.intersects_lonlat_bbox(
        float(lon_m[k] - 0.5),
        float(lat_m[k] - 0.5),
        float(lon_m[k] + 0.5),
        float(lat_m[k] + 0.5),
    )
