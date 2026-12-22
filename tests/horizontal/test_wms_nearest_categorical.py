"""WMS-style dest + categorical nearest (H0).

Dest is a 2D lon/lat mesh like GetMap (linspace endpoints, row0=north),
constructed the way cmc-data-server does: Grid(lon=2d, lat=2d, grtyp="L")
with no x_axis/y_axis.

Oracle: containing-cell on a regular L source (round fractional index from
src.ll_to_xy, which is what ezscint nearest is supposed to be).
"""

from __future__ import annotations

import numpy as np
import pytest

from aether import Grid, Regridder, grids

pytestmark = pytest.mark.h0

NINJO_EDGES = np.array(
    [0.2, 1, 2, 4, 8, 12, 16, 20, 25, 30, 40, 50, 75, 100, 150, 200],
    dtype=np.float64,
)


def _wms_dest(west, south, east, north, width=64, height=64) -> Grid:
    xs = np.linspace(west, east, width)
    ys = np.linspace(north, south, height)
    lon, lat = np.meshgrid(xs, ys)
    return Grid(lon=lon, lat=lat, grtyp="L")


def test_nearest_wms_dest_matches_containing_cell_on_checkerboard():
    src = grids.latlon(
        np.linspace(-110.0, -50.0, 241),
        np.linspace(35.0, 65.0, 121),
    )
    field = ((np.arange(src.ny)[:, None] + np.arange(src.nx)[None, :]) % 2).astype(
        np.float64
    )
    field = np.where(field > 0, 25.0, 1.0)
    dst = _wms_dest(-100.0, 40.0, -60.0, 60.0, 64, 64)
    out = np.asarray(
        Regridder(src, dst, method="nearest", extrap="undef")(field), dtype=np.float64
    )
    fx, fy = src.ll_to_xy(dst.lon, dst.lat)
    ix = np.clip(np.rint(fx), 0, src.nx - 1).astype(np.int64)
    iy = np.clip(np.rint(fy), 0, src.ny - 1).astype(np.int64)
    truth = field[iy, ix]
    finite = np.isfinite(out) & np.isfinite(truth)
    disagree = finite & (out != truth)
    pct = 100.0 * float(disagree.mean())
    assert pct == 0.0, f"nearest vs containing-cell disagree {pct:.2f}%"


def test_nearest_wms_dest_ninjo_bins_match_containing_cell():
    src = grids.latlon(
        np.linspace(-110.0, -50.0, 241),
        np.linspace(35.0, 65.0, 121),
    )
    rng = np.random.default_rng(0)
    field = rng.uniform(0.0, 80.0, size=src.shape)
    dst = _wms_dest(-100.0, 40.0, -60.0, 60.0, 64, 64)
    out = np.asarray(
        Regridder(src, dst, method="nearest", extrap="undef")(field), dtype=np.float64
    )
    fx, fy = src.ll_to_xy(dst.lon, dst.lat)
    ix = np.clip(np.rint(fx), 0, src.nx - 1).astype(np.int64)
    iy = np.clip(np.rint(fy), 0, src.ny - 1).astype(np.int64)
    truth = field[iy, ix]
    b_out = np.digitize(out, NINJO_EDGES)
    b_truth = np.digitize(truth, NINJO_EDGES)
    pct = 100.0 * float((b_out != b_truth).mean())
    assert pct == 0.0, f"NINJO class disagree {pct:.2f}%"
