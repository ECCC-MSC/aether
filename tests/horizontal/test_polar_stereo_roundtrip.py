"""Polar stereographic (N/S) index round-trip and dgrw convention.

``ps_ll_to_xy`` consumes librmn ``dgrw``. CF files also advertise
``straight_vertical_longitude_from_pole``, which is *not* the same angle
(``dgrw = -(svl + 90)``); mixing them rotates the grid and silently shifts
every remapped field.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from aether.grid import Grid
from aether.rpn_grids import ps_ll_to_xy

pytestmark = pytest.mark.h0


# RDPS-like north polar stereographic: 77x57, pole at (41, 41), 190.5 km at 60N.
NI, NJ = 77, 57
PI, PJ, D60, DGRW = 41.0, 41.0, 190500.0, 21.0
SVL = -(DGRW + 90.0)  # = -111.0, the CF straight-vertical longitude


def _ps_lonlat() -> tuple[np.ndarray, np.ndarray]:
    ii = np.arange(1, NI + 1, dtype=np.float64)
    jj = np.arange(1, NJ + 1, dtype=np.float64)
    i2d, j2d = np.meshgrid(ii, jj, indexing="xy")
    from aether.rpn_grids import _ps_llfxy

    lat, lon = _ps_llfxy(i2d - PI, j2d - PJ, D60, DGRW, 1)
    return lon, lat


def _dataset(pole_attrs: dict) -> xr.Dataset:
    lon, lat = _ps_lonlat()
    return xr.Dataset(
        {"polar_stereo": ((), 0, pole_attrs)},
        coords={
            "lon": (("y", "x"), lon),
            "lat": (("y", "x"), lat),
        },
        attrs={"grtyp": "N", "ni": NI, "nj": NJ},
    )


def test_ps_ll_to_xy_inverts_latlon_from_ps():
    """Forward projection then inverse must return the identity index field."""
    lon, lat = _ps_lonlat()
    fx, fy = ps_ll_to_xy(lat, lon, pi=PI, pj=PJ, d60=D60, dlon=DGRW, grtyp="N")

    ix = np.broadcast_to(np.arange(NI, dtype=float), (NJ, NI))
    iy = np.broadcast_to(np.arange(NJ, dtype=float)[:, None], (NJ, NI))
    assert np.abs(fx - ix).max() < 1e-9
    assert np.abs(fy - iy).max() < 1e-9


def test_from_dataset_prefers_fst_dgrw_over_cf_vertical_longitude():
    ds = _dataset(
        {
            "grid_mapping_name": "polar_stereographic",
            "straight_vertical_longitude_from_pole": SVL,
            "fst_pi": PI,
            "fst_pj": PJ,
            "fst_d60": D60,
            "fst_dgrw": DGRW,
        }
    )
    grid = Grid.from_dataset(ds)
    assert grid.attrs["ps_dlon"] == pytest.approx(DGRW)

    fx, fy = grid.ll_to_xy(grid.lon, grid.lat)
    ix = np.broadcast_to(np.arange(NI, dtype=float), (NJ, NI))
    iy = np.broadcast_to(np.arange(NJ, dtype=float)[:, None], (NJ, NI))
    assert np.abs(fx - ix).max() < 1e-6
    assert np.abs(fy - iy).max() < 1e-6


def test_from_dataset_derives_dgrw_when_only_cf_attr_present():
    ds = _dataset(
        {
            "grid_mapping_name": "polar_stereographic",
            "straight_vertical_longitude_from_pole": SVL,
            "fst_pi": PI,
            "fst_pj": PJ,
            "fst_d60": D60,
        }
    )
    grid = Grid.from_dataset(ds)
    assert grid.attrs["ps_dlon"] == pytest.approx(DGRW)

    fx, fy = grid.ll_to_xy(grid.lon, grid.lat)
    ix = np.broadcast_to(np.arange(NI, dtype=float), (NJ, NI))
    assert np.abs(fx - ix).max() < 1e-6


def test_opposite_pole_is_out_of_bounds_without_warning():
    lat = np.array([-90.0, -89.0, 0.0])
    lon = np.array([0.0, 45.0, -75.0])
    with np.errstate(all="raise"):
        fx, fy = ps_ll_to_xy(lat, lon, pi=PI, pj=PJ, d60=D60, dlon=DGRW, grtyp="N")
    assert not np.isnan(fx).any()
    assert np.isinf(fx[0]) or fx[0] > NI
