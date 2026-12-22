"""Dataset multi-var apply (A8) + resolve_var_workers."""
from __future__ import annotations

import pytest


import numpy as np
import xarray as xr

from aether import Regridder, grids
from aether.regridder import resolve_var_workers

pytestmark = pytest.mark.h0

def test_resolve_var_workers_env(monkeypatch):
    monkeypatch.setenv("AETHER_APPLY_VAR_WORKERS", "3")
    assert resolve_var_workers(10) == 3
    assert resolve_var_workers(10, explicit=1) == 1
    monkeypatch.delenv("AETHER_APPLY_VAR_WORKERS", raising=False)
    assert resolve_var_workers(1) == 1


def test_dataset_var_workers_matches_serial():
    src = grids.global_latlon(dlon=2.0, dlat=2.0)
    dst = grids.global_latlon(dlon=4.0, dlat=4.0)
    rng = np.random.default_rng(0)
    ds = xr.Dataset(
        {
            f"v{i}": (("level", "y", "x"), rng.standard_normal((4, src.ny, src.nx)))
            for i in range(6)
        },
        coords={"lon": (("y", "x"), src.lon), "lat": (("y", "x"), src.lat)},
        attrs={"grtyp": "L"},
    )
    # Force grid from lon/lat
    from aether.grid import Grid

    g_in = Grid(src.lon, src.lat, grtyp="L")
    g_out = Grid(dst.lon, dst.lat, grtyp="L")
    serial = Regridder(g_in, g_out, method="bilinear", extrap="undef", var_workers=1)
    parallel = Regridder(
        g_in, g_out, method="bilinear", extrap="undef", var_workers=4, weights=serial.weights
    )
    out_s = serial(ds)
    out_p = parallel(ds)
    assert list(out_s.data_vars) == list(out_p.data_vars)
    for name in out_s.data_vars:
        np.testing.assert_allclose(
            out_s[name].values, out_p[name].values, equal_nan=True
        )
