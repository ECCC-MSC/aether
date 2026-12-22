"""P0 typed errors, weight sanity, fail-loud Dataset remap."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from aether import (
    AetherError,
    ExtrapAbort,
    GridError,
    MethodError,
    Regridder,
    WeightError,
    grids,
)
from aether import registry
from aether.build import build_weights
from aether.grid import Grid
from aether.weights import Weights

pytestmark = pytest.mark.h0

def test_error_hierarchy():
    assert issubclass(GridError, AetherError)
    assert issubclass(MethodError, AetherError)
    assert issubclass(WeightError, AetherError)
    assert issubclass(ExtrapAbort, AetherError)
    assert isinstance(GridError("x"), AetherError)


def test_error_context_in_str():
    exc = GridError("missing axes", grtyp="E")
    assert "missing axes" in str(exc)
    assert "grtyp='E'" in str(exc)
    assert exc.grtyp == "E"


def test_weights_length_mismatch():
    with pytest.raises(WeightError, match="length mismatch"):
        Weights(
            row=np.array([0], dtype=np.int64),
            col=np.array([0, 1], dtype=np.int64),
            weight=np.array([1.0]),
            n_src=2,
            n_dst=1,
        )


def test_weights_unpaired_cosa():
    with pytest.raises(WeightError, match="cosa and sina"):
        Weights(
            row=np.array([0], dtype=np.int64),
            col=np.array([0], dtype=np.int64),
            weight=np.array([1.0]),
            n_src=1,
            n_dst=1,
            cosa=np.array([1.0]),
        )


def test_weights_strict_bounds(monkeypatch):
    bad = dict(
        row=np.array([5], dtype=np.int64),
        col=np.array([0], dtype=np.int64),
        weight=np.array([1.0]),
        n_src=2,
        n_dst=2,
    )
    Weights(**bad)  # allowed without strict
    monkeypatch.setenv("AETHER_STRICT", "1")
    with pytest.raises(WeightError, match="row indices"):
        Weights(**bad)


def test_weights_strict_nonfinite(monkeypatch):
    monkeypatch.setenv("AETHER_STRICT", "1")
    with pytest.raises(WeightError, match="non-finite"):
        Weights(
            row=np.array([0], dtype=np.int64),
            col=np.array([0], dtype=np.int64),
            weight=np.array([np.nan]),
            n_src=1,
            n_dst=1,
        )


def test_registry_unknown_grtyp():
    with pytest.raises(GridError, match="no grid handler"):
        registry.get("??")


def test_extrap_abort_outside():
    lon = np.linspace(0, 40, 9)
    lat = np.linspace(0, 40, 9)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    src = Grid(lon2d, lat2d, grtyp="L", x_axis=lon, y_axis=lat)
    dst = grids.global_latlon(dlon=20.0, dlat=20.0)
    with pytest.raises(ExtrapAbort):
        build_weights(src, dst, method="bilinear", extrap="abort")


def test_dataset_remap_fail_loud():
    """Explicit ``variables=`` still fails loud; default auto-select skips BAD (#35)."""
    src = grids.global_latlon(dlon=20.0, dlat=20.0)
    dst = grids.global_latlon(dlon=40.0, dlat=40.0)
    good = np.cos(np.deg2rad(src.lat)) * np.sin(np.deg2rad(src.lon))
    bad = np.zeros((3, 4), dtype=np.float64)
    ds = xr.Dataset(
        {
            "TT": (("y", "x"), good),
            "BAD": (("a", "b"), bad),
        },
        coords={"lon": (("y", "x"), src.lon), "lat": (("y", "x"), src.lat)},
        attrs={"grtyp": "L"},
    )
    rg = Regridder(src, dst, method="bilinear", extrap="undef")
    out = rg(ds)
    assert "TT" in out and "BAD" not in out
    with pytest.raises(MethodError, match="BAD") as ei:
        rg(ds, variables=["TT", "BAD"])
    assert "failed to regrid" in str(ei.value)
