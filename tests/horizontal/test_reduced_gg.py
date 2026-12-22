"""Reduced Gaussian (RG / N320) geometry + remapping tests."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from aether import (
    ReducedGGRegridder,
    Regridder,
    grids,
    interpolate_n320_to_latlon,
)
from aether.build import apply_weights, build_weights
from aether.grids._reduced_gg import (
    build_reduced_gg_grid,
    octahedral_pl_half,
    parse_reduced_gg_name,
)


@pytest.mark.h0
def test_parse_reduced_gg_name():
    assert parse_reduced_gg_name("N320") == ("N", 320)
    assert parse_reduced_gg_name("o96") == ("O", 96)


@pytest.mark.h0
def test_n320_geometry_size():
    g = grids.reduced_gaussian("N320")
    assert g.grtyp == "RG"
    assert g.size == 542_080
    assert int(g.attrs["N"]) == 320
    pl = np.asarray(g.attrs["pl"])
    assert pl.shape == (640,)
    assert int(pl.sum()) == 542_080
    assert int(pl[0]) == 18
    assert int(pl[320]) == 1280


@pytest.mark.h0
def test_n48_and_octahedral_sizes():
    n48 = grids.reduced_gaussian("N48")
    assert n48.size == 13_280
    o16 = grids.reduced_gaussian("O16")
    half = octahedral_pl_half(16)
    assert o16.size == int(2 * half.sum())
    # Octahedral: pl_j = 20+4j (pole→equator), mirrored → 4N(N+9) points.
    assert o16.size == 4 * 16 * (16 + 9)


@pytest.mark.h0
def test_reduced_gg_bilinear_smooth_field():
    """Analytic f=cos(lat)*sin(lon) remapped N16 → coarse L stays close."""
    src = grids.reduced_gaussian("N16")
    dst = grids.global_latlon(
        lon_min=0.0,
        lon_max=360.0,
        lat_min=-90.0,
        lat_max=90.0,
        dlon=5.0,
        dlat=5.0,
    )
    lon_s = np.asarray(src.lon, dtype=np.float64).ravel()
    lat_s = np.asarray(src.lat, dtype=np.float64).ravel()
    field = np.cos(np.deg2rad(lat_s)) * np.sin(np.deg2rad(lon_s))

    w = build_weights(src, dst, method="bilinear", extrap="undef")
    assert w.nnz > 0
    assert w.meta.get("backend") == "reduced_gg_bilinear"
    out = apply_weights(
        field.reshape(1, 1, -1),
        w,
        out_shape=(w.n_dst,),
        extrap_value=np.nan,
    ).reshape(dst.ny, dst.nx)

    lon_d = np.asarray(dst.lon, dtype=np.float64)
    lat_d = np.asarray(dst.lat, dtype=np.float64)
    expect = np.cos(np.deg2rad(lat_d)) * np.sin(np.deg2rad(lon_d))
    finite = np.isfinite(out)
    # Poles / sparse polar rows are hardest; require bulk agreement.
    assert finite.mean() > 0.9
    err = np.abs(out[finite] - expect[finite])
    assert float(np.nanpercentile(err, 95)) < 0.15
    assert float(np.nanmax(err)) < 0.6


@pytest.mark.h0
def test_reduced_gg_mojo_scipy_apply_parity():
    src = grids.reduced_gaussian("N16")
    dst = grids.global_latlon(
        lon_min=0.0, lon_max=360.0, lat_min=-80.0, lat_max=80.0, dlon=10.0, dlat=10.0
    )
    rng = np.random.default_rng(0)
    fields = rng.standard_normal((8, src.size)).astype(np.float64)
    w = build_weights(src, dst, method="bilinear", extrap="value", extrap_value=0.0)

    import os

    from aether import _mojo

    if not _mojo.available():
        pytest.skip("Mojo kernels unavailable")

    os.environ["AETHER_APPLY_BACKEND"] = "mojo"
    try:
        out_m = apply_weights(
            fields.reshape(fields.shape[0], 1, -1),
            w,
            out_shape=(w.n_dst,),
        )
    finally:
        os.environ.pop("AETHER_APPLY_BACKEND", None)

    os.environ["AETHER_APPLY_BACKEND"] = "scipy"
    try:
        out_s = apply_weights(
            fields.reshape(fields.shape[0], 1, -1),
            w,
            out_shape=(w.n_dst,),
        )
    finally:
        os.environ.pop("AETHER_APPLY_BACKEND", None)

    assert out_m.shape == out_s.shape
    assert float(np.max(np.abs(out_m - out_s))) <= 1e-12


@pytest.mark.h0
def test_interpolate_n320_helper_n16_smoke():
    """Use N16 stand-in so the colleague helper path is exercised quickly."""
    src = build_reduced_gg_grid("N16")
    time = np.arange(3)
    data = np.cos(np.deg2rad(np.asarray(src.lat).ravel()))
    cube = np.stack([data * (1.0 + 0.1 * t) for t in time], axis=0)
    ds = xr.Dataset(
        {"tt": (("time", "values"), cube)},
        coords={"time": time},
    )
    rg = ReducedGGRegridder.from_inventory(
        "N16", dlon=10.0, dlat=10.0, method="bilinear", extrap="undef"
    )
    out = rg(ds)
    assert "tt" in out
    assert out["tt"].dims == ("time", "lat", "lon")
    assert out["tt"].shape[0] == 3
    assert out.lon.size == 36
    assert out.lat.size == 19
    assert np.isfinite(out["tt"].values).mean() > 0.85


@pytest.mark.h0
def test_interpolate_n320_to_latlon_coords():
    """Default dest coords match the colleague post-process target family."""
    ds = xr.Dataset(
        {
            "x": (
                ("values",),
                np.ones(grids.reduced_gaussian("N16").size, dtype=np.float64),
            )
        }
    )
    out = interpolate_n320_to_latlon(
        ds, grid="N16", dlon=20.0, dlat=20.0, method="nearest"
    )
    assert float(out.lon.min()) == 0.0
    assert float(out.lon.max()) == 340.0
    assert float(out.lat.min()) == -90.0
    assert float(out.lat.max()) == 90.0


@pytest.mark.h0
def test_regridder_accepts_rg_source():
    src = grids.reduced_gaussian("N16")
    dst = grids.global_latlon(dlon=15.0, dlat=15.0, lon_min=0.0, lon_max=360.0)
    field = xr.DataArray(
        np.asarray(src.lat, dtype=np.float64).ravel().reshape(1, -1),
        dims=("y", "x"),
        name="f",
    )
    rg = Regridder(src, dst, method="nearest", extrap="value")
    out = rg(field)
    assert out.shape == (dst.ny, dst.nx) or out.shape == dst.shape

