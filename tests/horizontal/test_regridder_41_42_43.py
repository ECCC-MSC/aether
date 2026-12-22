"""Regridder Dataset FST adopt (#41), UV level chunk (#42), yin-yang empty (#43)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import xarray as xr

from aether import Regridder, grids
from aether.errors import MethodError
from aether.grid import Grid

pytestmark = pytest.mark.h0


def _src_dst():
    src = grids.global_latlon(
        lon_min=-30.0, lon_max=30.0, lat_min=20.0, lat_max=60.0, dlon=4.0, dlat=4.0
    )
    dst = grids.global_latlon(
        lon_min=-28.0, lon_max=28.0, lat_min=22.0, lat_max=58.0, dlon=4.0, dlat=4.0
    )
    dst = Grid(
        dst.lon,
        dst.lat,
        grtyp="L",
        attrs={
            **dict(dst.attrs),
            "ig1": 111,
            "ig2": 222,
            "ig3": 333,
            "ig4": 444,
            "ni": int(dst.nx),
            "nj": int(dst.ny),
        },
        x_axis=dst.x_axis,
        y_axis=dst.y_axis,
    )
    return src, dst


def test_regrid_dataset_adopts_dst_fst_tags():
    """#41: output tip-tac / meta describe destination, not source."""
    src, dst = _src_dst()
    tt = np.cos(np.deg2rad(src.lat)) * np.sin(np.deg2rad(src.lon))
    ds = xr.Dataset(
        {
            "TT": (
                ("y", "x"),
                tt,
                {
                    "fst_nomvar": "TT",
                    "fst_ig1": 68839,
                    "fst_ig2": 90098,
                    "fst_ig3": 1,
                    "fst_ig4": 0,
                    "fst_grtyp": "Z",
                },
            )
        },
        coords={"lon": (("y", "x"), src.lon), "lat": (("y", "x"), src.lat)},
        attrs={
            "grtyp": "Z",
            "fst_meta_records": json.dumps(
                [{"nomvar": ">>", "ni": 1801, "nj": 1}, {"nomvar": "^^", "ni": 1, "nj": 1251}]
            ),
            "fst_ig1": 68839,
            "fst_ig2": 90098,
        },
    )
    rg = Regridder(src, dst, method="bilinear", extrap="undef")
    out = rg(ds)
    assert "fst_meta_records" not in out.attrs
    assert out.attrs["grtyp"] == "L"
    assert int(out.attrs["ig1"]) == 111
    assert int(out.attrs["ig2"]) == 222
    assert int(out.attrs["fst_ig1"]) == 111
    assert int(out.attrs["fst_ig2"]) == 222
    assert out.attrs["fst_grtyp"] == "L"
    assert int(out.attrs["ni"]) == int(dst.nx)
    assert int(out.attrs["nj"]) == int(dst.ny)
    assert int(out["TT"].attrs["fst_ig1"]) == 111
    assert int(out["TT"].attrs["fst_ig2"]) == 222
    assert out["TT"].attrs["fst_grtyp"] == "L"
    assert out["TT"].attrs.get("fst_nomvar") == "TT"
    assert out["TT"].attrs.get("fst_ig1") != 68839


def test_uv_level_chunk_matches_full_cube(monkeypatch):
    """#42: AETHER_UV_LEVEL_CHUNK slabs bit-match full apply_uv."""
    src, dst = _src_dst()
    rg = Regridder(src, dst, method="bilinear", extrap="undef")
    uu0 = np.cos(np.deg2rad(src.lat)) * np.sin(np.deg2rad(src.lon))
    vv0 = np.sin(np.deg2rad(src.lat))
    uu = np.stack([uu0, 2.0 * uu0, -0.5 * uu0, 0.25 * uu0], axis=0)
    vv = np.stack([vv0, 2.0 * vv0, -0.5 * vv0, 0.25 * vv0], axis=0)

    monkeypatch.setenv("AETHER_UV_LEVEL_CHUNK", "999")
    u_full, v_full = rg.apply_uv(uu, vv, mode="interpuv")

    monkeypatch.setenv("AETHER_UV_LEVEL_CHUNK", "1")
    u1, v1 = rg.apply_uv(uu, vv, mode="interpuv")
    both = np.isfinite(u_full) & np.isfinite(u1)
    assert both.mean() > 0.8
    np.testing.assert_allclose(u_full[both], u1[both], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(v_full[both], v1[both], atol=0.0, rtol=0.0)

    monkeypatch.setenv("AETHER_UV_LEVEL_CHUNK", "2")
    u2, v2 = rg.apply_uv(uu, vv, mode="interpuv")
    both2 = np.isfinite(u_full) & np.isfinite(u2)
    np.testing.assert_allclose(u_full[both2], u2[both2], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(v_full[both2], v2[both2], atol=0.0, rtol=0.0)

    ds = xr.Dataset(
        {
            "UU": (("vertical", "y", "x"), uu, {"fst_nomvar": "UU"}),
            "VV": (("vertical", "y", "x"), vv, {"fst_nomvar": "VV"}),
        },
        coords={"lon": (("y", "x"), src.lon), "lat": (("y", "x"), src.lat)},
    )
    monkeypatch.setenv("AETHER_UV_LEVEL_CHUNK", "1")
    out = rg(ds)
    both_ds = np.isfinite(out["UU"].values) & np.isfinite(u1)
    np.testing.assert_allclose(
        out["UU"].values[both_ds], u1[both_ds], atol=0.0, rtol=0.0
    )


def test_from_yin_yang_single_panel_raises():
    """#43: single panel through stacked-U remapper raises, not empty Dataset."""
    yin = grids.latlon(np.linspace(-120.0, -60.0, 31), np.linspace(20.0, 60.0, 21))
    yang = grids.latlon(np.linspace(60.0, 120.0, 31), np.linspace(-40.0, 0.0, 21))
    dst = grids.global_latlon(
        lon_min=-150.0, lon_max=150.0, lat_min=-50.0, lat_max=70.0, dlon=10.0, dlat=10.0
    )
    rg = Regridder.from_yin_yang(yin, yang, dst, method="bilinear", extrap="undef")
    yin_ds = xr.Dataset(
        {
            "AirTemp": (
                ("y", "x"),
                np.cos(np.deg2rad(yin.lat)) * np.sin(np.deg2rad(yin.lon)),
            )
        },
        coords={"lon": (("y", "x"), yin.lon), "lat": (("y", "x"), yin.lat)},
    )
    with pytest.raises(MethodError, match="stacked U|single panel"):
        rg(yin_ds)

    field_u = np.concatenate(
        [
            np.cos(np.deg2rad(yin.lat)) * np.sin(np.deg2rad(yin.lon)),
            np.cos(np.deg2rad(yang.lat)) * np.sin(np.deg2rad(yang.lon)),
        ],
        axis=0,
    )
    out = rg(field_u)
    assert out.shape == dst.shape
