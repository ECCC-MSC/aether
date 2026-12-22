"""H0: UV2WD / WD2UV on stacked Yin-Yang grtyp U."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from aether import MethodError, Regridder
from aether.grid import Grid
from aether.grids._from_dataset import harvest_cf_fst_attrs
from aether.grids.u import y_panel_from_u
from aether.rpn_grids import rotated_egrid_to_lonlat, wrap_longitude
from aether.uv import apply_uv_interpuv, apply_uv_interpuv_to_u, uv2wd, wd2uv
from aether.build import build_weights

pytestmark = pytest.mark.h0

_YIN_POLE = (0.0, 0.0, 0.0, -90.0)
_YANG_POLE = (0.0, -90.0, 0.0, 0.0)


def _panel(pole, *, ni: int = 21, nj: int = 11) -> tuple[np.ndarray, np.ndarray]:
    xlat1, xlon1, xlat2, xlon2 = pole
    ax = np.linspace(-20.0, 20.0, ni)
    ay = np.linspace(-10.0, 10.0, nj)
    lat, lon = rotated_egrid_to_lonlat(xlat1, xlon1, xlat2, xlon2, ay, ax)
    return wrap_longitude(np.asarray(lon, dtype=np.float64)), np.asarray(lat, dtype=np.float64)


def _stacked_u() -> Grid:
    lon_y, lat_y = _panel(_YIN_POLE)
    lon_a, lat_a = _panel(_YANG_POLE)
    return Grid(
        np.concatenate([lon_y, lon_a], axis=0),
        np.concatenate([lat_y, lat_a], axis=0),
        grtyp="U",
        attrs={
            "subgrids": 2,
            "yin_ny": lon_y.shape[0],
            "yin_pole": _YIN_POLE,
            "yang_pole": _YANG_POLE,
        },
    )


def test_u_uv2wd_wd2uv_roundtrip():
    g = _stacked_u()
    uu = np.cos(np.deg2rad(g.lat))
    vv = np.sin(np.deg2rad(g.lon))
    spd, direction = uv2wd(g, uu, vv, g.lat, g.lon)
    assert spd.shape == uu.shape
    assert direction.shape == vv.shape
    uu2, vv2 = wd2uv(g, spd, direction, g.lat, g.lon)
    np.testing.assert_allclose(uu2, uu, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(vv2, vv, rtol=1e-5, atol=1e-5)


def test_u_uv2wd_wd2uv_leading_dim():
    g = _stacked_u()
    uu = np.cos(np.deg2rad(g.lat))
    vv = np.sin(np.deg2rad(g.lon))
    uu3 = np.stack([uu, 2.0 * uu], axis=0)
    vv3 = np.stack([vv, 2.0 * vv], axis=0)
    spd, direction = uv2wd(g, uu3, vv3, g.lat, g.lon)
    assert spd.shape == uu3.shape
    assert direction.shape == vv3.shape
    uu4, vv4 = wd2uv(g, spd, direction, g.lat, g.lon)
    np.testing.assert_allclose(uu4, uu3, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(vv4, vv3, rtol=1e-5, atol=1e-5)


def test_u_uv2wd_requires_panel_metadata():
    g = _stacked_u()
    missing_poles = Grid(
        g.lon, g.lat, grtyp="U", attrs={"yin_ny": g.attrs["yin_ny"], "subgrids": 2}
    )
    with pytest.raises(MethodError, match="yin_ny, yin_pole, yang_pole"):
        uv2wd(
            missing_poles,
            np.ones(g.shape),
            np.zeros(g.shape),
            g.lat,
            g.lon,
        )
    missing_ny = Grid(
        g.lon,
        g.lat,
        grtyp="U",
        attrs={"yin_pole": _YIN_POLE, "yang_pole": _YANG_POLE, "subgrids": 2},
    )
    with pytest.raises(MethodError, match="yin_ny, yin_pole, yang_pole"):
        wd2uv(
            missing_ny,
            np.ones(g.shape),
            np.zeros(g.shape),
            g.lat,
            g.lon,
        )


def test_harvest_yin_ny_from_rotated_pole_yin():
    ny, nx, yin_ny = 10, 8, 4
    ds = xr.Dataset(
        {
            "rotated_pole_yin": xr.DataArray(
                0,
                attrs={
                    "fst_xlat1": 0.0,
                    "fst_xlon1": 0.0,
                    "fst_xlat2": 0.0,
                    "fst_xlon2": -90.0,
                    "fst_y_slice_stop": yin_ny,
                },
            ),
            "rotated_pole_yang": xr.DataArray(
                0,
                attrs={
                    "fst_xlat1": 0.0,
                    "fst_xlon1": -90.0,
                    "fst_xlat2": 0.0,
                    "fst_xlon2": 0.0,
                    "fst_y_slice_start": yin_ny,
                    "fst_y_slice_stop": ny,
                },
            ),
        },
        coords={
            "lon": (("y", "x"), np.zeros((ny, nx))),
            "lat": (("y", "x"), np.zeros((ny, nx))),
        },
        attrs={"grtyp": "U"},
    )
    attrs = harvest_cf_fst_attrs(ds)
    assert attrs["yin_ny"] == yin_ny
    assert attrs["yin_pole"] == _YIN_POLE
    assert attrs["yang_pole"] == _YANG_POLE
    g = Grid.from_dataset(ds)
    assert g.grtyp == "U"
    assert g.attrs["yin_ny"] == yin_ny


def test_l_to_u_apply_uv_matches_panel_interpuv():
    """Non-U→U must equal full InterpUV per dest panel (georef yyout=1)."""
    dst_u = _stacked_u()
    yin_ny = int(dst_u.attrs["yin_ny"])
    # Coarse L covering both panels.
    lon1d = np.linspace(-40.0, 40.0, 41)
    lat1d = np.linspace(-25.0, 25.0, 31)
    lon, lat = np.meshgrid(lon1d, lat1d, indexing="xy")
    src = Grid(lon, lat, grtyp="L", attrs={})
    uu = np.cos(np.deg2rad(src.lat))
    vv = 0.5 * np.sin(np.deg2rad(src.lon))

    rg = Regridder(src, dst_u, method="bilinear", extrap="undef")
    u_out, v_out = rg.apply_uv(uu, vv, mode="interpuv")
    assert u_out.shape == dst_u.shape
    assert v_out.shape == dst_u.shape

    yin = y_panel_from_u(
        dst_u.lon[:yin_ny], dst_u.lat[:yin_ny], dst_u.attrs, _YIN_POLE
    )
    yang = y_panel_from_u(
        dst_u.lon[yin_ny:], dst_u.lat[yin_ny:], dst_u.attrs, _YANG_POLE
    )
    w_yin = build_weights(src, yin, "bilinear", extrap="undef")
    w_yang = build_weights(src, yang, "bilinear", extrap="undef")
    uy, vy = apply_uv_interpuv(w_yin, src, yin, uu, vv)
    ua, va = apply_uv_interpuv(w_yang, src, yang, uu, vv)
    expect_u = np.concatenate([uy, ua], axis=0)
    expect_v = np.concatenate([vy, va], axis=0)
    np.testing.assert_allclose(u_out, expect_u, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(v_out, expect_v, rtol=0.0, atol=0.0)

    # Stacked-U SpMV + WD2UV must differ from panel InterpUV (seam / frame).
    w_stacked = build_weights(src, dst_u, "bilinear", extrap="undef")
    u_bad, v_bad = apply_uv_interpuv(w_stacked, src, dst_u, uu, vv)
    assert not np.allclose(u_out, u_bad, rtol=0.0, atol=1e-6) or not np.allclose(
        v_out, v_bad, rtol=0.0, atol=1e-6
    )


def test_apply_uv_interpuv_to_u_rejects_u_source():
    g = _stacked_u()
    with pytest.raises(MethodError, match="non-U sources"):
        apply_uv_interpuv_to_u(
            g, g, np.ones(g.shape), np.zeros(g.shape), method="bilinear"
        )


def test_l_to_u_apply_uv_weightindex_unsupported():
    dst_u = _stacked_u()
    lon1d = np.linspace(-40.0, 40.0, 21)
    lat1d = np.linspace(-25.0, 25.0, 15)
    lon, lat = np.meshgrid(lon1d, lat1d, indexing="xy")
    src = Grid(lon, lat, grtyp="L", attrs={})
    rg = Regridder(src, dst_u, method="bilinear", extrap="undef")
    with pytest.raises(MethodError, match="weightindex"):
        rg.apply_uv(np.ones(src.shape), np.zeros(src.shape), mode="weightindex")
