"""Grid type constructors."""

from __future__ import annotations

import numpy as np
import pytest

from aether.grid import Grid, grids
from aether import registry
from aether.regridder import Regridder

pytestmark = pytest.mark.h0


def test_global_latlon_bounds():
    g = grids.global_latlon(dlon=1.0, dlat=1.0)
    assert g.grtyp == "L"
    assert float(g.lon.min()) >= -180.0
    assert float(g.lon.max()) < 180.0 + 1e-9


def test_from_rpn_A_B_G():
    a = Grid.from_rpn("A", 72, 36)
    b = Grid.from_rpn("B", 72, 36)
    g = Grid.from_rpn("G", 64, 32)
    assert a.shape == (36, 72)
    assert b.shape == (36, 72)
    assert g.shape[1] == 64


def test_from_rpn_E_identity():
    """Pure E uses analytic librmn spacing; identity poles → geographic = rotated."""
    from aether.grids._rotated import e_analytic_axes
    from aether.rpn_grids import wrap_longitude

    ni, nj = 37, 19
    ax, ay = e_analytic_axes(ni, nj)
    lon2d, lat2d = np.meshgrid(wrap_longitude(ax), ay, indexing="xy")
    g = Grid(
        lon2d,
        lat2d,
        grtyp="E",
        attrs={
            "xlat1": 0.0,
            "xlon1": 180.0,
            "xlat2": 0.0,
            "xlon2": 270.0,
            "ni": ni,
            "nj": nj,
        },
        x_axis=ax,
        y_axis=ay,
    )
    fx, fy = g.ll_to_xy(lon2d, lat2d)
    ii = np.arange(ni, dtype=np.float64)[None, :]
    jj = np.arange(nj, dtype=np.float64)[:, None]
    # wrap_longitude maps ax[-1]=360° → 0° (same geographic point as i=0).
    np.testing.assert_allclose(fx[:, :-1], np.broadcast_to(ii, g.shape)[:, :-1], atol=1e-6)
    np.testing.assert_allclose(fx[:, -1], 0.0, atol=1e-6)
    np.testing.assert_allclose(fy, np.broadcast_to(jj, g.shape), atol=1e-6)


def test_from_rpn_NS():
    n = Grid.from_rpn("N", 50, 50, ig1=25, ig2=25, ig3=5000, ig4=0)
    s = Grid.from_rpn("S", 50, 50, ig1=25, ig2=25, ig3=5000, ig4=0)
    assert n.shape == (50, 50)
    assert s.shape == (50, 50)
    assert np.nanmax(n.lat) > 0
    assert np.nanmin(s.lat) < 0
    assert all(k in n.attrs for k in ("ps_pi", "ps_pj", "ps_d60", "ps_dlon"))
    fx, fy = n.ll_to_xy(n.lon, n.lat)
    ii = np.arange(50)[None, :]
    jj = np.arange(50)[:, None]
    # Pole column can be singular in lon; ignore near-pole rows for lon-sensitive check.
    pole = n.lat > 89.5
    np.testing.assert_allclose(fx[~pole], np.broadcast_to(ii, n.shape)[~pole], atol=1e-5)
    np.testing.assert_allclose(fy[~pole], np.broadcast_to(jj, n.shape)[~pole], atol=1e-5)
    # Opposite hemisphere must fall outside the index window (no nearest-fill wedges).
    fx_s, fy_s = n.ll_to_xy(np.array([-120.0]), np.array([-40.0]))
    assert not (0.0 <= float(fx_s[0]) <= 49.0 and 0.0 <= float(fy_s[0]) <= 49.0)


def test_from_rpn_T_roundtrip():
    """T-grid (oblique stereo) identity: grid points map back to integer indices."""
    g = Grid.from_rpn("T", 21, 17, clat=45.0, clon=-100.0, d60=50_000.0)
    assert g.grtyp == "T"
    assert g.shape == (17, 21)
    fx, fy = g.ll_to_xy(g.lon, g.lat)
    ii = np.arange(21)[None, :]
    jj = np.arange(17)[:, None]
    np.testing.assert_allclose(fx, np.broadcast_to(ii, g.shape), atol=1e-5)
    np.testing.assert_allclose(fy, np.broadcast_to(jj, g.shape), atol=1e-5)


def test_from_rpn_lambert_regrid():
    """Lambert `!` identity indices + bilinear onto a regional L covering the domain."""
    src = Grid.from_rpn(
        "!",
        40,
        30,
        latin1=50.0,
        latin2=70.0,
        yaxislon=-100.0,
        xlat11=45.0,
        xlon11=-120.0,
        dx_km=25.0,
        dy_km=25.0,
    )
    assert src.grtyp == "!"
    fx, fy = src.ll_to_xy(src.lon, src.lat)
    np.testing.assert_allclose(fx, np.broadcast_to(np.arange(40)[None, :], src.shape), atol=1e-4)
    np.testing.assert_allclose(fy, np.broadcast_to(np.arange(30)[:, None], src.shape), atol=1e-4)

    field = np.cos(np.deg2rad(src.lat)) * np.sin(np.deg2rad(src.lon))
    # Regional dest covering the Lambert patch (not global — most cells would be undef)
    lon_min = float(np.nanmin(src.lon)) - 2.0
    lon_max = float(np.nanmax(src.lon)) + 2.0
    lat_min = float(np.nanmin(src.lat)) - 2.0
    lat_max = float(np.nanmax(src.lat)) + 2.0
    dst = grids.global_latlon(
        lon_min=lon_min, lon_max=lon_max, lat_min=lat_min, lat_max=lat_max, dlon=1.0, dlat=1.0
    )
    rg = Regridder(src, dst, method="bilinear", extrap="undef")
    out = rg(field)
    assert out.shape == dst.shape
    assert np.isfinite(out).sum() > 50


def test_decode_lambert_ig_from_fixture():
    """igaxg95-style gribtable lookup builds the same mesh as explicit kwargs."""
    from aether.gribtable import clear_gribtable_cache

    clear_gribtable_cache()
    explicit = Grid.from_rpn(
        "!",
        40,
        30,
        latin1=50.0,
        latin2=70.0,
        yaxislon=-100.0,
        yaxislat=45.0,
        xlat11=45.0,
        xlon11=-120.0,
        dx_km=25.0,
        dy_km=25.0,
    )
    from_ig = Grid.from_rpn("!", 40, 30, ig1=9001, ig2=0)
    np.testing.assert_allclose(from_ig.lon, explicit.lon, atol=1e-10)
    np.testing.assert_allclose(from_ig.lat, explicit.lat, atol=1e-10)
    fx, fy = from_ig.ll_to_xy(from_ig.lon, from_ig.lat)
    np.testing.assert_allclose(
        fx, np.broadcast_to(np.arange(40)[None, :], from_ig.shape), atol=1e-4
    )
    np.testing.assert_allclose(
        fy, np.broadcast_to(np.arange(30)[:, None], from_ig.shape), atol=1e-4
    )


def test_decode_lambert_unknown_ig_raises():
    from aether import GridError
    from aether.gribtable import clear_gribtable_cache

    clear_gribtable_cache()
    with pytest.raises(GridError, match="not found"):
        Grid.from_rpn("!", 10, 10, ig1=999999)


def test_yin_yang_stitch():
    yin = grids.latlon(np.linspace(-50, 50, 21), np.linspace(-20, 20, 11))
    yang = grids.latlon(np.linspace(100, 160, 21), np.linspace(-20, 20, 11))
    dst = grids.global_latlon(dlon=5.0, dlat=5.0)
    rg = Regridder.from_yin_yang(yin, yang, dst, method="nearest", extrap="value")
    assert rg.grid_in.grtyp == "U"
    assert rg.grid_in.ny == yin.ny + yang.ny
    field = np.ones(rg.grid_in.shape)
    out = rg(field)
    assert out.shape == dst.shape


def test_registry_known():
    assert "L" in registry.known()
    assert "Z" in registry.known()
    g = registry.get("L").from_rpn(10, 5, lon0=-180.0, lat0=-90.0, dlon=36.0, dlat=36.0)
    assert g.nx == 10


def test_registry_handlers_cover_known():
    for letter in registry.known():
        h = registry.get(letter)
        assert hasattr(h, "from_rpn")
        assert hasattr(h, "ll_to_xy")
        assert callable(h.family)
        assert isinstance(h.family(), str)


def _synthetic_o_mesh(ni: int = 24, nj: int = 18):
    """Mildly warped lon/lat mesh (ORCA-like 2D AX/AY)."""
    lon1d = np.linspace(-60.0, 20.0, ni)
    lat1d = np.linspace(30.0, 70.0, nj)
    lon, lat = np.meshgrid(lon1d, lat1d, indexing="xy")
    # Small curvilinear warp so cells stay simple quads.
    lon = lon + 0.15 * np.sin(np.deg2rad(lat))
    lat = lat + 0.1 * np.cos(np.deg2rad(lon))
    return lon, lat


def test_from_rpn_O_identity_and_regrid():
    lon, lat = _synthetic_o_mesh()
    nj, ni = lon.shape
    g = Grid.from_rpn("O", ni, nj, ax=lon, ay=lat)
    assert g.grtyp == "O"
    assert "O" in registry.known()
    assert registry.get("O").family() == "orca"
    fx, fy = g.ll_to_xy(g.lon, g.lat)
    ii = np.arange(ni, dtype=np.float64)[None, :]
    jj = np.arange(nj, dtype=np.float64)[:, None]
    # Interior points should recover indices (edges can miss cell search).
    interior = (slice(2, -2), slice(2, -2))
    assert np.isfinite(fx[interior]).mean() > 0.9
    np.testing.assert_allclose(
        fx[interior][np.isfinite(fx[interior])],
        np.broadcast_to(ii, g.shape)[interior][np.isfinite(fx[interior])],
        atol=5e-2,
    )
    np.testing.assert_allclose(
        fy[interior][np.isfinite(fy[interior])],
        np.broadcast_to(jj, g.shape)[interior][np.isfinite(fy[interior])],
        atol=5e-2,
    )

    field = np.cos(np.deg2rad(g.lat)) * np.sin(np.deg2rad(g.lon))
    dst = grids.global_latlon(
        lon_min=-55.0,
        lon_max=15.0,
        lat_min=35.0,
        lat_max=65.0,
        dlon=2.0,
        dlat=2.0,
    )
    out = Regridder(g, dst, method="bilinear", extrap="undef")(field)
    assert out.shape == dst.shape
    assert np.isfinite(out).sum() > 20


def test_from_rpn_X_matches_O_and_regrid():
    """2-D X reuses O WithinCell; same mesh must agree on ll_to_xy."""
    lon, lat = _synthetic_o_mesh()
    nj, ni = lon.shape
    gx = Grid.from_rpn("X", ni, nj, ax=lon, ay=lat)
    go = Grid.from_rpn("O", ni, nj, ax=lon, ay=lat)
    assert gx.grtyp == "X"
    assert "X" in registry.known()
    assert registry.get("X").family() == "positional"
    fx_x, fy_x = gx.ll_to_xy(gx.lon, gx.lat)
    fx_o, fy_o = go.ll_to_xy(go.lon, go.lat)
    both = np.isfinite(fx_x) & np.isfinite(fx_o)
    assert both.mean() > 0.85
    np.testing.assert_allclose(fx_x[both], fx_o[both], atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(fy_x[both], fy_o[both], atol=1e-12, rtol=0.0)

    field = np.cos(np.deg2rad(gx.lat)) * np.sin(np.deg2rad(gx.lon))
    dst = grids.global_latlon(
        lon_min=-55.0,
        lon_max=15.0,
        lat_min=35.0,
        lat_max=65.0,
        dlon=2.0,
        dlat=2.0,
    )
    out = Regridder(gx, dst, method="bilinear", extrap="undef")(field)
    assert out.shape == dst.shape
    assert np.isfinite(out).sum() > 20


def test_wms_tile_origin_spi_convention():
    g = grids.wms_tile(-100, 40, -60, 60, 256, 256, sample="origin", row0="north")
    assert g.shape == (256, 256)
    assert g.lon[0, 0] == pytest.approx(-100.0)
    assert g.lat[0, 0] == pytest.approx(60.0)
    assert g.lon[80, 80] == pytest.approx(-87.5)
    assert g.lat[80, 80] == pytest.approx(53.75)
    assert g.lon[0, -1] == pytest.approx(-60.15625)
    assert g.lat[-1, 0] == pytest.approx(40.0 + 20.0 / 256.0)
    assert g.attrs["wms_sample"] == "origin"
    assert g.x_axis is not None and g.y_axis is not None
    np.testing.assert_allclose(g.x_axis, g.lon[0, :])
    np.testing.assert_allclose(g.y_axis, g.lat[:, 0])


def test_wms_tile_default_is_origin():
    g = grids.wms_tile(-100, 40, -60, 60, 256, 256)
    assert g.lon[80, 80] == pytest.approx(-87.5)
    assert g.lat[80, 80] == pytest.approx(53.75)
    alias = grids.wms_tile(-100, 40, -60, 60, 256, 256, sample="spi")
    np.testing.assert_allclose(alias.lon, g.lon)
    np.testing.assert_allclose(alias.lat, g.lat)
    assert alias.attrs["wms_sample"] == "origin"


def test_wms_tile_endpoints_inclusive_corners():
    g = grids.wms_tile(-100, 40, -60, 60, 256, 256, sample="endpoints", row0="north")
    assert g.shape == (256, 256)
    assert g.lon[0, 0] == pytest.approx(-100.0)
    assert g.lat[0, 0] == pytest.approx(60.0)
    assert g.lon[-1, -1] == pytest.approx(-60.0)
    assert g.lat[-1, -1] == pytest.approx(40.0)
    assert g.x_axis is not None and g.y_axis is not None
    np.testing.assert_allclose(g.x_axis, g.lon[0, :])
    np.testing.assert_allclose(g.y_axis, g.lat[:, 0])


def test_wms_tile_centers_ogc():
    g = grids.wms_tile(-100, 40, -60, 60, 2, 2, sample="centers", row0="north")
    assert g.lon[0, 0] == pytest.approx(-90.0)
    assert g.lat[0, 0] == pytest.approx(55.0)
    assert g.lon[0, 1] == pytest.approx(-70.0)
    assert g.lat[1, 0] == pytest.approx(45.0)


def test_wms_tile_roundtrip_nearest_identity_on_same_mesh():
    src = grids.latlon(np.linspace(-100, -60, 9), np.linspace(40, 60, 5))
    field = src.lon + 0.01 * src.lat
    dst = grids.wms_tile(-100, 40, -60, 60, 9, 5, sample="endpoints", row0="south")
    out = Regridder(src, dst, method="nearest", extrap="value")(field)
    np.testing.assert_allclose(out, field, atol=1e-10)


def test_wms_tile_x_axis_matches_wrapped_lon():
    g = grids.wms_tile(-10.0, -5.0, 180.0, 5.0, 5, 3, sample="endpoints", row0="south")
    assert g.x_axis is not None
    np.testing.assert_allclose(g.x_axis, g.lon[0, :])
    assert float(g.lon[0, -1]) == pytest.approx(-180.0)


def test_o_xy_ll_roundtrip_numpy():
    from aether.grids._o_math import o_ll_to_xy, o_xy_to_ll

    lon, lat = _synthetic_o_mesh(16, 12)
    # Query near cell centers via fractional indices.
    x = np.array([3.25, 7.5, 10.1])
    y = np.array([2.25, 5.5, 8.1])
    lo, la = o_xy_to_ll(lon, lat, x, y)
    fx, fy = o_ll_to_xy(lon, lat, lo, la)
    ok = np.isfinite(fx) & np.isfinite(fy)
    assert ok.sum() >= 2
    np.testing.assert_allclose(fx[ok], x[ok], atol=1e-3)
    np.testing.assert_allclose(fy[ok], y[ok], atol=1e-3)


def test_z_lon_periodic_repeated_seam():
    """Z/# 2-D meshes with repeated seam column are globally periodic (#33)."""
    nx, ny = 360, 10
    lon1d = np.linspace(-180.0, 179.0, nx - 1)
    lat1d = np.linspace(-45.0, 45.0, ny)
    lon2d, lat2d = np.meshgrid(lon1d, lat1d, indexing="xy")
    seam = lon2d[:, 0:1].copy()
    lon = np.concatenate([lon2d, seam], axis=1)
    lat = np.concatenate([lat2d, lat2d[:, 0:1]], axis=1)
    g = Grid(lon=lon, lat=lat, grtyp="Z", attrs={"ni": nx, "nj": ny})
    assert g.lon_periodic() is True


def test_z_lon_periodic_global_span():
    nx, ny = 180, 5
    lon1d = np.linspace(0.0, 359.0, nx)
    lat1d = np.linspace(-60.0, 60.0, ny)
    lon2d, lat2d = np.meshgrid(lon1d, lat1d, indexing="xy")
    g = Grid(lon=lon2d, lat=lat2d, grtyp="Z", attrs={"ni": nx, "nj": ny})
    assert g.lon_periodic() is True


def test_from_dataset_nav_lon_lat_aliases():
    """NEMO-style nav_lon/nav_lat are recognized without renaming (#34)."""
    import xarray as xr

    lon = np.linspace(-10.0, 10.0, 5)
    lat = np.linspace(40.0, 50.0, 4)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    ds = xr.Dataset(
        {"ssh": (("y", "x"), np.zeros((4, 5)))},
        coords={"nav_lon": (("y", "x"), lon2d), "nav_lat": (("y", "x"), lat2d)},
    )
    g = Grid.from_dataset(ds)
    assert g.shape == (4, 5)
    np.testing.assert_allclose(g.lon, lon2d)
    np.testing.assert_allclose(g.lat, lat2d)


def test_from_dataset_explicit_lon_lat_names():
    import xarray as xr

    lon = np.linspace(0.0, 5.0, 3)
    lat = np.linspace(0.0, 4.0, 2)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    ds = xr.Dataset(
        {"f": (("y", "x"), np.ones((2, 3)))},
        coords={"my_lon": (("y", "x"), lon2d), "my_lat": (("y", "x"), lat2d)},
    )
    g = Grid.from_dataset(ds, lon_name="my_lon", lat_name="my_lat")
    assert g.shape == (2, 3)


def test_cli_lon_lat_options(tmp_path):
    """aether-regrid --lon/--lat remaps NEMO-style coords (#34)."""
    import xarray as xr

    from aether.cli import main

    lon = np.linspace(-5.0, 5.0, 6)
    lat = np.linspace(45.0, 50.0, 5)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    ds = xr.Dataset(
        {"ssh": (("y", "x"), np.arange(30, dtype=np.float64).reshape(5, 6))},
        coords={"nav_lon": (("y", "x"), lon2d), "nav_lat": (("y", "x"), lat2d)},
    )
    inp = tmp_path / "nemo_like.nc"
    out = tmp_path / "out.nc"
    ds.to_netcdf(inp)
    rc = main(
        [
            str(inp),
            "-o",
            str(out),
            "-m",
            "nearest",
            "--dlon",
            "2",
            "--dlat",
            "2",
            "--lon",
            "nav_lon",
            "--lat",
            "nav_lat",
        ]
    )
    assert rc == 0
    assert out.is_file()


def test_from_dataset_fst_positional_axes_without_cf_lonlat():
    """#37: boreal-io may leave >>/^^ as data_vars without CF lon/lat."""
    import xarray as xr

    ni, nj = 5, 4
    ax = np.linspace(-20.0, 20.0, ni)
    ay = np.linspace(40.0, 50.0, nj)
    ds = xr.Dataset(
        {
            "TT": (("y", "x"), np.zeros((nj, ni), dtype=np.float32)),
            ">>": (("fst_>>_j", "fst_>>_i"), ax.reshape(1, -1)),
            "^^": (("fst_^^_j", "fst_^^_i"), ay.reshape(-1, 1)),
        },
        attrs={"grtyp": "Z", "ni": ni, "nj": nj},
    )
    g = Grid.from_dataset(ds)
    assert g.grtyp == "Z"
    assert g.shape == (nj, ni)
    np.testing.assert_allclose(g.lon[0, :], np.asarray(ax), atol=1e-6)
    np.testing.assert_allclose(g.lat[:, 0], np.asarray(ay), atol=1e-6)


def test_from_dataset_fst_e_axis_poles_on_positional_records():
    """#37: >>/^^ grtyp=E carry rotated poles; axes are tic/tac not lon/lat."""
    import json

    import xarray as xr

    from aether.rpn_grids import decode_egrid_ig_params, rotated_egrid_to_lonlat

    ni, nj = 8, 6
    ax = np.linspace(0.0, 20.0, ni)
    ay = np.linspace(-10.0, 10.0, nj)
    ig = (910, 650, 55200, 55200)
    meta = [
        {
            "nomvar": ">>",
            "grtyp": "E",
            "ig1": ig[0],
            "ig2": ig[1],
            "ig3": ig[2],
            "ig4": ig[3],
        }
    ]
    ds = xr.Dataset(
        {
            "UU": (("y", "x"), np.zeros((nj, ni), dtype=np.float32)),
            ">>": (("fst_>>_j", "fst_>>_i"), ax.reshape(1, -1)),
            "^^": (("fst_^^_j", "fst_^^_i"), ay.reshape(-1, 1)),
        },
        attrs={
            "grtyp": "Z",
            "ni": ni,
            "nj": nj,
            "fst_meta_records": json.dumps(meta),
        },
    )
    ds[">>"].attrs.update({"fst_grtyp": "E", "fst_ig1": ig[0], "fst_ig2": ig[1]})
    g = Grid.from_dataset(ds)
    xlat1, xlon1, xlat2, xlon2 = decode_egrid_ig_params(*ig)
    lat, lon = rotated_egrid_to_lonlat(xlat1, xlon1, xlat2, xlon2, ay, ax)
    np.testing.assert_allclose(g.lat, lat, atol=1e-5)
    np.testing.assert_allclose(g.lon, np.asarray(lon), atol=1e-5)
    assert g.attrs.get("xlat1") == xlat1


def test_from_dataset_e_poles_from_meta_when_rlon_rlat_without_axes():
    """#37: CF rlon/rlat path still recovers E poles from fst_meta_records."""
    import json

    import xarray as xr

    from aether.rpn_grids import decode_egrid_ig_params, rotated_egrid_to_lonlat

    ni, nj = 8, 6
    ax = np.linspace(0.0, 20.0, ni)
    ay = np.linspace(-10.0, 10.0, nj)
    ig = (900, 0, 43200, 43200)
    xlat1, xlon1, xlat2, xlon2 = decode_egrid_ig_params(*ig)
    lat, lon = rotated_egrid_to_lonlat(xlat1, xlon1, xlat2, xlon2, ay, ax)
    meta = [
        {
            "nomvar": ">>",
            "grtyp": "E",
            "ig1": ig[0],
            "ig2": ig[1],
            "ig3": ig[2],
            "ig4": ig[3],
        }
    ]
    ds = xr.Dataset(
        {"UU": (("rlat", "rlon"), np.zeros((nj, ni), dtype=np.float32))},
        coords={
            "rlon": ("rlon", ax),
            "rlat": ("rlat", ay),
            "lon": (("rlat", "rlon"), np.asarray(lon)),
            "lat": (("rlat", "rlon"), np.asarray(lat)),
        },
        attrs={
            "grtyp": "Z",
            "ni": ni,
            "nj": nj,
            "fst_meta_records": json.dumps(meta),
        },
    )
    g = Grid.from_dataset(ds)
    assert g.attrs.get("xlat1") == xlat1
    assert g.attrs.get("xlon1") == xlon1
    assert g.attrs.get("xlat2") == xlat2
    assert g.attrs.get("xlon2") == xlon2
    assert tuple(g.attrs.get(k) for k in ("ig1", "ig2", "ig3", "ig4")) == ig


def test_from_rpn_L_honors_tip_tac_ax_ay():
    """SUBSEASON tip-tac: grtyp=L with geographic payloads, not analytic defaults."""
    ni, nj = 8, 5
    ax = np.linspace(0.0, 1.75, ni)  # 0.25° steps from 0 (not default -180)
    ay = np.linspace(-90.0, -89.0, nj)
    g = Grid.from_rpn("L", ni, nj, ax=ax, ay=ay, ig1=100, ig2=100, ig3=9000, ig4=0)
    assert g.grtyp == "L"
    assert g.shape == (nj, ni)
    assert float(g.x_axis[0]) == pytest.approx(0.0)
    assert float(g.y_axis[0]) == pytest.approx(-90.0)
    np.testing.assert_allclose(g.x_axis, ax)
    np.testing.assert_allclose(g.y_axis, ay)
    # Analytic default path would start lon at -180.
    assert float(g.lon[0, 0]) == pytest.approx(0.0)


def test_from_dataset_L_from_positional_without_cf_lonlat():
    """grtyp=L + >>/^^ data_vars, no CF lon/lat — mesh from tip-tac payloads."""
    import xarray as xr

    ni, nj = 6, 4
    ax = np.linspace(0.0, 1.25, ni)
    ay = np.linspace(-90.0, -89.25, nj)
    ds = xr.Dataset(
        {
            "TT": (("y", "x"), np.zeros((nj, ni), dtype=np.float32)),
            ">>": (("fst_>>_j", "fst_>>_i"), ax.reshape(1, -1)),
            "^^": (("fst_^^_j", "fst_^^_i"), ay.reshape(-1, 1)),
        },
        attrs={"grtyp": "L", "ni": ni, "nj": nj},
    )
    g = Grid.from_dataset(ds)
    assert g.grtyp == "L"
    assert g.shape == (nj, ni)
    np.testing.assert_allclose(g.x_axis, ax)
    np.testing.assert_allclose(g.y_axis, ay)


def test_pick_tac_for_tic_prefers_matching_etiket():
    """Duplicate tip-tac ips: pair ^^ with the >> etiket (E1 vs E1REFORECAST)."""
    import pandas as pd

    from aether.fst_io import pick_tac_for_tic

    tac = pd.DataFrame(
        [
            {"ip1": 18681, "ip2": 47374, "ip3": 0, "etiket": "E1", "tag": "first"},
            {
                "ip1": 18681,
                "ip2": 47374,
                "ip3": 0,
                "etiket": "E1REFORECAST",
                "tag": "reforecast",
            },
        ]
    )
    tic_re = pd.Series({"ip1": 18681, "ip2": 47374, "ip3": 0, "etiket": "E1REFORECAST"})
    picked = pick_tac_for_tic(tac, tic_re)
    assert picked["tag"] == "reforecast"
    tic_e1 = pd.Series({"ip1": 18681, "ip2": 47374, "ip3": 0, "etiket": "E1"})
    assert pick_tac_for_tic(tac, tic_e1)["tag"] == "first"
