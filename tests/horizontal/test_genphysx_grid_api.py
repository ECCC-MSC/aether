"""GenPhysX-facing Grid APIs (issues #6–#11, #14)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from aether import Grid, GridError, MethodError, grids, method_for_celldim
from aether.site_config import get as site_get
from aether.site_config import join as site_join

pytestmark = pytest.mark.h0


def test_xy_to_ll_l_integer_and_half_index():
    g = grids.latlon(np.linspace(-10.0, 10.0, 21), np.linspace(-5.0, 5.0, 11))
    lon, lat = g.xy_to_ll(np.array([0.0, 10.0, 20.0]), np.array([0.0, 5.0, 10.0]))
    np.testing.assert_allclose(lon, [-10.0, 0.0, 10.0])
    np.testing.assert_allclose(lat, [-5.0, 0.0, 5.0])
    lon_h, lat_h = g.xy_to_ll(np.array([0.5]), np.array([0.5]))
    assert lon_h[0] == pytest.approx(-9.5)
    assert lat_h[0] == pytest.approx(-4.5)


def test_xy_to_ll_ll_roundtrip_l_z_e_n():
    cases = [
        grids.latlon(np.linspace(-20.0, 20.0, 21), np.linspace(30.0, 60.0, 16)),
        Grid.from_rpn(
            "Z",
            21,
            11,
            ax=np.linspace(-8.0, 8.0, 21),
            ay=np.linspace(-4.0, 4.0, 11),
            ig1=0,
            ig2=0,
            ig3=0,
            ig4=0,
        ),
        # Rotated regional footprint: Z + E poles (pure E is analytic full-sphere).
        Grid(
            *np.meshgrid(np.linspace(-10, 10, 21), np.linspace(-5, 5, 11), indexing="xy"),
            grtyp="Z",
            attrs={
                "xlat1": 0.0,
                "xlon1": 180.0,
                "xlat2": 0.0,
                "xlon2": 270.0,
            },
            x_axis=np.linspace(-10, 10, 21),
            y_axis=np.linspace(-5, 5, 11),
        ),
        Grid.from_rpn("N", 21, 21, ig1=10, ig2=10, ig3=50000, ig4=0),
    ]
    i = np.array([3.0, 7.5, 12.0])
    j = np.array([2.0, 4.5, 8.0])
    for g in cases:
        lon, lat = g.xy_to_ll(i, j)
        fx, fy = g.ll_to_xy(lon, lat)
        np.testing.assert_allclose(fx, i, atol=1e-4)
        np.testing.assert_allclose(fy, j, atol=1e-4)


def test_grd_typ_s_gu_lu():
    assert grids.global_latlon(dlon=1.0, dlat=1.0).grd_typ_s() == "GU"
    regional = grids.latlon(np.linspace(-80.0, -60.0, 21), np.linspace(40.0, 55.0, 16))
    assert regional.grd_typ_s() == "LU"


def test_method_for_celldim():
    assert method_for_celldim(1) == "nearest"
    assert method_for_celldim(2) == "conservative"
    with pytest.raises(MethodError):
        method_for_celldim(0)
    with pytest.raises(MethodError):
        method_for_celldim(3)
    dst_y = Grid.from_lonlat(np.zeros((4, 5)), np.zeros((4, 5)), grtyp="Y")
    with pytest.raises(MethodError, match="dest grtyp"):
        method_for_celldim(2, dst_y)
    dst_m = Grid(np.zeros((3, 3)), np.zeros((3, 3)), grtyp="M")
    with pytest.raises(MethodError):
        method_for_celldim(2, dst_m)
    dst_l = grids.latlon(np.linspace(-10, 10, 5), np.linspace(40, 50, 4))
    assert method_for_celldim(2, dst_l) == "conservative"


def test_fst_descriptors_z_keeps_tic_tac():
    ax = np.linspace(-12.0, 12.0, 25)
    ay = np.linspace(-8.0, 8.0, 17)
    g = Grid.from_rpn("Z", 25, 17, ax=ax, ay=ay, ig1=1, ig2=2, ig3=3, ig4=4)
    meta = g.fst_descriptors()
    assert meta["grtyp"] == "Z"
    assert meta["ni"] == 25 and meta["nj"] == 17
    assert meta["ig1"] == 1
    np.testing.assert_allclose(meta["ax"], ax)
    np.testing.assert_allclose(meta["ay"], ay)


def test_cell_edges_1d_l_matches_conservative():
    from aether.conservative import cell_edges_1d

    g = grids.latlon(np.linspace(-10.0, 10.0, 11), np.linspace(40.0, 50.0, 6))
    lon_e, lat_e = g.cell_edges_1d()
    np.testing.assert_allclose(lon_e, cell_edges_1d(g.x_axis))
    np.testing.assert_allclose(lat_e, cell_edges_1d(g.y_axis, clamp_lat=True))


def test_cell_corners_match_xy_to_ll_half_index():
    g = Grid.from_rpn(
        "Z",
        9,
        7,
        ax=np.linspace(-6.0, 6.0, 9),
        ay=np.linspace(-3.0, 3.0, 7),
    )
    corners = g.cell_corners()
    lon, lat = g.xy_to_ll(np.array([2.5]), np.array([1.5]))
    assert corners[1, 2, 2, 0] == pytest.approx(float(lon[0]))
    assert corners[1, 2, 2, 1] == pytest.approx(float(lat[0]))


def test_bounds_periodic_vs_regional():
    globe = grids.global_latlon(dlon=2.0, dlat=2.0)
    assert globe.bounds() == (-180.0, -90.0, 180.0, 90.0)
    g = grids.latlon(np.linspace(-80.0, -60.0, 11), np.linspace(40.0, 50.0, 6))
    west, south, east, north = g.bounds()
    assert west < float(g.lon.min())
    assert east > float(g.lon.max())
    assert south < float(g.lat.min())
    assert north > float(g.lat.max())
    ring = g.footprint_polygon()
    assert ring.shape[1] == 2
    np.testing.assert_allclose(ring[0], ring[-1])


def test_grids_from_fst_importable():
    from aether import grids_from_fst

    assert callable(grids_from_fst)


CI_GRIDS = Path(site_get("georef_ci_grids") or ".cmc-no-site-root")


def test_grids_from_fst_ci_z_hrdps():
    pytest.importorskip("boreal.io")
    from aether import grids_from_fst

    path = CI_GRIDS / "HRDPS.fstd"
    if not path.is_file():
        pytest.skip(f"CI Z fixture missing: {path}")
    gs = grids_from_fst(path)
    assert len(gs) >= 1
    g = gs[0]
    assert g.grtyp in {"Z", "#", "E"}
    meta = g.fst_descriptors()
    assert meta["ax"].size == meta["ni"]
    assert meta["ay"].size == meta["nj"]
    assert g.shape == (meta["nj"], meta["ni"])


def test_grids_from_fst_ci_u_not_merged_into_dest_u():
    pytest.importorskip("boreal.io")
    from aether import grids_from_fst

    path = CI_GRIDS / "U.fstd"
    if not path.is_file():
        pytest.skip(f"CI U fixture missing: {path}")
    with pytest.raises(GridError, match="from_yin_yang"):
        grids_from_fst(path)


def test_grids_from_fst_missing_path():
    """Issue #45: missing FST must not raise AttributeError on hdr.nomvar."""
    pytest.importorskip("boreal.io")
    from aether import grids_from_fst

    with pytest.raises(FileNotFoundError, match="FST not found"):
        grids_from_fst("/no/such/aether_grids_from_fst.std")


def test_grids_from_fst_empty_headers(monkeypatch, tmp_path):
    """Issue #45: columnless empty index_headers → GridError, not AttributeError."""
    pytest.importorskip("boreal.io")
    import pandas as pd

    from aether import grids_from_fst

    fake = tmp_path / "empty_headers.std"
    fake.write_bytes(b"")

    monkeypatch.setattr(
        "boreal.io.xarray.headers.index_headers",
        lambda _path: pd.DataFrame(),
    )
    with pytest.raises(GridError, match="no usable FST headers"):
        grids_from_fst(fake)
