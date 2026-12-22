"""Cross-grid remapping: rotated E ↔ L, U (yin–yang) ↔ L, and O ↔ L."""

from __future__ import annotations

import numpy as np
import pytest

from aether import Regridder, grids
from aether.grid import Grid
from aether.rpn_grids import rotated_egrid_to_lonlat, wrap_longitude

pytestmark = pytest.mark.h0

def _smooth(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    return np.cos(np.deg2rad(lat)) * np.sin(np.deg2rad(lon))


def _rotated_e(
    *,
    ni: int = 41,
    nj: int = 21,
    xlat1: float = 0.0,
    xlon1: float = -100.0,
    xlat2: float = 0.0,
    xlon2: float = -10.0,
    rlon: tuple[float, float] = (-25.0, 25.0),
    rlat: tuple[float, float] = (-15.0, 15.0),
    grtyp: str = "Z",
) -> Grid:
    """Build a non-identity rotated Z (or E) grid from rlon/rlat axes.

    Regional footprints use ``grtyp='Z'`` (axis interp). Pure ``E`` is analytic
    full-sphere (librmn ``ez_ll2ergd``); see ``test_e_llxy_parity``.
    """
    ax = np.linspace(rlon[0], rlon[1], ni)
    ay = np.linspace(rlat[0], rlat[1], nj)
    lat, lon = rotated_egrid_to_lonlat(xlat1, xlon1, xlat2, xlon2, ay, ax)
    lon = wrap_longitude(np.asarray(lon, dtype=np.float64))
    lat = np.asarray(lat, dtype=np.float64)
    # Sanity: not the identity lon/lat mesh
    assert not np.allclose(lon[0, :], ax, atol=1e-3)
    return Grid(
        lon,
        lat,
        grtyp=grtyp,
        attrs={
            "xlat1": xlat1,
            "xlon1": xlon1,
            "xlat2": xlat2,
            "xlon2": xlon2,
            "ni": ni,
            "nj": nj,
        },
        x_axis=ax,
        y_axis=ay,
    )


def _yin_yang_panels() -> tuple[Grid, Grid]:
    """Two non-overlapping regional L panels (U subgrids)."""
    yin = grids.latlon(np.linspace(-120.0, -60.0, 31), np.linspace(20.0, 60.0, 21))
    yang = grids.latlon(np.linspace(60.0, 120.0, 31), np.linspace(-40.0, 0.0, 21))
    return yin, yang


def _regional_l_covering(grid: Grid, pad: float = 3.0, dlon: float = 2.0, dlat: float = 2.0) -> Grid:
    return grids.global_latlon(
        lon_min=float(np.nanmin(grid.lon)) - pad,
        lon_max=float(np.nanmax(grid.lon)) + pad,
        lat_min=float(np.nanmin(grid.lat)) - pad,
        lat_max=float(np.nanmax(grid.lat)) + pad,
        dlon=dlon,
        dlat=dlat,
    )


# ---------------------------------------------------------------------------
# Rotated E ↔ L
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["nearest", "bilinear", "cubic"])
def test_rotated_e_to_l(method):
    src = _rotated_e()
    field = _smooth(src.lon, src.lat)
    dst = _regional_l_covering(src)
    out = Regridder(src, dst, method=method, extrap="undef")(field)
    assert out.shape == (dst.ny, dst.nx)
    assert np.isfinite(out).mean() > 0.5
    # Mean error where covered
    truth = _smooth(dst.lon, dst.lat)
    m = np.isfinite(out)
    err = float(np.nanmean(np.abs(out[m] - truth[m])))
    assert err < (0.15 if method == "nearest" else 0.08)


def test_rotated_z_rlon_past_180_to_l():
    """CMC regional Z often stores rlon as 179…213 while ll→rot returns (−180,180]."""
    src = _rotated_e(
        grtyp="Z",
        xlat1=53.0,
        xlon1=260.0,
        xlat2=50.0,
        xlon2=275.0,
        rlon=(179.0, 213.0),
        rlat=(-12.0, 16.0),
        ni=35,
        nj=29,
    )
    # Identity check at a mid-grid geo point
    j, i = src.ny // 2, src.nx // 2
    fx, fy = src.ll_to_xy(np.array([src.lon[j, i]]), np.array([src.lat[j, i]]))
    assert abs(float(fx[0]) - i) < 0.6
    assert abs(float(fy[0]) - j) < 0.6

    field = _smooth(src.lon, src.lat)
    dst = _regional_l_covering(src, pad=2.0, dlon=1.5, dlat=1.5)
    out = Regridder(src, dst, method="bilinear", extrap="undef")(field)
    m = np.isfinite(out)
    assert m.mean() > 0.2
    # Remapped footprint must sit near the source domain (not a dateline strip)
    assert abs(float(np.mean(dst.lon[m])) - float(np.nanmean(src.lon))) < 15.0
    assert abs(float(np.mean(dst.lat[m])) - float(np.nanmean(src.lat))) < 10.0


@pytest.mark.parametrize("method", ["nearest", "bilinear"])
def test_l_to_rotated_e(method):
    dst = _rotated_e(ni=31, nj=17)
    # Source L covering the rotated patch (slightly larger)
    src = _regional_l_covering(dst, pad=5.0, dlon=1.5, dlat=1.5)
    field = _smooth(src.lon, src.lat)
    out = Regridder(src, dst, method=method, extrap="undef")(field)
    assert out.shape == dst.shape
    assert np.isfinite(out).sum() > 0.9 * out.size
    truth = _smooth(dst.lon, dst.lat)
    mask = np.isfinite(out)
    err = float(np.nanmean(np.abs(out[mask] - truth[mask])))
    tol = 0.12 if method == "nearest" else 0.05
    assert err < tol, f"{method} mean|Δ|={err}"


def test_rotated_z_to_l_roundtrip_indices():
    """Z with E-style rotation attrs: grid points map to integer indices."""
    src = _rotated_e(grtyp="Z")
    fx, fy = src.ll_to_xy(src.lon, src.lat)
    np.testing.assert_allclose(
        fx, np.broadcast_to(np.arange(src.nx)[None, :], src.shape), atol=1e-4
    )
    np.testing.assert_allclose(
        fy, np.broadcast_to(np.arange(src.ny)[:, None], src.shape), atol=1e-4
    )


def test_e_to_l_and_l_to_e_compose_smooth():
    """E→L→E on a smooth field stays close (bilinear)."""
    e = _rotated_e(ni=25, nj=15)
    field_e = _smooth(e.lon, e.lat)
    l = _regional_l_covering(e, pad=4.0, dlon=1.0, dlat=1.0)
    on_l = Regridder(e, l, method="bilinear", extrap="undef")(field_e)
    back = Regridder(l, e, method="bilinear", extrap="undef")(on_l)
    mask = np.isfinite(back) & np.isfinite(field_e)
    if mask.shape[0] > 4:
        mask[:2, :] = False
        mask[-2:, :] = False
    err = float(np.nanmax(np.abs(back[mask] - field_e[mask])))
    assert err < 0.15, f"compose max|Δ|={err}"


# ---------------------------------------------------------------------------
# U (yin–yang) ↔ L
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["nearest", "bilinear"])
def test_u_to_l(method):
    yin, yang = _yin_yang_panels()
    field_yin = _smooth(yin.lon, yin.lat)
    field_yang = _smooth(yang.lon, yang.lat)
    field_u = np.concatenate([field_yin, field_yang], axis=0)

    dst = grids.global_latlon(
        lon_min=-150.0, lon_max=150.0, lat_min=-50.0, lat_max=70.0, dlon=5.0, dlat=5.0
    )
    rg = Regridder.from_yin_yang(yin, yang, dst, method=method, extrap="undef")
    assert rg.grid_in.grtyp == "U"
    assert rg.grid_in.shape == field_u.shape
    out = rg(field_u)
    assert out.shape == dst.shape

    truth = _smooth(dst.lon, dst.lat)
    # Only evaluate where dest falls inside either panel bbox
    lon, lat = dst.lon, dst.lat
    in_yin = (
        (lon >= -120.0) & (lon <= -60.0) & (lat >= 20.0) & (lat <= 60.0)
    )
    in_yang = (lon >= 60.0) & (lon <= 120.0) & (lat >= -40.0) & (lat <= 0.0)
    mask = np.isfinite(out) & (in_yin | in_yang)
    assert mask.sum() > 20, f"too few covered cells ({mask.sum()})"
    err = float(np.nanmean(np.abs(out[mask] - truth[mask])))
    tol = 0.2 if method == "nearest" else 0.1
    assert err < tol, f"{method} mean|Δ|={err}"


@pytest.mark.parametrize("method", ["nearest", "bilinear"])
def test_l_to_u(method):
    yin, yang = _yin_yang_panels()
    lon_u = np.concatenate([yin.lon, yang.lon], axis=0)
    lat_u = np.concatenate([yin.lat, yang.lat], axis=0)
    dst_u = Grid(
        lon_u,
        lat_u,
        grtyp="U",
        attrs={"subgrids": 2, "yin_ny": yin.ny},
    )

    src = grids.global_latlon(
        lon_min=-150.0, lon_max=150.0, lat_min=-50.0, lat_max=70.0, dlon=3.0, dlat=3.0
    )
    field = _smooth(src.lon, src.lat)
    out = Regridder(src, dst_u, method=method, extrap="undef")(field)
    assert out.shape == dst_u.shape
    assert np.isfinite(out).sum() > 0.7 * out.size

    truth = _smooth(dst_u.lon, dst_u.lat)
    mask = np.isfinite(out)
    err = float(np.nanmean(np.abs(out[mask] - truth[mask])))
    tol = 0.15 if method == "nearest" else 0.08
    assert err < tol, f"{method} mean|Δ|={err}"


def test_u_to_l_covers_both_hemispheres_panels():
    """U→L puts finite values into both yin and yang footprints."""
    yin, yang = _yin_yang_panels()
    field_u = np.concatenate(
        [_smooth(yin.lon, yin.lat), _smooth(yang.lon, yang.lat)], axis=0
    )
    dst = grids.global_latlon(dlon=10.0, dlat=10.0)
    out = Regridder.from_yin_yang(yin, yang, dst, method="bilinear", extrap="undef")(
        field_u
    )
    yin_hit = np.isfinite(out) & (dst.lon < 0) & (dst.lat > 10)
    yang_hit = np.isfinite(out) & (dst.lon > 0) & (dst.lat < 10)
    assert yin_hit.sum() > 0 and yang_hit.sum() > 0


# ---------------------------------------------------------------------------
# ORCA / tripole O ↔ L
# ---------------------------------------------------------------------------


def _synthetic_o(ni: int = 24, nj: int = 18) -> Grid:
    lon1d = np.linspace(-60.0, 20.0, ni)
    lat1d = np.linspace(30.0, 70.0, nj)
    lon, lat = np.meshgrid(lon1d, lat1d, indexing="xy")
    lon = lon + 0.15 * np.sin(np.deg2rad(lat))
    lat = lat + 0.1 * np.cos(np.deg2rad(lon))
    return Grid.from_rpn("O", ni, nj, ax=lon, ay=lat)


@pytest.mark.parametrize("method", ["nearest", "bilinear"])
def test_o_to_l(method):
    src = _synthetic_o()
    field = _smooth(src.lon, src.lat)
    dst = _regional_l_covering(src, pad=2.0, dlon=2.0, dlat=2.0)
    out = Regridder(src, dst, method=method, extrap="undef")(field)
    assert out.shape == dst.shape
    truth = _smooth(dst.lon, dst.lat)
    # Interior of source footprint (avoid edge NaNs from undef extrap).
    lon_ok = (dst.lon >= -55.0) & (dst.lon <= 15.0)
    lat_ok = (dst.lat >= 35.0) & (dst.lat <= 65.0)
    mask = np.isfinite(out) & lon_ok & lat_ok
    assert mask.sum() > 30, f"too few covered cells ({mask.sum()})"
    err = float(np.nanmean(np.abs(out[mask] - truth[mask])))
    tol = 0.15 if method == "nearest" else 0.08
    assert err < tol, f"{method} mean|Δ|={err}"


@pytest.mark.parametrize("method", ["nearest", "bilinear"])
def test_l_to_o(method):
    dst = _synthetic_o()
    src = _regional_l_covering(dst, pad=4.0, dlon=1.5, dlat=1.5)
    field = _smooth(src.lon, src.lat)
    out = Regridder(src, dst, method=method, extrap="undef")(field)
    assert out.shape == dst.shape
    truth = _smooth(dst.lon, dst.lat)
    mask = np.isfinite(out)
    assert mask.mean() > 0.85
    err = float(np.nanmean(np.abs(out[mask] - truth[mask])))
    tol = 0.12 if method == "nearest" else 0.06
    assert err < tol, f"{method} mean|Δ|={err}"
