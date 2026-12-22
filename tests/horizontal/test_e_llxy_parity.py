"""E-grid ll_to_xy / xy_to_ll parity with librmn / SPI (#17).

Pure E uses analytic ``ez_ll2ergd`` spacing (not axis ``np.interp``).
Aether indices are 0-based; librmn ``gdxyfll`` is 1-based
(``i_aether = i_rmn - 1``).
"""

from __future__ import annotations

import numpy as np
import pytest

from aether.grid import Grid
from aether.grids._rotated import (
    analytic_e_ll_to_xy,
    e_analytic_axes,
    e_analytic_spacing,
    ez_cherche_axis_index,
)
from aether.rpn_grids import wrap_longitude
from aether.spi_average import spi_round, spi_round_arr

pytestmark = pytest.mark.h0

_IDENTITY = (0.0, 180.0, 0.0, 270.0)
_TILTED = (60.0, -100.0, 0.0, -10.0)


def _pure_e(
    ni: int,
    nj: int,
    *,
    poles: tuple[float, float, float, float] = _IDENTITY,
) -> Grid:
    ax, ay = e_analytic_axes(ni, nj)
    xlat1, xlon1, xlat2, xlon2 = poles
    from aether.rpn_grids import rotated_egrid_to_lonlat

    lat, lon = rotated_egrid_to_lonlat(xlat1, xlon1, xlat2, xlon2, ay, ax)
    return Grid(
        wrap_longitude(np.asarray(lon, dtype=np.float64)),
        np.asarray(lat, dtype=np.float64),
        grtyp="E",
        attrs={
            "xlat1": xlat1,
            "xlon1": xlon1,
            "xlat2": xlat2,
            "xlon2": xlon2,
            "ni": ni,
            "nj": nj,
            "e_analytic": True,
            "e_positional": False,
        },
        x_axis=ax,
        y_axis=ay,
    )


def _regional_e(
    ax: np.ndarray,
    ay: np.ndarray,
    *,
    poles: tuple[float, float, float, float] = _TILTED,
) -> Grid:
    """RDPS-like regional E with positional ``>>``/``^^`` (not analytic sphere)."""
    xlat1, xlon1, xlat2, xlon2 = poles
    from aether.rpn_grids import rotated_egrid_to_lonlat

    lat, lon = rotated_egrid_to_lonlat(xlat1, xlon1, xlat2, xlon2, ay, ax)
    return Grid(
        wrap_longitude(np.asarray(lon, dtype=np.float64)),
        np.asarray(lat, dtype=np.float64),
        grtyp="E",
        attrs={
            "xlat1": xlat1,
            "xlon1": xlon1,
            "xlat2": xlat2,
            "xlon2": xlon2,
            "ni": int(ax.size),
            "nj": int(ay.size),
            "e_analytic": False,
            "e_positional": True,
        },
        x_axis=np.asarray(ax, dtype=np.float64),
        y_axis=np.asarray(ay, dtype=np.float64),
    )


def test_e_analytic_ll_to_xy_matches_formula_identity():
    ni, nj = 37, 19
    g = _pure_e(ni, nj, poles=_IDENTITY)
    dellon, dellat, xlat0 = e_analytic_spacing(ni, nj)
    lon, lat = g.lon, g.lat
    fx, fy = g.ll_to_xy(lon, lat)
    rlon = np.where(lon < 0.0, lon + 360.0, lon)
    exp_x = rlon / dellon
    exp_y = (lat - xlat0) / dellat
    np.testing.assert_allclose(fx, exp_x, atol=1e-9)
    np.testing.assert_allclose(fy, exp_y, atol=1e-9)
    ii = np.arange(ni, dtype=np.float64)[None, :]
    jj = np.arange(nj, dtype=np.float64)[:, None]
    # Periodic seam: wrapped 360°→0° maps to i=0, not i=ni-1.
    np.testing.assert_allclose(fx[:, :-1], np.broadcast_to(ii, g.shape)[:, :-1], atol=1e-6)
    np.testing.assert_allclose(fx[:, -1], 0.0, atol=1e-6)
    np.testing.assert_allclose(fy, np.broadcast_to(jj, g.shape), atol=1e-6)


def test_e_analytic_ll_to_xy_tilted_matches_helper():
    ni, nj = 25, 13
    g = _pure_e(ni, nj, poles=_TILTED)
    lon = np.linspace(-120.0, -80.0, 40)
    lat = np.linspace(30.0, 60.0, 30)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    fx, fy = g.ll_to_xy(lon2d, lat2d)
    hx, hy = analytic_e_ll_to_xy(*_TILTED, lon2d, lat2d, ni, nj)
    np.testing.assert_allclose(fx, hx, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(fy, hy, atol=0.0, rtol=0.0)


def test_e_xy_to_ll_roundtrip_interior():
    g = _pure_e(41, 21, poles=_TILTED)
    rng = np.random.default_rng(17)
    # Stay away from poles / dateline edges of the analytic sphere.
    i = rng.uniform(2.0, g.nx - 3.0, size=200)
    j = rng.uniform(2.0, g.ny - 3.0, size=200)
    lon, lat = g.xy_to_ll(i, j)
    fx, fy = g.ll_to_xy(lon, lat)
    np.testing.assert_allclose(fx, i, atol=1e-8)
    np.testing.assert_allclose(fy, j, atol=1e-8)


def test_e_spi_round_agrees_with_analytic_half_indices():
    """Interior points near *.5 must ROUND to the same dest cell as the formula."""
    from aether.rpn_grids import geographic_to_rotated_egrid

    ni, nj = 73, 37
    g = _pure_e(ni, nj, poles=_TILTED)
    dellon, dellat, xlat0 = e_analytic_spacing(ni, nj)
    eps = 1e-4
    i_frac = np.arange(1.5, ni - 2.0, 3.0) + eps
    j_frac = np.arange(1.5, nj - 2.0, 2.0) + eps
    ii, jj = np.meshgrid(i_frac, j_frac, indexing="xy")
    lon, lat = g.xy_to_ll(ii.ravel(), jj.ravel())
    fx, fy = g.ll_to_xy(lon, lat)
    for x, y, x0, y0 in zip(fx, fy, ii.ravel(), jj.ravel()):
        assert spi_round(float(x)) == spi_round(float(x0))
        assert spi_round(float(y)) == spi_round(float(y0))
        assert abs(float(x) - float(x0)) < 0.05
        assert abs(float(y) - float(y0)) < 0.05
    rlat, rlon = geographic_to_rotated_egrid(*_TILTED, lat, lon)
    rlon = np.where(rlon < 0.0, rlon + 360.0, rlon)
    assert float(np.nanmax(np.abs(fx - rlon / dellon))) < 1e-6
    assert float(np.nanmax(np.abs(fy - (rlat - xlat0) / dellat))) < 1e-6


@pytest.mark.rmn_grid
def test_e_ll_to_xy_vs_librmn_gdxyfll():
    """H1: aether 0-based indices match librmn ``gdxyfll`` − 1 within float32 class."""
    from support.rmn_grid_oracle import (
        encode_e_igs,
        ezgdef_fmem,
        gdxyfll,
        require_rmn_grid,
    )

    require_rmn_grid()
    ni, nj = 37, 19
    poles = _TILTED
    igs = encode_e_igs(*poles)
    gdid = ezgdef_fmem(ni, nj, "E", ig1=igs[0], ig2=igs[1], ig3=igs[2], ig4=igs[3])
    g = _pure_e(ni, nj, poles=poles)

    lon = np.linspace(-140.0, -60.0, 48)
    lat = np.linspace(20.0, 70.0, 36)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    x_rmn, y_rmn = gdxyfll(gdid, lat2d, lon2d)
    # i_aether = i_rmn - 1
    fx, fy = g.ll_to_xy(lon2d, lat2d)
    dx = np.abs(fx - (x_rmn - 1.0))
    dy = np.abs(fy - (y_rmn - 1.0))
    assert float(np.nanmax(dx)) < 1e-3, f"max|Δi|={float(np.nanmax(dx))}"
    assert float(np.nanmax(dy)) < 1e-3, f"max|Δj|={float(np.nanmax(dy))}"
    # ROUND must agree on interior finite samples.
    interior = (
        (x_rmn > 1.5)
        & (x_rmn < ni - 0.5)
        & (y_rmn > 1.5)
        & (y_rmn < nj - 0.5)
    )
    for xa, xr, ya, yr in zip(fx[interior], x_rmn[interior], fy[interior], y_rmn[interior]):
        assert spi_round(float(xa)) == spi_round(float(xr) - 1.0)
        assert spi_round(float(ya)) == spi_round(float(yr) - 1.0)


@pytest.mark.rmn_grid
def test_e_xy_to_ll_vs_librmn_gdllfxy():
    from support.rmn_grid_oracle import (
        encode_e_igs,
        ezgdef_fmem,
        gdllfxy,
        require_rmn_grid,
    )

    require_rmn_grid()
    ni, nj = 29, 15
    poles = _TILTED
    igs = encode_e_igs(*poles)
    gdid = ezgdef_fmem(ni, nj, "E", ig1=igs[0], ig2=igs[1], ig3=igs[2], ig4=igs[3])
    g = _pure_e(ni, nj, poles=poles)
    i = np.linspace(2.0, ni - 3.0, 20)
    j = np.linspace(2.0, nj - 3.0, 12)
    ii, jj = np.meshgrid(i, j, indexing="xy")
    lon_a, lat_a = g.xy_to_ll(ii, jj)
    # librmn expects 1-based indices
    lon_r, lat_r = gdllfxy(gdid, ii + 1.0, jj + 1.0)
    dlon = np.abs(((lon_a - lon_r + 180.0) % 360.0) - 180.0)
    dlat = np.abs(lat_a - lat_r)
    assert float(np.nanmax(dlon)) < 1e-3
    assert float(np.nanmax(dlat)) < 1e-3


def _in_dest_round(x0: np.ndarray, y0: np.ndarray, ni: int, nj: int) -> np.ndarray:
    """SPI ROUND-in-bounds mask on 0-based fractional indices."""
    x0 = np.asarray(x0, dtype=np.float64)
    y0 = np.asarray(y0, dtype=np.float64)
    ii = spi_round_arr(x0)
    jj = spi_round_arr(y0)
    return (
        np.isfinite(x0)
        & np.isfinite(y0)
        & (ii >= 0)
        & (ii < int(ni))
        & (jj >= 0)
        & (jj < int(nj))
    )


@pytest.mark.rmn_grid
def test_z_e_ll_to_xy_vs_librmn_gdxyfll():
    """Z+E vs ``gdxyfll``: ROUND identity + in-dest mask, including off-axis (#22)."""
    from support.rmn_grid_oracle import (
        encode_e_igs,
        ezgdef_fmem,
        gdxyfll,
        require_rmn_grid,
    )

    require_rmn_grid()
    # RDPS-like regional tic/tac (scaled); not dest centres only.
    ni, nj = 81, 61
    poles = _TILTED
    igs = encode_e_igs(*poles)
    ax = np.linspace(126.6, 226.3, ni)
    ay = np.linspace(-48.8, 48.5, nj)
    gdid = ezgdef_fmem(
        ni,
        nj,
        "Z",
        ig1=igs[0],
        ig2=igs[1],
        ig3=igs[2],
        ig4=igs[3],
        ax=ax,
        ay=ay,
        grref="E",
    )
    from aether.rpn_grids import rotated_egrid_to_lonlat

    lat, lon = rotated_egrid_to_lonlat(*poles, ay, ax)
    g = Grid(
        wrap_longitude(np.asarray(lon)),
        np.asarray(lat),
        grtyp="Z",
        attrs={
            "xlat1": poles[0],
            "xlon1": poles[1],
            "xlat2": poles[2],
            "xlon2": poles[3],
            "ni": ni,
            "nj": nj,
            "grref": "E",
        },
        x_axis=ax,
        y_axis=ay,
    )
    rng = np.random.default_rng(22)
    xi = rng.uniform(2.0, ni - 3.0, size=10_000)
    yi = rng.uniform(2.0, nj - 3.0, size=10_000)
    # Off-axis band: slight extrapolation that SPI still ROUNDs into dest.
    xo = np.concatenate(
        [
            rng.uniform(-0.6, -0.05, 800),
            rng.uniform(ni - 0.95, ni - 0.4, 800),
            rng.uniform(2.0, ni - 3.0, 800),
        ]
    )
    yo = np.concatenate(
        [
            rng.uniform(2.0, nj - 3.0, 800),
            rng.uniform(2.0, nj - 3.0, 800),
            rng.uniform(-0.6, -0.05, 800),
        ]
    )
    xq = np.concatenate([xi, xo])
    yq = np.concatenate([yi, yo])
    lon_q, lat_q = g.xy_to_ll(xq, yq)
    fx, fy = g.ll_to_xy(lon_q, lat_q)
    x_rmn, y_rmn = gdxyfll(gdid, lat_q, lon_q)
    x0 = x_rmn - 1.0
    y0 = y_rmn - 1.0

    interior = (
        (x0 > 1.5)
        & (x0 < ni - 2.5)
        & (y0 > 1.5)
        & (y0 < nj - 2.5)
        & np.isfinite(fx)
        & np.isfinite(fy)
    )
    assert int(np.count_nonzero(interior)) >= 8_000
    assert np.all(spi_round_arr(fx[interior]) == spi_round_arr(x0[interior]))
    assert np.all(spi_round_arr(fy[interior]) == spi_round_arr(y0[interior]))
    dx = np.abs(fx[interior] - x0[interior])
    dy = np.abs(fy[interior] - y0[interior])
    assert float(np.nanmax(dx)) < 1e-2, f"max|Δi|={float(np.nanmax(dx))}"
    assert float(np.nanmax(dy)) < 1e-2, f"max|Δj|={float(np.nanmax(dy))}"

    mask_a = _in_dest_round(fx, fy, ni, nj)
    mask_r = _in_dest_round(x0, y0, ni, nj)
    only_rmn = mask_r & ~mask_a
    assert int(np.count_nonzero(only_rmn)) == 0, (
        f"aether NaN/out where gdxyfll ROUND-in-dest: {int(np.count_nonzero(only_rmn))}"
    )


def test_regional_e_uses_axis_interp_not_analytic():
    """#21: RDPS-like E with >>/^^ must not use global ez_ll2ergd spacing."""
    from aether.grids._rotated import analytic_e_ll_to_xy, rotated_egrid_ll_to_xy

    # Issue #21 fixture shape (scaled): regional rlon/rlat, not 0…360 / ±90…90.
    ax = np.linspace(126.6, 226.3, 101)
    ay = np.linspace(-48.8, 48.5, 99)
    g = _regional_e(ax, ay, poles=_TILTED)
    lon = np.array([-100.0])
    lat = np.array([50.0])
    fx, fy = g.ll_to_xy(lon, lat)
    ax_x, ax_y = rotated_egrid_ll_to_xy(g, lon, lat)
    assert ax_x is not None and ax_y is not None
    np.testing.assert_allclose(fx, ax_x, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(fy, ax_y, atol=0.0, rtol=0.0)
    an_x, an_y = analytic_e_ll_to_xy(*_TILTED, lon, lat, g.nx, g.ny)
    # Must disagree with pure-E analytic (regression from #17).
    assert abs(float(fx[0]) - float(an_x[0])) > 1.0
    assert abs(float(fy[0]) - float(an_y[0])) > 1.0


def test_from_rpn_e_with_axes_is_positional():
    ax = np.linspace(126.6, 226.3, 21)
    ay = np.linspace(-48.8, 48.5, 17)
    # ig*=0 → identity poles; still positional path when ax/ay supplied.
    g = Grid.from_rpn("E", int(ax.size), int(ay.size), ax=ax, ay=ay)
    assert g.attrs.get("e_positional") is True
    assert g.attrs.get("e_analytic") is False
    lon = np.array([float(g.lon[8, 10])])
    lat = np.array([float(g.lat[8, 10])])
    fx, fy = g.ll_to_xy(lon, lat)
    np.testing.assert_allclose(fx, [10.0], atol=1e-5)
    np.testing.assert_allclose(fy, [8.0], atol=1e-5)


def test_from_rpn_e_without_axes_stays_analytic():
    g = Grid.from_rpn("E", 37, 19)
    assert g.attrs.get("e_analytic") is True
    assert g.attrs.get("e_positional") is False
    from aether.grids._rotated import analytic_e_ll_to_xy

    lon = np.linspace(-120.0, -80.0, 5)
    lat = np.linspace(30.0, 60.0, 4)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    fx, fy = g.ll_to_xy(lon2d, lat2d)
    poles = (
        float(g.attrs["xlat1"]),
        float(g.attrs["xlon1"]),
        float(g.attrs["xlat2"]),
        float(g.attrs["xlon2"]),
    )
    hx, hy = analytic_e_ll_to_xy(*poles, lon2d, lat2d, 37, 19)
    np.testing.assert_allclose(fx, hx, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(fy, hy, atol=0.0, rtol=0.0)


def test_ez_cherche_axis_index_extrap_formula():
    ax = np.array([10.0, 20.0, 30.0, 40.0])
    # Interior, below first, above last, exact knots.
    v = np.array([25.0, 5.0, 45.0, 10.0, 40.0])
    x = ez_cherche_axis_index(v, ax)
    np.testing.assert_allclose(x, [1.5, -0.5, 3.5, 0.0, 3.0], atol=1e-12)
    nan = ez_cherche_axis_index(np.array([np.nan, 25.0]), ax)
    assert not np.isfinite(nan[0])
    np.testing.assert_allclose(nan[1], 1.5, atol=1e-12)


def test_regional_e_off_axis_round_in_dest():
    """#22: slight extrap past >>/^^ stays finite and ROUNDs into dest."""
    ax = np.linspace(126.6, 226.3, 101)
    ay = np.linspace(-48.8, 48.5, 99)
    g = _regional_e(ax, ay, poles=_TILTED)
    # 0-based: −0.3 and ni−0.7 ROUND into the first/last column.
    xq = np.array([-0.3, float(g.nx) - 0.7, 0.5 * (g.nx - 1)])
    yq = np.array([0.5 * (g.ny - 1), 0.5 * (g.ny - 1), -0.3])
    lon, lat = g.xy_to_ll(xq, yq)
    fx, fy = g.ll_to_xy(lon, lat)
    assert np.all(np.isfinite(fx) & np.isfinite(fy))
    np.testing.assert_allclose(fx, xq, atol=1e-6)
    np.testing.assert_allclose(fy, yq, atol=1e-6)
    assert _in_dest_round(fx, fy, g.nx, g.ny).all()
    for x, y in zip(fx, fy):
        assert 0 <= spi_round(float(x)) < g.nx
        assert 0 <= spi_round(float(y)) < g.ny


def test_regional_e_far_away_finite_but_round_out():
    """#22: far queries stay finite (not left=nan) but ROUND outside dest."""
    ax = np.linspace(126.6, 226.3, 101)
    ay = np.linspace(-48.8, 48.5, 99)
    g = _regional_e(ax, ay, poles=_TILTED)
    xq = np.array([-20.0, float(g.nx) + 15.0])
    yq = np.array([0.5 * (g.ny - 1), 0.5 * (g.ny - 1)])
    lon, lat = g.xy_to_ll(xq, yq)
    fx, fy = g.ll_to_xy(lon, lat)
    assert np.all(np.isfinite(fx) & np.isfinite(fy))
    np.testing.assert_allclose(fx, xq, atol=1e-5)
    assert not np.any(_in_dest_round(fx, fy, g.nx, g.ny))
