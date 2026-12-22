"""Method / extrap coverage."""

from __future__ import annotations

import numpy as np
import pytest

from aether import Regridder, grids
from aether.grid import Grid
from aether.methods import Method, normalize_method

pytestmark = pytest.mark.h0

def _src_dst():
    lon = np.linspace(-180, 170, 36)
    lat = np.linspace(-90, 90, 19)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    src = Grid(lon2d, lat2d, grtyp="L", x_axis=lon, y_axis=lat)
    dst = grids.global_latlon(dlon=20.0, dlat=20.0)
    return src, dst


@pytest.mark.parametrize(
    "method",
    [
        "nearest",
        "bilinear",
        "linear",
        "cubic",
        "average",
        "conservative",
        "normalized_conservative",
        "maximum",
        "minimum",
        "sum",
        "count",
        "sublinear",
        "subnearest",
        "fast",
        "aliased",
    ],
)
def test_methods_build(method):
    src, dst = _src_dst()
    rg = Regridder(src, dst, method=method, extrap="value")
    assert rg.weights.nnz > 0
    field = np.sin(np.deg2rad(src.lon)) * np.cos(np.deg2rad(src.lat))
    out = rg(field)
    assert out.shape == dst.shape


def test_normalize_aliases():
    assert normalize_method("bilinear") is Method.LINEAR
    assert normalize_method("nn") is Method.NEAREST


def test_combine_and_weightindex():
    from aether.build import combine_fields, apply_weightindex
    from aether import Regridder, grids
    import numpy as np

    a = np.ones((2, 2))
    b = np.full((2, 2), 3.0)
    np.testing.assert_array_equal(combine_fields(a, b, "sum"), np.full((2, 2), 4.0))
    src = grids.global_latlon(dlon=20.0, dlat=20.0)
    dst = grids.global_latlon(dlon=40.0, dlat=40.0)
    rg = Regridder(src, dst, method="nearest", extrap="value")
    out = apply_weightindex(rg.weights, np.ones(src.shape))
    assert out.shape[-1] == rg.weights.n_dst or out.shape == dst.shape


def test_extrap_undef_leaves_nan_outside():
    lon = np.linspace(0, 40, 9)
    lat = np.linspace(0, 40, 9)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    src = Grid(lon2d, lat2d, grtyp="L", x_axis=lon, y_axis=lat)
    dst = grids.global_latlon(dlon=20.0, dlat=20.0)
    rg = Regridder(src, dst, method="bilinear", extrap="undef")
    field = np.ones(src.shape)
    out = rg(field)
    # Far destinations should be NaN
    assert np.isnan(out).any()


def test_undef_half_cell_pole_clamps_not_nan():
    """Global last lat row is often ±89.85; poles sit at fy = −0.5 / ny−0.5.

    Lon-periodic ``extrap=undef`` used to skip those dests (IHP test_15
    VALUE=999.9). The y 0.5-index halo clamps onto the edge pair; farther
    dests stay NaN. Non-periodic sources keep strict UNDEF (#37).
    """
    from aether.vectorized import build_stencil_vectorized
    from aether.methods import Extrap, Method

    nx, ny = 8, 6
    fx = np.array([0.0, 3.0, 0.0], dtype=np.float64)
    # Real glbdiag poles are −0.50001 / ny−0.5+ε, not exact halves.
    fy = np.array([ny - 0.5 + 1.3e-5, -0.5 - 1.3e-5, float(ny) + 10.0], dtype=np.float64)
    rows, _cols, wts = build_stencil_vectorized(
        fx, fy, nx, ny, Method.CUBIC, Extrap.UNDEF, periodic_lon=True
    )
    assert np.any(rows == 0) and np.any(rows == 1)
    assert not np.any(rows == 2)
    assert wts.size > 0
    # Regional / O sources: no half-cell (avoids O→L UV edge clamps).
    rows_r, _c, _w = build_stencil_vectorized(
        fx, fy, nx, ny, Method.CUBIC, Extrap.UNDEF, periodic_lon=False
    )
    assert rows_r.size == 0


def _regional_rotated_e_west() -> Grid:
    """Regional Z+E poles (identity) with geographic footprint west of −110°."""
    ax = np.linspace(-130.0, -115.0, 31)
    ay = np.linspace(48.0, 58.0, 21)
    lon2d, lat2d = np.meshgrid(ax, ay, indexing="xy")
    return Grid(
        lon2d,
        lat2d,
        grtyp="Z",
        attrs={
            "xlat1": 0.0,
            "xlon1": 180.0,
            "xlat2": 0.0,
            "xlon2": 270.0,
            "ni": 31,
            "nj": 21,
        },
        x_axis=ax,
        y_axis=ay,
    )


def test_rotated_regional_extrap_undef_disjoint_dest_is_all_nan():
    """Issue #15: dest outside regional rotated footprint must stay undef.

    Before the fix, ``periodic=True`` clamped exterior dests into the rlon
    index box so nearest painted ~half a disjoint WMS tile.
    """
    src = _regional_rotated_e_west()
    dst = grids.wms_tile(-100.0, 40.0, -60.0, 60.0, 64, 64, sample="origin")
    fx, fy = src.ll_to_xy(dst.lon, dst.lat)
    # #22: ez_cherche may return finite extrapolated indices; ROUND stays out of dest.
    from aether.spi_average import spi_round_arr

    ii = spi_round_arr(np.asarray(fx, dtype=np.float64))
    jj = spi_round_arr(np.asarray(fy, dtype=np.float64))
    in_src = (
        np.isfinite(fx)
        & np.isfinite(fy)
        & (ii >= 0)
        & (ii < src.nx)
        & (jj >= 0)
        & (jj < src.ny)
    )
    assert not np.any(in_src)
    out = np.asarray(
        Regridder(src, dst, method="nearest", extrap="undef")(np.ones(src.shape)),
        dtype=np.float64,
    )
    assert float(np.isfinite(out).mean()) == 0.0


def test_rotated_regional_extrap_undef_inside_stays_finite():
    src = _regional_rotated_e_west()
    i = np.array([15.0])
    j = np.array([10.0])
    lon, lat = src.xy_to_ll(i, j)
    fx, fy = src.ll_to_xy(lon, lat)
    assert 0.0 <= float(fx[0]) < src.nx
    assert 0.0 <= float(fy[0]) < src.ny
    dst = Grid.from_lonlat(lon.reshape(1, 1), lat.reshape(1, 1), grtyp="Y")
    out = np.asarray(
        Regridder(src, dst, method="nearest", extrap="undef")(np.ones(src.shape)),
        dtype=np.float64,
    )
    assert np.isfinite(out).all()


def test_identity_nearest_linear_cubic():
    """On identical L grids, stencil methods reproduce the field (interior)."""
    lon = np.linspace(-40, 40, 21)
    lat = np.linspace(-20, 20, 11)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    src = Grid(lon2d, lat2d, grtyp="L", x_axis=lon, y_axis=lat)
    field = np.cos(np.deg2rad(lat2d)) * np.sin(np.deg2rad(lon2d))
    for method, atol in (("nearest", 1e-12), ("linear", 1e-10), ("cubic", 5e-3)):
        rg = Regridder(src, src, method=method, extrap="value")
        out = rg(field)
        # Drop a 1-cell halo for cubic (kernel needs neighbours)
        sl = slice(2, -2) if method == "cubic" else slice(None)
        np.testing.assert_allclose(out[sl, sl], field[sl, sl], atol=atol, err_msg=method)


def test_method_error_ordering_on_smooth_field():
    """For a smooth field, linear beats nearest on L→L downsample; cubic stays sane."""
    lon = np.linspace(-180, 170, 72)
    lat = np.linspace(-90, 90, 37)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    src = Grid(lon2d, lat2d, grtyp="L", x_axis=lon, y_axis=lat)
    field = np.cos(np.deg2rad(lat2d)) ** 2 * np.sin(2 * np.deg2rad(lon2d))
    dst = grids.global_latlon(dlon=10.0, dlat=10.0)
    truth = np.cos(np.deg2rad(dst.lat)) ** 2 * np.sin(2 * np.deg2rad(dst.lon))
    errs = {}
    for method in ("nearest", "linear", "cubic"):
        out = Regridder(src, dst, method=method, extrap="value")(field)
        errs[method] = float(np.nanmean(np.abs(out - truth)))
        assert np.isfinite(errs[method])
    assert errs["linear"] <= errs["nearest"] * 1.05 + 1e-12
    # RPN/ezscint cubic can ring on coarse dest; just require it is not catastrophic
    assert errs["cubic"] < 0.05


def test_rpn_cubic_kernel_matches_interp_mod():
    """Horizontal cubic weights = librmn ``interp_mod.cubic`` (#37 IHG Z→U)."""
    from aether.vectorized import _cubic_kernel_vec

    t = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
    w0, w1, w2, w3 = _cubic_kernel_vec(t)
    # Direct expansion of interp_mod.cubic for z=(1,0,0,0)…(0,0,0,1)
    e0 = -t * (t - 2.0) * (t - 1.0) / 6.0
    e1 = (t - 2.0) * (t - 1.0) * (t + 1.0) / 2.0
    e2 = -t * (t - 2.0) * (t + 1.0) / 2.0
    e3 = t * (t - 1.0) * (t + 1.0) / 6.0
    np.testing.assert_allclose(w0, e0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(w1, e1, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(w2, e2, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(w3, e3, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(w0 + w1 + w2 + w3, np.ones_like(t), rtol=0.0, atol=1e-15)
    # Not Keys/Catmull-Rom at t=0.25 (same at t=0.5).
    keys0 = -0.0703125
    assert abs(float(w0[1]) - keys0) > 1e-6


def test_cubic_differs_from_bilinear_on_periodic_lon():
    """Lon-periodic cubic must not silently fall back to bilinear (#37 Theme 1)."""
    from aether.methods import Extrap, Method
    from aether.vectorized import build_stencil_vectorized

    nx, ny = 12, 10
    fx = np.array([0.25, 11.75, 5.3], dtype=np.float64)
    fy = np.array([4.1, 4.1, 4.1], dtype=np.float64)
    bil = build_stencil_vectorized(
        fx, fy, nx, ny, Method.BILINEAR, Extrap.VALUE, periodic_lon=True
    )
    cub = build_stencil_vectorized(
        fx, fy, nx, ny, Method.CUBIC, Extrap.VALUE, periodic_lon=True
    )
    # Cubic uses a 4×4 stencil; bilinear uses ≤4 donors.
    assert cub[0].size > bil[0].size
    # At least one wrap-around donor (col near nx−1 with fx near 0).
    wrap_cols = cub[1][cub[0] == 0] % nx
    assert wrap_cols.min() <= 1 or wrap_cols.max() >= nx - 2


def test_cubic_repeated_seam_wraps_with_nx_minus_one():
    """Repeated lon seam (0°/360°) must wrap with period nx-1 (#37 IHG Z→U)."""
    from aether.methods import Extrap, Method
    from aether.vectorized import build_stencil_vectorized

    nx, ny = 8, 10  # last col is ghost of first
    fx = np.array([0.25], dtype=np.float64)
    fy = np.array([4.1], dtype=np.float64)
    rows, cols, _ = build_stencil_vectorized(
        fx,
        fy,
        nx,
        ny,
        Method.CUBIC,
        Extrap.VALUE,
        periodic_lon=True,
        lon_period=nx - 1,
    )
    assert rows.size > 0
    i_cols = cols % nx
    # Donors for fx=0.25: i0-1…i0+2 → period-1,0,1,2 (not ghost nx-1).
    assert (nx - 1) not in set(int(c) for c in i_cols)
    assert (nx - 2) in set(int(c) for c in i_cols)


def test_aliases_and_sub_methods_build():
    src, dst = _src_dst()
    for method in ("nn", "bilinear", "sublinear", "subnearest"):
        rg = Regridder(src, dst, method=method, extrap="value")
        assert rg.weights.nnz > 0


def test_geom_method_preserves_name_and_approx():
    from aether.build import build_weights

    src, dst = _src_dst()
    w = build_weights(src, dst, method="fast", extrap="value")
    assert w.method == "fast"
    assert w.meta.get("approx") == "bilinear_proxy"
