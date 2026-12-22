"""Synthetic tests for Tier-1 / Tier-2 VerticalRemapper UX."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from aether import Axis, VerticalRemapper, levels, to_pressure, vinterp
from aether.errors import MethodError
from aether.vertical import VerticalGrid, VerticalInterpolator

pytestmark = pytest.mark.v0

def _pres_cube(
    *,
    levels_hpa: np.ndarray,
    ny: int = 3,
    nx: int = 4,
    n_time: int = 2,
    dtype=np.float64,
) -> xr.DataArray:
    n_lev = int(levels_hpa.size)
    # state = level index broadcast (easy to check linear interp)
    base = np.arange(n_lev, dtype=dtype).reshape(n_lev, 1, 1)
    data = np.broadcast_to(base, (n_time, n_lev, ny, nx)).copy()
    return xr.DataArray(
        data,
        dims=("time", "vertical", "y", "x"),
        coords={
            "time": np.arange(n_time),
            "vertical": levels_hpa,
            "y": np.arange(ny),
            "x": np.arange(nx),
        },
        name="TT",
        attrs={"vctype": "pressure"},
    )


def test_levels_pressure_hpa_roundtrip():
    ax = levels.pressure_hpa([1000, 850, 500])
    assert isinstance(ax, Axis)
    assert ax.kind == "pressure"
    np.testing.assert_array_equal(ax.pressure_hpa(), [1000.0, 850.0, 500.0])
    assert Axis.pressure(hpa=[1000, 850, 500]).same_as(ax)


def test_axis_from_dataarray_pressure():
    da = _pres_cube(levels_hpa=np.array([1000.0, 850.0, 700.0, 500.0]))
    ax = Axis.from_dataarray(da)
    assert ax.kind == "pressure"
    np.testing.assert_allclose(ax.pressure_hpa(), da.vertical.values)


def test_vinterp_identity_pressure():
    src_hpa = np.array([1000.0, 850.0, 700.0, 500.0, 250.0])
    da = _pres_cube(levels_hpa=src_hpa)
    out = vinterp(da, to=src_hpa)
    np.testing.assert_allclose(out.values, da.values)
    np.testing.assert_array_equal(out.vertical.values, src_hpa)


def test_vinterp_subsample_linear():
    src_hpa = np.array([1000.0, 850.0, 700.0, 500.0])
    da = _pres_cube(levels_hpa=src_hpa, n_time=1)
    # state at levels is 0,1,2,3 — midpoints in lnP space are not arithmetic mid index
    dst = np.array([1000.0, 700.0, 500.0])
    out = vinterp(da, to=dst, method="linear", extrap="clamp")
    assert out.shape == (1, 3, 3, 4)
    np.testing.assert_array_equal(out.vertical.values, dst)
    # Exact source levels must reproduce source values
    np.testing.assert_allclose(out.sel(vertical=1000).values, 0.0, atol=1e-12)
    np.testing.assert_allclose(out.sel(vertical=700).values, 2.0, atol=1e-12)
    np.testing.assert_allclose(out.sel(vertical=500).values, 3.0, atol=1e-12)


def test_vertical_remapper_dataset_and_aliases():
    src_hpa = np.array([1000.0, 850.0, 500.0])
    tt = _pres_cube(levels_hpa=src_hpa, n_time=1)
    hu = tt.copy(deep=True)
    hu.name = "HU"
    ds = xr.Dataset({"TT": tt, "HU": hu})
    vr = VerticalRemapper(
        levels.pressure_hpa([1000.0, 500.0]),
        method="LINEAR",
        extrap="CLAMPED",
    )
    out = vr(ds)
    assert "TT" in out and "HU" in out
    assert out.TT.attrs["aether_vertical_method"] == "linear"
    assert out.TT.attrs["aether_vertical_extrap"] == "clamped"
    np.testing.assert_allclose(out.TT.sel(vertical=1000).values, 0.0, atol=1e-12)
    np.testing.assert_allclose(out.TT.sel(vertical=500).values, 2.0, atol=1e-12)


def test_to_pressure_convenience():
    da = _pres_cube(levels_hpa=np.array([1000.0, 850.0, 500.0]), n_time=1)
    out = to_pressure(da, [850.0, 500.0])
    np.testing.assert_array_equal(out.vertical.values, [850.0, 500.0])


def test_missing_vertical_dim_errors():
    da = xr.DataArray(np.ones((2, 3)), dims=("y", "x"), name="SF")
    with pytest.raises(MethodError, match="vertical dim"):
        vinterp(da, to=[1000.0, 500.0])


def test_unsupported_height_transition():
    da = _pres_cube(levels_hpa=np.array([1000.0, 850.0]), n_time=1)
    dst = levels.height_agl_m([10.0, 40.0])
    with pytest.raises(MethodError, match="GZ"):
        VerticalRemapper(dst)(da)


def test_tier2_src_dst_pressure():
    src = Axis.pressure(hpa=[1000.0, 850.0, 500.0])
    dst = Axis.pressure(hpa=[850.0, 500.0])
    da = _pres_cube(levels_hpa=src.pressure_hpa(), n_time=1)
    out = VerticalRemapper(src, dst, method="nearest", extrap="clamp")(da)
    np.testing.assert_allclose(out.sel(vertical=850).values, 1.0, atol=1e-12)


def test_sigma_to_pressure_matches_visint():
    # vcode 1001: a=0, b=sigma; P = b * P0
    sigma_src = np.array([0.2, 0.5, 0.9])
    src = levels.sigma(sigma_src)
    dst = levels.pressure_hpa([800.0, 500.0])  # mb; with P0=1000 → sigma 0.8, 0.5
    ny, nx = 2, 2
    n_ij = ny * nx
    # state linear in level index
    state = np.arange(3, dtype=np.float64).reshape(1, 3, 1, 1)
    state = np.broadcast_to(state, (1, 3, ny, nx)).copy()
    da = xr.DataArray(
        state,
        dims=("time", "vertical", "y", "x"),
        coords={"time": [0], "vertical": sigma_src, "y": [0, 1], "x": [0, 1]},
        name="TT",
        attrs={"vctype": "sigma"},
    )
    p0 = xr.DataArray(
        np.full((ny, nx), 1000.0),
        dims=("y", "x"),
        name="P0",
        attrs={"units": "hPa"},
    )
    ds = xr.Dataset({"TT": da, "P0": p0})

    out = VerticalRemapper(
        src,
        dst,
        method="linear",
        extrap="clamp",
        companions={"p0": ds["P0"]},
    )(ds[["TT"]])

    # Reference Visint
    src_g = VerticalGrid.from_ab(1001, np.zeros(3), sigma_src)
    dst_g = VerticalGrid.from_ab(2001, dst.pressure_pa())
    vi = VerticalInterpolator()
    vi.videfset(dst_g, src_g, np.full(n_ij, 1000.0))
    vi.visetopt("interptype", "linear")
    vi.visetopt("extraptype", "clamped")
    cols = np.moveaxis(state.reshape(1, 3, ny, nx), 1, -1).reshape(n_ij, 3)
    ref = vi.visint(cols)
    got = np.moveaxis(out.TT.values[0], 0, -1).reshape(n_ij, 2)
    np.testing.assert_allclose(got, ref, atol=1e-12)


def test_from_dataarray_ignores_nan_hyb_on_pressure_2001():
    """boreal-io PRESSURE_2001 cubes carry all-NaN hyb_a; still pressure, not hybrid."""
    lev = np.array([1000.0, 850.0, 500.0])
    da = xr.DataArray(
        np.zeros((3, 2, 2)),
        dims=("vertical", "y", "x"),
        coords={
            "vertical": (
                "vertical",
                lev,
                {
                    "fst_vctype": "PRESSURE_2001",
                    "fst_vcode": 2001,
                    "standard_name": "air_pressure",
                    "units": "hPa",
                },
            ),
            "hyb_a": ("vertical", np.full(3, np.nan)),
            "hyb_b": ("vertical", np.full(3, np.nan)),
        },
        name="TT",
        attrs={"vctype": "PRESSURE_2001"},
    )
    ax = levels.from_dataarray(da)
    assert ax.kind == "pressure"
    np.testing.assert_allclose(ax.pressure_hpa(), lev)


def test_eta_genab_1002_tables_match_vgrid():
    """vgrid C_genab_1002: a = (1 − η)·ptop_Pa, b = η."""
    eta = np.array([0.878, 0.5446, 0.3602, 0.2149, 0.1334])
    ptop_pa = 1000.0  # 10 hPa
    ax = levels.eta(eta, ptop_pa=ptop_pa)
    assert ax.kind == "eta" and ax.vcode == 1002
    np.testing.assert_allclose(ax.a, (1.0 - eta) * ptop_pa)
    np.testing.assert_allclose(ax.b, eta)


def test_from_dataarray_sigma_plus_pt_becomes_eta():
    """boreal-io SIGMA_1001 + Spooki PT → Axis.eta (IV/16,20 regeta fixtures)."""
    import xarray as xr

    eta = np.array([1.0, 0.878, 0.5])
    da = xr.DataArray(
        np.zeros((3, 2, 2)),
        dims=("vertical", "y", "x"),
        coords={
            "vertical": (
                "vertical",
                eta,
                {"standard_name": "atmosphere_sigma_coordinate", "fst_vctype": "SIGMA_1001"},
            )
        },
        attrs={"aether_ptop_pa": 1000.0},
        name="TT",
    )
    ax = levels.from_dataarray(da)
    assert ax.kind == "eta" and ax.vcode == 1002
    np.testing.assert_allclose(ax.a, (1.0 - eta) * 1000.0)


def test_remapper_upgrades_sigma_dst_when_pt_in_dataset():
    """Destination-first sigma Axis + Dataset PT → ETA lnP (Spooki hybrid→regeta)."""
    import xarray as xr

    sigma_src = np.array([1.0, 0.8, 0.5, 0.2])
    # Legacy HY-style hybrid tables (linear A+B·P0); a in Pa after Axis.hybrid.
    a = np.array([0.0, 2000.0, 5000.0, 8000.0])
    b = np.array([1.0, 0.8, 0.5, 0.2])
    src = levels.hybrid(5001, a=a, b=b, values=sigma_src)
    dst_sigma = levels.sigma([0.9, 0.4])
    tt = xr.DataArray(
        np.arange(4, dtype=np.float64).reshape(4, 1, 1),
        dims=("vertical", "y", "x"),
        coords={"vertical": sigma_src, "y": [0], "x": [0]},
        name="TT",
    )
    # Attach hybrid tables on the field so from_dataarray sees hybrid source.
    tt = tt.assign_coords(
        hyb_a=("vertical", a),
        hyb_b=("vertical", b),
    )
    tt.coords["vertical"].attrs["fst_vcode"] = 5001
    p0 = xr.DataArray([[1000.0]], dims=("y", "x"), name="P0")
    pt = xr.DataArray([[10.0]], dims=("y", "x"), name="PT")  # hPa
    ds = xr.Dataset({"TT": tt, "P0": p0, "PT": pt})
    out = VerticalRemapper(dst_sigma, method="linear", extrap="clamp", companions={"p0": p0, "pt": pt})(ds)
    assert out.TT.attrs.get("aether_vertical_dst_kind") == "eta"
    # Pure-sigma dest would disagree with ETA lnP; finite output is enough here.
    assert np.isfinite(out.TT.values).all()


def test_sigma_to_hybrid_matches_visint():
    """Spooki IV eta→hybrid: Visint lnP with both ends non-pressure."""
    from aether.vertical._visint import VerticalGrid, VerticalInterpolator

    sigma_src = np.array([0.2, 0.5, 0.9])
    src = levels.sigma(sigma_src)
    a = np.array([0.0, 10000.0], dtype=np.float64)
    b = np.array([1.0, 0.5], dtype=np.float64)
    dst = levels.hybrid(5002, a=a, b=b, pref=80000.0)
    ny, nx = 2, 2
    n_ij = ny * nx
    state = np.broadcast_to(np.arange(3, dtype=np.float64).reshape(1, 3, 1, 1), (1, 3, ny, nx)).copy()
    da = xr.DataArray(
        state,
        dims=("time", "vertical", "y", "x"),
        coords={"time": [0], "vertical": sigma_src, "y": [0, 1], "x": [0, 1]},
        name="TT",
        attrs={"vctype": "sigma"},
    )
    p0 = xr.DataArray(np.full((ny, nx), 1000.0), dims=("y", "x"), name="P0", attrs={"units": "hPa"})
    out = VerticalRemapper(dst, method="linear", extrap="clamp", companions={"p0": p0})(
        xr.Dataset({"TT": da, "P0": p0})[["TT"]]
    )
    src_g = VerticalGrid.from_ab(1001, np.zeros(3), sigma_src)
    dst_g = VerticalGrid.from_ab(5002, a, b, pref=80000.0)
    vi = VerticalInterpolator()
    vi.videfset(dst_g, src_g, np.full(n_ij, 1000.0))
    vi.visetopt("interptype", "linear")
    vi.visetopt("extraptype", "clamped")
    cols = np.moveaxis(state.reshape(1, 3, ny, nx), 1, -1).reshape(n_ij, 3)
    ref = vi.visint(cols)
    got = np.moveaxis(out.TT.values[0], 0, -1).reshape(n_ij, 2)
    np.testing.assert_allclose(got, ref, atol=1e-12)


def test_pressure_to_hybrid_matches_visint():
    """Spooki IV millibar→hybrid: Visint lnP with dest hybrid A/B + P0."""
    from aether.vertical._visint import VerticalGrid, VerticalInterpolator

    src = levels.pressure_hpa([1000.0, 850.0, 500.0, 250.0])
    # Simple hybrid: a in Pa, b dimensionless (vcode 5002-style linear).
    a = np.array([0.0, 10000.0, 20000.0], dtype=np.float64)
    b = np.array([1.0, 0.5, 0.1], dtype=np.float64)
    dst = levels.hybrid(5002, a=a, b=b, pref=80000.0)
    ny, nx = 2, 2
    n_ij = ny * nx
    state = np.arange(4, dtype=np.float64).reshape(1, 4, 1, 1)
    state = np.broadcast_to(state, (1, 4, ny, nx)).copy()
    da = xr.DataArray(
        state,
        dims=("time", "vertical", "y", "x"),
        coords={"time": [0], "vertical": src.pressure_hpa(), "y": [0, 1], "x": [0, 1]},
        name="TT",
        attrs={"vctype": "PRESSURE_2001"},
    )
    p0 = xr.DataArray(
        np.full((ny, nx), 1000.0),
        dims=("y", "x"),
        name="P0",
        attrs={"units": "hPa"},
    )
    out = VerticalRemapper(
        dst,
        method="linear",
        extrap="clamp",
        companions={"p0": p0},
    )(xr.Dataset({"TT": da, "P0": p0})[["TT"]])

    src_g = VerticalGrid.from_ab(2001, src.pressure_pa())
    dst_g = VerticalGrid.from_ab(5002, a, b, pref=80000.0)
    vi = VerticalInterpolator()
    vi.videfset(dst_g, src_g, np.full(n_ij, 1000.0))
    vi.visetopt("interptype", "linear")
    vi.visetopt("extraptype", "clamped")
    cols = np.moveaxis(state.reshape(1, 4, ny, nx), 1, -1).reshape(n_ij, 4)
    ref = vi.visint(cols)
    got = np.moveaxis(out.TT.values[0], 0, -1).reshape(n_ij, 3)
    np.testing.assert_allclose(got, ref, atol=1e-12)
    assert out.TT.attrs["aether_vertical_dst_kind"] == "hybrid"


def test_sigma_accepts_model_top_zero():
    ax = levels.sigma([0.0, 0.5, 1.0])
    np.testing.assert_array_equal(ax.b, [0.0, 0.5, 1.0])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        levels.sigma([-0.1, 1.0])


def test_sigma_zero_level_nearest_to_pressure():
    # Spooki eta fixtures carry sigma 0.0 (top); NEAREST onto mb must stay finite.
    sigma_src = np.array([0.0, 0.5, 1.0])
    ny, nx = 2, 2
    state = np.broadcast_to(np.arange(3, dtype=np.float64).reshape(1, 3, 1, 1), (1, 3, ny, nx)).copy()
    da = xr.DataArray(
        state,
        dims=("time", "vertical", "y", "x"),
        coords={"time": [0], "vertical": sigma_src, "y": [0, 1], "x": [0, 1]},
        name="TT",
        attrs={"vctype": "sigma"},
    )
    p0 = xr.DataArray(np.full((ny, nx), 1000.0), dims=("y", "x"), name="P0", attrs={"units": "hPa"})
    out = VerticalRemapper(
        levels.sigma(sigma_src),
        levels.pressure_hpa([900.0, 400.0]),
        method="nearest",
        extrap="clamp",
        companions={"p0": p0},
    )(xr.Dataset({"TT": da})[["TT"]])
    np.testing.assert_allclose(out.TT.sel(vertical=900).values, 2.0)
    np.testing.assert_allclose(out.TT.sel(vertical=400).values, 1.0)


def test_hybrid_requires_surface_at_construct_when_src_given():
    src = levels.hybrid(5002, a=[0.0, 0.0], b=[0.5, 0.9], pref=80000.0)
    dst = levels.pressure_hpa([850.0])
    with pytest.raises(MethodError, match="surface"):
        VerticalRemapper(src, dst)


def test_visint_fixed_guides_reach_extrap_levels():
    """Spooki --valueAbove/--valueBelow must not stay at visint's 0.0 default (IV/41)."""
    # sigma→pressure uses Visint (not ZRef); P = σ·P0 → 200/500/900 hPa.
    sigma_src = np.array([0.2, 0.5, 0.9])
    ny, nx = 2, 2
    state = np.broadcast_to(
        np.array([10.0, 20.0, 30.0]).reshape(1, 3, 1, 1), (1, 3, ny, nx)
    ).copy()
    da = xr.DataArray(
        state,
        dims=("time", "vertical", "y", "x"),
        coords={
            "time": [0],
            "vertical": ("vertical", sigma_src, {"standard_name": "atmosphere_sigma_coordinate"}),
            "y": [0, 1],
            "x": [0, 1],
        },
        name="TT",
        attrs={"vctype": "sigma"},
    )
    p0 = xr.DataArray(
        np.full((ny, nx), 1000.0), dims=("y", "x"), name="P0", attrs={"units": "hPa"}
    )
    out = VerticalRemapper(
        levels.pressure_hpa([1.0, 500.0, 1100.0]),
        method="linear",
        extrap="fixed",
        extrap_value_above=777.7,
        extrap_value_below=-777.7,
        companions={"p0": p0},
    )(xr.Dataset({"TT": da, "P0": p0}))
    # Orientation matches Spooki IV/41: low-P → valueBelow, high-P → valueAbove.
    np.testing.assert_allclose(out.TT.sel(vertical=1.0).values, -777.7, atol=1e-6)
    np.testing.assert_allclose(out.TT.sel(vertical=500.0).values, 20.0, atol=1e-6)
    np.testing.assert_allclose(out.TT.sel(vertical=1100.0).values, 777.7, atol=1e-6)
