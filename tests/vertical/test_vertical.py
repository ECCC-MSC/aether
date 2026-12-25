"""V0 property tests for vertical FindPos + interps (no SSM)."""

from __future__ import annotations

import numpy as np
import pytest

from aether.errors import MethodError
from aether.vertical import (
    find_pos,
    interp,
    interp_cubic_lagrange,
    interp_cubic_with_derivs,
    interp_linear,
    interp_nearest,
)
from aether.vertical._numpy import (
    find_pos_numpy,
    interp_cubic_lagrange_numpy,
    interp_cubic_with_derivs_numpy,
    interp_linear_numpy,
    interp_nearest_numpy,
)

pytestmark = pytest.mark.v0


def test_find_pos_n2_always_zero():
    v_src = np.array([[1.0, 2.0]])
    v_dst = np.array([[0.5, 1.5, 2.5]])
    posn = find_pos_numpy(v_src, v_dst)
    assert posn.shape == (1, 3)
    assert np.all(posn == 0)


def test_identity_ascending():
    v = np.log(np.linspace(100.0, 1000.0, 8)).reshape(1, -1)
    state = (3.0 + 2.0 * v).copy()
    out = interp_linear_numpy(v, state, v)
    np.testing.assert_allclose(out, state, rtol=0, atol=1e-12)


def test_identity_descending():
    v = np.log(np.linspace(1000.0, 100.0, 8)).reshape(1, -1)
    state = (1.0 - 0.5 * v).copy()
    out = interp_linear_numpy(v, state, v)
    np.testing.assert_allclose(out, state, rtol=0, atol=1e-12)


def test_interior_linear_slope():
    v_src = np.array([[0.0, 1.0, 2.0, 3.0]])
    state = np.array([[10.0, 20.0, 30.0, 40.0]])
    v_dst = np.array([[0.5, 1.5, 2.5]])
    out = interp_linear_numpy(v_src, state, v_dst)
    np.testing.assert_allclose(out, [[15.0, 25.0, 35.0]], rtol=0, atol=1e-12)


def test_clamp_ascending_past_edges():
    v_src = np.array([[0.0, 1.0, 2.0]])
    state = np.array([[1.0, 2.0, 3.0]])
    v_dst = np.array([[-1.0, 0.0, 2.0, 3.0]])
    out = interp_linear_numpy(v_src, state, v_dst)
    np.testing.assert_allclose(out, [[1.0, 1.0, 3.0, 3.0]], rtol=0, atol=1e-12)


def test_clamp_descending_past_edges():
    v_src = np.array([[2.0, 1.0, 0.0]])
    state = np.array([[3.0, 2.0, 1.0]])
    v_dst = np.array([[-1.0, 0.0, 2.0, 3.0]])
    out = interp_linear_numpy(v_src, state, v_dst)
    np.testing.assert_allclose(out, [[1.0, 1.0, 3.0, 3.0]], rtol=0, atol=1e-12)


def test_multi_column_broadcast_levels():
    v_src = np.array([[0.0, 1.0, 2.0]])
    state = np.array([[0.0, 1.0, 2.0], [10.0, 11.0, 12.0]])
    v_dst = np.array([[0.5, 1.5], [0.5, 1.5]])
    out = interp_linear_numpy(v_src, state, v_dst)
    np.testing.assert_allclose(out, [[0.5, 1.5], [10.5, 11.5]], rtol=0, atol=1e-12)


def test_public_api_rejects_surface_extrap():
    v = np.array([[0.0, 1.0]])
    with pytest.raises(MethodError):
        interp_linear(v, v, v, extrap="surface")


def test_lapserate_ascending_formula():
    from aether.vertical._numpy import apply_extrap_numpy, find_pos_numpy

    v_src = np.array([[0.0, 1.0, 2.0]])
    state = np.array([[10.0, 20.0, 30.0]])
    v_dst = np.array([[-1.0, 0.5, 3.0]])
    posn = find_pos_numpy(v_src, v_dst)
    clamped = interp_linear_numpy(v_src, state, v_dst, posn=posn)
    out = apply_extrap_numpy(
        v_src,
        state,
        v_dst,
        posn,
        clamped,
        mode="lapserate",
        guide_down=2.0,
        guide_up=5.0,
    )
    # below: 10 + 2*(-1-0) = 8; interior 15; above: 30 + 5*(3-2) = 35
    np.testing.assert_allclose(out, [[8.0, 15.0, 35.0]], atol=1e-12)
    got = interp_linear(
        v_src,
        state,
        v_dst,
        extrap="lapserate",
        extrap_guide_down=2.0,
        extrap_guide_up=5.0,
    )
    np.testing.assert_allclose(got, out, atol=1e-12)


def test_fixed_descending_formula():
    v_src = np.array([[2.0, 1.0, 0.0]])
    state = np.array([[30.0, 20.0, 10.0]])
    v_dst = np.array([[-1.0, 1.0, 3.0]])
    out = interp_linear(
        v_src,
        state,
        v_dst,
        extrap="fixed",
        extrap_guide_down=-99.0,
        extrap_guide_up=42.0,
    )
    # dest -1 below lowest (0) → guide_down; 1 interior; 3 above highest (2) → guide_up
    np.testing.assert_allclose(out, [[-99.0, 20.0, 42.0]], atol=1e-12)


def test_abort_raises_outside_range():
    from aether.errors import ExtrapAbort

    v_src = np.array([[0.0, 1.0, 2.0]])
    state = np.array([[1.0, 2.0, 3.0]])
    v_dst = np.array([[-0.5, 1.0]])
    with pytest.raises(ExtrapAbort):
        interp_linear(v_src, state, v_dst, extrap="abort")
    # interior-only dest does not abort
    ok = interp_linear(v_src, state, np.array([[0.0, 1.0, 2.0]]), extrap="abort")
    np.testing.assert_allclose(ok, [[1.0, 2.0, 3.0]], atol=1e-12)


def test_abort_interior_unchanged_from_clamp():
    from aether.errors import ExtrapAbort

    v_src = np.array([[0.0, 1.0, 2.0, 3.0]])
    state = np.array([[10.0, 20.0, 30.0, 40.0]])
    v_dst = np.array([[0.5, 1.5, 2.5]])
    a = interp_linear(v_src, state, v_dst, extrap="clamped")
    b = interp_linear(v_src, state, v_dst, extrap="abort")
    np.testing.assert_allclose(a, b, atol=1e-12)
    with pytest.raises(ExtrapAbort):
        interp_nearest(v_src, state, np.array([[-1.0]]), extrap="abort")


def test_public_api_matches_numpy_reference():
    v_src = np.array([[0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0]])
    state = 5.0 + 2.0 * v_src
    v_dst = np.array([[-1.0, 0.5, 2.5, 4.0], [-1.0, 0.5, 2.5, 4.0]])
    ref = interp_linear_numpy(v_src, state, v_dst)
    got = interp_linear(v_src, state, v_dst)
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12)
    posn = find_pos(v_src, v_dst)
    np.testing.assert_array_equal(posn, find_pos_numpy(v_src, v_dst))


def test_nearest_picks_closer():
    v_src = np.array([[0.0, 1.0, 2.0]])
    state = np.array([[10.0, 20.0, 30.0]])
    v_dst = np.array([[0.4, 0.6]])
    out = interp_nearest_numpy(v_src, state, v_dst)
    np.testing.assert_allclose(out, [[10.0, 20.0]], rtol=0, atol=1e-12)


def test_nearest_exact_tie_keeps_upper_sample():
    """aether-spec i2_nearest_tie: float64 strict < keeps the upper sample.

    The old float32 ``<=`` kept the FindPos lower index to match Spooki IV/51.
    Stock Interp1D_NearestNeighbour_X8 does not.
    """
    v_src = np.array([[0.0, 2.0]])
    state = np.array([[10.0, 20.0]])
    v_dst = np.array([[1.0]])
    out = interp_nearest_numpy(v_src, state, v_dst)
    np.testing.assert_allclose(out, [[20.0]], rtol=0, atol=1e-12)


def test_nearest_identity():
    v = np.linspace(0.0, 5.0, 6).reshape(1, -1)
    state = 2.0 * v
    np.testing.assert_allclose(interp_nearest_numpy(v, state, v), state, rtol=0, atol=1e-12)


def test_linear_smoother_than_nearest_on_downsample():
    v_src = np.linspace(0.0, 10.0, 21).reshape(1, -1)
    state = 3.0 + 2.0 * v_src
    v_dst = np.linspace(0.5, 9.5, 10).reshape(1, -1)
    truth = 3.0 + 2.0 * v_dst
    err_lin = np.mean(np.abs(interp_linear_numpy(v_src, state, v_dst) - truth))
    err_nn = np.mean(np.abs(interp_nearest_numpy(v_src, state, v_dst) - truth))
    assert err_lin <= err_nn + 1e-15


def test_cubic_lagrange_clamp_and_identity():
    v = np.linspace(0.0, 5.0, 8).reshape(1, -1)
    state = 1.0 + 0.5 * v
    np.testing.assert_allclose(interp_cubic_lagrange_numpy(v, state, v), state, rtol=0, atol=1e-10)
    v_dst = np.array([[-1.0, 6.0]])
    out = interp_cubic_lagrange_numpy(v, state, v_dst)
    np.testing.assert_allclose(out, [[state[0, 0], state[0, -1]]], atol=1e-12)


def test_cubic_with_derivs_linear_field():
    v = np.linspace(0.0, 4.0, 9).reshape(1, -1)
    state = 7.0 + 3.0 * v
    deriv = np.full_like(state, 3.0)
    v_dst = np.array([[0.5, 1.5, 3.5]])
    out, dout = interp_cubic_with_derivs_numpy(v, state, deriv, v_dst)
    np.testing.assert_allclose(out, 7.0 + 3.0 * v_dst, rtol=0, atol=1e-10)
    np.testing.assert_allclose(dout, np.full_like(out, 3.0), rtol=0, atol=1e-10)


def test_interp_dispatcher():
    v = np.linspace(0.0, 3.0, 5).reshape(1, -1)
    state = v.copy()
    deriv = np.ones_like(state)
    a = interp(v, state, v, method="nearestneighbour")
    b = interp(v, state, v, method="linear")
    c = interp(v, state, v, method="cubiclagrange")
    d, dd = interp(v, state, v, method="cubicwithderivs", state_deriv_src=deriv)
    np.testing.assert_allclose(a, state, atol=1e-12)
    np.testing.assert_allclose(b, state, atol=1e-12)
    np.testing.assert_allclose(c, state, atol=1e-10)
    np.testing.assert_allclose(d, state, atol=1e-10)
    with pytest.raises(MethodError):
        interp(v, state, v, method="nope")


def test_public_nearest_lagrange_match_numpy():
    v_src = np.linspace(0.0, 4.0, 9).reshape(1, -1)
    state = 2.0 + v_src
    v_dst = np.array([[-0.5, 0.75, 2.25, 4.5]])
    np.testing.assert_allclose(
        interp_nearest(v_src, state, v_dst),
        interp_nearest_numpy(v_src, state, v_dst),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        interp_cubic_lagrange(v_src, state, v_dst),
        interp_cubic_lagrange_numpy(v_src, state, v_dst),
        atol=1e-12,
    )
    deriv = np.ones_like(state)
    g1, d1 = interp_cubic_with_derivs(v_src, state, deriv, v_dst)
    g2, d2 = interp_cubic_with_derivs_numpy(v_src, state, deriv, v_dst)
    np.testing.assert_allclose(g1, g2, atol=1e-12)
    np.testing.assert_allclose(d1, d2, atol=1e-12)


def test_zref_facade_option_maps_and_rejects():
    from aether.vertical import (
        LVL_HYBRID,
        LVL_PRES,
        ZRefInterpolator,
        map_extrap_degree,
        map_interp_degree,
    )

    assert map_interp_degree("NEAREST") == "nearestneighbour"
    assert map_interp_degree("LINEAR") == "linear"
    assert map_interp_degree("CUBIC") == "cubiclagrange"
    assert map_interp_degree("CUBICWITHDERIVS") == "cubicwithderivs"
    assert map_extrap_degree("CLAMPED") == "clamped"
    assert map_extrap_degree("LAPSERATE") == "lapserate"
    with pytest.raises(MethodError, match="CLAMPED"):
        map_extrap_degree("FIXED")
    with pytest.raises(MethodError, match="CLAMPED"):
        map_extrap_degree("abort")

    zr = ZRefInterpolator()
    zr.set_option("INTERP_DEGREE", "LINEAR")
    zr.set_option("EXTRAP_DEGREE", "CLAMPED")
    with pytest.raises(MethodError, match="LVL_PRES"):
        zr.define(
            dst_type=LVL_HYBRID,
            dst_levels=np.array([0.1, 0.5]),
            src_type=LVL_PRES,
            src_levels=np.array([100.0, 500.0, 1000.0]),
            ni=1,
            nj=1,
        )


def test_zref_facade_pres_linear_matches_interp():
    from aether.vertical import LVL_PRES, ZRefInterpolator, interp

    src_mb = np.array([100.0, 300.0, 600.0, 1000.0])
    dst_mb = np.array([200.0, 500.0, 800.0])
    n_ij = 2
    zr = ZRefInterpolator()
    zr.set_option("INTERP_DEGREE", "LINEAR")
    zr.set_option("EXTRAP_DEGREE", "CLAMPED")
    zr.define(
        dst_type=LVL_PRES,
        dst_levels=dst_mb,
        src_type=LVL_PRES,
        src_levels=src_mb,
        ni=2,
        nj=1,
    )
    v_src = np.log(src_mb)
    v_dst = np.log(dst_mb)
    # analytic f = 1 + 2 ln p + 0.1 (ln p)^2
    lnp = np.broadcast_to(v_src, (n_ij, src_mb.size))
    state = 1.0 + 2.0 * lnp + 0.1 * lnp * lnp
    out = zr.interp(state)
    ref = interp(
        np.ascontiguousarray(lnp.copy()),
        state,
        np.ascontiguousarray(np.broadcast_to(v_dst, (n_ij, dst_mb.size)).copy()),
        method="linear",
        extrap="clamped",
    )
    np.testing.assert_allclose(out, ref, atol=1e-12)


def test_from_dataarray_hyb_a_units_explicit_pa_conversion() -> None:
    """Axis.from_dataarray converts vcode=5001 hyb_a from explicit hPa to Pa only."""
    import xarray as xr

    from aether.vertical import Axis

    hyb_a_hpa = np.array([0.0, 50.0, 100.0], dtype=np.float64)
    hyb_b = np.array([1.0, 0.5, 0.0], dtype=np.float64)
    vcoord = xr.Variable(
        "vertical",
        np.array([1.0, 0.5, 0.0], dtype=np.float64),
        attrs={"fst_vcode": 5001, "fst_vctype": "HYBRID"},
    )

    da_hpa = xr.DataArray(
        np.zeros((3, 2, 2), dtype=np.float64),
        dims=("vertical", "y", "x"),
        coords={
            "vertical": vcoord,
            "hyb_a": ("vertical", hyb_a_hpa, {"units": "hPa"}),
            "hyb_b": ("vertical", hyb_b),
        },
    )
    ax_hpa = Axis.from_dataarray(da_hpa)
    np.testing.assert_allclose(ax_hpa.a, hyb_a_hpa * 100.0)

    da_pa = da_hpa.assign_coords(hyb_a=("vertical", hyb_a_hpa * 100.0, {"units": "Pa"}))
    ax_pa = Axis.from_dataarray(da_pa)
    np.testing.assert_allclose(ax_pa.a, hyb_a_hpa * 100.0)

    da_unitless = da_hpa.assign_coords(hyb_a=("vertical", hyb_a_hpa))
    ax_unitless = Axis.from_dataarray(da_unitless)
    np.testing.assert_allclose(ax_unitless.a, hyb_a_hpa)
