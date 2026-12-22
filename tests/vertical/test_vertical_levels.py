"""V0 property tests for vertical vgrid level cubes (no SSM)."""

from __future__ import annotations

import numpy as np
import pytest

from aether.errors import MethodError
from aether.vertical import level_cubes as levels
from aether.vertical import levels_visint_lnp_mb, select_ab
from aether.vertical._levels import levels_numpy, select_ab_numpy

pytestmark = pytest.mark.v0

def test_select_ab_momentum_then_thermo():
    ip1_m = np.array([10, 20])
    a_m = np.array([1.0, 2.0])
    b_m = np.array([0.1, 0.2])
    ip1_t = np.array([15, 25])
    a_t = np.array([9.0, 8.0])
    b_t = np.array([0.9, 0.8])
    a, b = select_ab_numpy(
        np.array([20, 15, 10]),
        ip1_m=ip1_m,
        a_m=a_m,
        b_m=b_m,
        ip1_t=ip1_t,
        a_t=a_t,
        b_t=b_t,
    )
    np.testing.assert_allclose(a, [2.0, 9.0, 1.0])
    np.testing.assert_allclose(b, [0.2, 0.9, 0.1])
    with pytest.raises(ValueError):
        select_ab(np.array([99]), ip1_m=ip1_m, a_m=a_m, b_m=b_m)


def test_levels_2001_pa_and_ln():
    a = np.array([100000.0, 85000.0, 50000.0])
    p = levels_numpy(2001, a=a, in_log=False, n_ij=2)
    assert p.shape == (2, 3)
    np.testing.assert_allclose(p[0], a)
    np.testing.assert_allclose(p[1], a)
    ln = levels_numpy(2001, a=a, in_log=True, n_ij=1)
    np.testing.assert_allclose(ln[0], np.log(a))


def test_levels_1001_sigma():
    a = np.array([0.0, 0.0])
    b = np.array([1.0, 0.5])
    p0 = np.array([100000.0, 98000.0])
    out = levels_numpy(1001, a=a, b=b, p0=p0, in_log=False)
    np.testing.assert_allclose(out[:, 0], p0)
    np.testing.assert_allclose(out[:, 1], 0.5 * p0)
    ln = levels_numpy(1001, a=a, b=b, p0=p0, in_log=True)
    np.testing.assert_allclose(ln, np.log(out))


def test_levels_5005_hybrid():
    pref = 80000.0
    a = np.array([np.log(pref), np.log(pref) - 1.0])
    b = np.array([1.0, 0.5])
    p0 = np.array([100000.0, 90000.0])
    ln = levels_numpy(5005, a=a, b=b, p0=p0, pref=pref, in_log=True)
    s = np.log(p0 / pref)
    expect = np.column_stack([a[0] + b[0] * s, a[1] + b[1] * s])
    np.testing.assert_allclose(ln, expect)
    p = levels_numpy(5005, a=a, b=b, p0=p0, pref=pref, in_log=False)
    np.testing.assert_allclose(p, np.exp(expect))


def test_levels_5005_surface_force():
    pref = 80000.0
    a = np.array([np.log(50000.0), 0.0])
    b = np.array([0.0, 1.0])
    p0 = np.array([101325.0, 98000.0])
    hyb = np.array([0.5, 1.0])
    kind = np.array([5, 5])
    p = levels_numpy(
        5005,
        a=a,
        b=b,
        p0=p0,
        pref=pref,
        in_log=False,
        hyb=hyb,
        kind=kind,
    )
    np.testing.assert_allclose(p[:, 1], p0)
    # without force, second column would be exp(a+b*s)
    p_noforce = levels_numpy(5005, a=a, b=b, p0=p0, pref=pref, in_log=False)
    assert not np.allclose(p_noforce[:, 1], p0)


def test_levels_visint_mb_shift():
    a = np.array([100000.0, 50000.0])
    ln_pa = levels(2001, a=a, in_log=True, n_ij=1)
    ln_mb = levels_visint_lnp_mb(2001, a=a, in_log=True, n_ij=1)
    np.testing.assert_allclose(ln_mb, ln_pa + np.log(0.01))
    p_mb = levels_visint_lnp_mb(2001, a=a, in_log=False, n_ij=1)
    np.testing.assert_allclose(p_mb[0], a * 0.01)


def test_levels_rejects_unknown_vcode():
    with pytest.raises(MethodError):
        levels(9999, a=np.array([1.0]), n_ij=1)


def test_public_levels_match_numpy():
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([1.0, 0.7, 0.3])
    p0 = np.linspace(95000.0, 102000.0, 4)
    got = levels(1001, a=a, b=b, p0=p0, in_log=True)
    ref = levels_numpy(1001, a=a, b=b, p0=p0, in_log=True)
    np.testing.assert_allclose(got, ref, atol=1e-12)


def test_select_abc_m_t_w():
    from aether.vertical._levels import select_abc_numpy

    a, b, c = select_abc_numpy(
        np.array([10, 20, 30]),
        ip1_m=np.array([10]),
        a_m=np.array([1.0]),
        b_m=np.array([0.1]),
        c_m=np.array([0.01]),
        ip1_t=np.array([20]),
        a_t=np.array([2.0]),
        b_t=np.array([0.2]),
        c_t=np.array([0.02]),
        ip1_w=np.array([30]),
        a_w=np.array([3.0]),
        b_w=np.array([0.3]),
        c_w=np.array([0.03]),
    )
    np.testing.assert_allclose(a, [1.0, 2.0, 3.0])
    np.testing.assert_allclose(c, [0.01, 0.02, 0.03])


def test_levels_5100():
    pref = 80000.0
    a = np.array([np.log(pref), np.log(pref) - 1.0])
    b = np.array([1.0, 0.5])
    c = np.array([0.0, 0.25])
    p0 = np.array([100000.0, 90000.0])
    p0ls = np.array([95000.0, 88000.0])
    ln = levels_numpy(
        5100, a=a, b=b, c=c, p0=p0, p0_ls=p0ls, pref=pref, in_log=True
    )
    s = np.log(p0 / pref)
    sl = np.log(p0ls / pref)
    expect = np.column_stack(
        [a[0] + b[0] * s + c[0] * sl, a[1] + b[1] * s + c[1] * sl]
    )
    np.testing.assert_allclose(ln, expect)


def test_levels_4001_and_rejects_in_log():
    a = np.array([0.0, 150.0, 1000.0])
    out = levels_numpy(4001, a=a, in_log=False, n_ij=2)
    np.testing.assert_allclose(out[0], a)
    with pytest.raises(MethodError):
        levels_numpy(4001, a=a, in_log=True, n_ij=1)


def test_levels_21001_height_force():
    a = np.array([10.0, 0.0])
    b = np.array([0.5, 1.0])
    c = np.array([0.1, 0.0])
    zs = np.array([100.0, 200.0])
    zls = np.array([50.0, 80.0])
    out = levels_numpy(
        21001,
        a=a,
        b=b,
        c=c,
        p0=zs,
        p0_ls=zls,
        in_log=False,
        hyb=np.array([100.0, 0.0]),
        kind=np.array([21, 21]),
    )
    np.testing.assert_allclose(out[:, 0], a[0] + b[0] * zs + c[0] * zls)
    np.testing.assert_allclose(out[:, 1], zs)
    out2 = levels_numpy(
        21001, a=a, b=b, c=c, p0=zs, in_log=False
    )  # z_ls defaults to zs
    np.testing.assert_allclose(out2[:, 0], a[0] + b[0] * zs + c[0] * zs)


def test_visint_rejects_height():
    with pytest.raises(MethodError):
        levels_visint_lnp_mb(4001, a=np.array([1.0]), in_log=False, n_ij=1)
