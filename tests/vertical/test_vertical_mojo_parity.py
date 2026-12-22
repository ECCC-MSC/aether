"""Mojo ↔ NumPy parity for vertical FindPos + all M0/M1 interps."""

from __future__ import annotations

import numpy as np
import pytest

from aether import _mojo
from aether.vertical._numpy import (
    find_pos_numpy,
    interp_cubic_lagrange_numpy,
    interp_cubic_with_derivs_numpy,
    interp_linear_numpy,
    interp_nearest_numpy,
)

pytestmark = [
    pytest.mark.v0,
    pytest.mark.skipif(not _mojo.available(), reason="Mojo kernels unavailable"),
]

def test_mojo_find_pos_matches_numpy():
    rng = np.random.default_rng(0)
    for ascending in (True, False):
        levels = np.linspace(0.0, 5.0, 9)
        if not ascending:
            levels = levels[::-1].copy()
        v_src = np.broadcast_to(levels, (4, levels.size)).copy()
        v_dst = rng.uniform(-1.0, 6.0, size=(4, 11))
        np.testing.assert_array_equal(
            _mojo.find_pos(v_src, v_dst), find_pos_numpy(v_src, v_dst)
        )


def test_mojo_interp_linear_matches_numpy():
    v_src = np.array([[0.0, 1.0, 2.0, 3.0], [3.0, 2.0, 1.0, 0.0]])
    state = np.array([[1.0, 2.0, 3.0, 4.0], [40.0, 30.0, 20.0, 10.0]])
    v_dst = np.array([[-1.0, 0.5, 1.5, 3.5], [-0.5, 0.5, 2.5, 3.5]])
    ref = interp_linear_numpy(v_src, state, v_dst)
    got = _mojo.interp_linear(v_src, state, v_dst)
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12)


def test_mojo_nearest_matches_numpy():
    v_src = np.linspace(0.0, 5.0, 11).reshape(1, -1)
    state = 2.0 * v_src
    v_dst = np.array([[-1.0, 0.4, 2.6, 5.5]])
    np.testing.assert_allclose(
        _mojo.interp_nearest(v_src, state, v_dst),
        interp_nearest_numpy(v_src, state, v_dst),
        atol=1e-12,
    )


def test_mojo_cubic_lagrange_matches_numpy():
    v_src = np.linspace(0.0, 4.0, 9).reshape(1, -1)
    state = 1.0 + 0.5 * v_src + 0.01 * v_src**2
    v_dst = np.array([[-0.5, 0.5, 1.5, 3.5, 4.5]])
    np.testing.assert_allclose(
        _mojo.interp_cubic_lagrange(v_src, state, v_dst),
        interp_cubic_lagrange_numpy(v_src, state, v_dst),
        atol=1e-12,
    )


def test_mojo_cubic_with_derivs_matches_numpy():
    v_src = np.linspace(0.0, 4.0, 9).reshape(1, -1)
    state = 7.0 + 3.0 * v_src
    deriv = np.full_like(state, 3.0)
    v_dst = np.array([[-1.0, 0.5, 2.0, 4.5]])
    g, d = _mojo.interp_cubic_with_derivs(v_src, state, deriv, v_dst)
    rg, rd = interp_cubic_with_derivs_numpy(v_src, state, deriv, v_dst)
    np.testing.assert_allclose(g, rg, atol=1e-12)
    np.testing.assert_allclose(d, rd, atol=1e-12)


@pytest.mark.parametrize("mode", ["lapserate", "fixed"])
@pytest.mark.parametrize("ascending", [True, False])
def test_mojo_apply_extrap_matches_numpy(mode, ascending):
    from aether.errors import ExtrapAbort
    from aether.vertical._numpy import apply_extrap_numpy, find_pos_numpy

    levels = np.linspace(0.0, 5.0, 6)
    if not ascending:
        levels = levels[::-1].copy()
    v_src = np.broadcast_to(levels, (2, levels.size)).copy()
    state = 2.0 + 3.0 * v_src
    v_dst = np.array([[-1.0, 1.0, 6.0], [-0.5, 2.5, 5.5]])
    posn = find_pos_numpy(v_src, v_dst)
    clamped = interp_linear_numpy(v_src, state, v_dst, posn=posn)
    g_down, g_up = (1.25, -0.5) if mode == "lapserate" else (-3.0, 8.0)
    ref = apply_extrap_numpy(
        v_src,
        state,
        v_dst,
        posn,
        clamped,
        mode=mode,
        guide_down=g_down,
        guide_up=g_up,
    )
    got = _mojo.apply_extrap(
        v_src,
        state,
        v_dst,
        posn,
        clamped,
        mode=mode,
        guide_down=g_down,
        guide_up=g_up,
    )
    np.testing.assert_allclose(got, ref, atol=1e-12)
    with pytest.raises(ExtrapAbort):
        _mojo.apply_extrap(
            v_src,
            state,
            v_dst,
            posn,
            clamped,
            mode="abort",
        )


@pytest.mark.parametrize("vcode", [2001, 1001, 5005])
@pytest.mark.parametrize("in_log", [True, False])
def test_mojo_levels_matches_numpy(vcode, in_log):
    from aether.vertical._levels import levels_numpy

    pref = 80000.0
    p0 = np.array([100000.0, 97000.0, 101325.0])
    if vcode == 2001:
        a = np.array([100000.0, 85000.0, 50000.0])
        b = None
        kwargs = dict(a=a, b=b, p0=p0, in_log=in_log, n_ij=3)
    elif vcode == 1001:
        a = np.array([0.0, 0.0, 0.0])
        b = np.array([1.0, 0.8, 0.4])
        kwargs = dict(a=a, b=b, p0=p0, in_log=in_log)
    else:
        a = np.array([np.log(pref), np.log(pref) - 1.0])
        b = np.array([1.0, 0.5])
        hyb = np.array([0.5, 1.0])
        kind = np.array([5, 5])
        kwargs = dict(
            a=a,
            b=b,
            p0=p0,
            pref=pref,
            in_log=in_log,
            hyb=hyb,
            kind=kind,
        )
    ref = levels_numpy(vcode, **kwargs)
    got = _mojo.levels(vcode, **kwargs)
    np.testing.assert_allclose(got, ref, atol=1e-12)


@pytest.mark.parametrize("in_log", [True, False])
def test_mojo_levels_5100_matches_numpy(in_log):
    from aether.vertical._levels import levels_numpy

    pref = 80000.0
    a = np.array([np.log(pref), np.log(pref) - 0.8])
    b = np.array([1.0, 0.4])
    c = np.array([0.1, 0.2])
    p0 = np.array([100000.0, 96000.0])
    p0_ls = np.array([98000.0, 94000.0])
    kw = dict(a=a, b=b, c=c, p0=p0, p0_ls=p0_ls, pref=pref, in_log=in_log)
    np.testing.assert_allclose(
        _mojo.levels(5100, **kw), levels_numpy(5100, **kw), atol=1e-12
    )


def test_mojo_levels_height_matches_numpy():
    from aether.vertical._levels import levels_numpy

    a = np.array([0.0, 50.0, 0.0])
    np.testing.assert_allclose(
        _mojo.levels(4001, a=a, in_log=False, n_ij=2),
        levels_numpy(4001, a=a, in_log=False, n_ij=2),
        atol=1e-12,
    )
    b = np.array([0.0, 0.5, 1.0])
    c = np.array([0.0, 0.25, 0.0])
    zs = np.array([100.0, 200.0])
    zls = np.array([40.0, 60.0])
    kw = dict(
        a=a,
        b=b,
        c=c,
        p0=zs,
        p0_ls=zls,
        in_log=False,
        hyb=np.array([1.0, 2.0, 0.0]),
        kind=np.array([21, 21, 21]),
    )
    np.testing.assert_allclose(
        _mojo.levels(21001, **kw), levels_numpy(21001, **kw), atol=1e-12
    )
    np.testing.assert_allclose(
        _mojo.levels(21002, **kw), levels_numpy(21002, **kw), atol=1e-12
    )
