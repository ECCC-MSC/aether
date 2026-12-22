"""V1 mathematical parity: aether vs librmn Interp1D (optional SSM).

::

    . r.load.dot rpn/libs/20260224/rmn_20.0.16-nvhpc-25.9.0_rhel-9-amd64-64
    . r.load.dot 
    pixi run test-vertical
"""

from __future__ import annotations

import numpy as np
import pytest

from aether.vertical._numpy import (
    find_pos_numpy,
    interp_cubic_lagrange_numpy,
    interp_cubic_with_derivs_numpy,
    interp_linear_numpy,
    interp_nearest_numpy,
)

pytestmark = pytest.mark.vertical


def _levels(ascending: bool, n: int = 9) -> np.ndarray:
    levels = np.linspace(0.0, 5.0, n)
    if not ascending:
        levels = levels[::-1].copy()
    return levels


def _case(ascending: bool, n_src: int = 9):
    levels = _levels(ascending, n_src)
    v_src = np.broadcast_to(levels, (2, levels.size)).copy()
    state = 2.0 + 3.0 * v_src
    if not ascending:
        state = 100.0 - 5.0 * v_src
    v_dst = np.array(
        [
            [-2.0, -0.5, 0.5, 2.5, 4.5, 6.0],
            [-1.0, 0.0, 1.5, 3.0, 5.0, 7.0],
        ]
    )
    return v_src, state, v_dst


@pytest.mark.parametrize("ascending", [True, False])
def test_rmn_find_pos_parity(ascending):
    from support.vertical_oracle import require_rmn_interpv, rmn_find_pos

    require_rmn_interpv()
    levels = _levels(ascending, 7)
    v_src = np.broadcast_to(levels, (3, levels.size)).copy()
    v_dst = np.array(
        [
            [-1.0, 0.0, 0.5, 2.0, 3.5, 5.0],
            [-0.5, 0.25, 1.0, 2.5, 3.9, 4.5],
            [0.1, 0.9, 1.1, 2.9, 3.0, 4.0],
        ]
    )
    got = find_pos_numpy(v_src, v_dst)
    ref = rmn_find_pos(v_src, v_dst)
    np.testing.assert_array_equal(got, ref)


@pytest.mark.parametrize("ascending", [True, False])
def test_rmn_linear_clamped_parity(ascending):
    from support.vertical_oracle import require_rmn_interpv, rmn_interp_linear_clamped

    require_rmn_interpv()
    v_src, state, v_dst = _case(ascending)
    got = interp_linear_numpy(v_src, state, v_dst)
    _posn, ref = rmn_interp_linear_clamped(v_src, state, v_dst)
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12)


@pytest.mark.parametrize("ascending", [True, False])
def test_rmn_nearest_clamped_parity(ascending):
    from support.vertical_oracle import require_rmn_interpv, rmn_interp_nearest_clamped

    require_rmn_interpv()
    v_src, state, v_dst = _case(ascending)
    got = interp_nearest_numpy(v_src, state, v_dst)
    _posn, ref = rmn_interp_nearest_clamped(v_src, state, v_dst)
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12)


@pytest.mark.parametrize("ascending", [True, False])
def test_rmn_cubic_lagrange_clamped_parity(ascending):
    from support.vertical_oracle import (
        require_rmn_interpv,
        rmn_interp_cubic_lagrange_clamped,
    )

    require_rmn_interpv()
    v_src, state, v_dst = _case(ascending, n_src=9)
    got = interp_cubic_lagrange_numpy(v_src, state, v_dst)
    _posn, ref = rmn_interp_cubic_lagrange_clamped(v_src, state, v_dst)
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12)


@pytest.mark.parametrize("ascending", [True, False])
def test_rmn_cubic_with_derivs_clamped_parity(ascending):
    from support.vertical_oracle import (
        require_rmn_interpv,
        rmn_interp_cubic_with_derivs_clamped,
    )

    require_rmn_interpv()
    v_src, state, v_dst = _case(ascending)
    deriv = np.full_like(state, 3.0 if ascending else -5.0)
    got, gderiv = interp_cubic_with_derivs_numpy(v_src, state, deriv, v_dst)
    _posn, ref, rderiv = rmn_interp_cubic_with_derivs_clamped(
        v_src, state, deriv, v_dst
    )
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12)
    np.testing.assert_allclose(gderiv, rderiv, rtol=0, atol=1e-12)


@pytest.mark.parametrize("ascending", [True, False])
@pytest.mark.parametrize("mode", ["lapserate", "fixed"])
def test_rmn_linear_extrap_parity(ascending, mode):
    from aether.vertical import interp_linear
    from support.vertical_oracle import require_rmn_interpv, rmn_pipeline_linear_extrap

    require_rmn_interpv()
    v_src, state, v_dst = _case(ascending)
    g_down, g_up = (1.5, -0.25) if mode == "lapserate" else (-7.0, 99.0)
    got = interp_linear(
        v_src,
        state,
        v_dst,
        extrap=mode,
        extrap_guide_down=g_down,
        extrap_guide_up=g_up,
    )
    _posn, ref = rmn_pipeline_linear_extrap(
        v_src,
        state,
        v_dst,
        mode=mode,
        guide_down=g_down,
        guide_up=g_up,
    )
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12)


@pytest.mark.parametrize("ascending", [True, False])
@pytest.mark.parametrize("mode", ["lapserate", "fixed"])
def test_rmn_cubic_lagrange_extrap_parity(ascending, mode):
    from aether.vertical import interp_cubic_lagrange
    from support.vertical_oracle import (
        require_rmn_interpv,
        rmn_pipeline_cubic_lagrange_extrap,
    )

    require_rmn_interpv()
    v_src, state, v_dst = _case(ascending, n_src=9)
    g_down, g_up = (0.5, 2.0) if mode == "lapserate" else (0.0, -1.0)
    got = interp_cubic_lagrange(
        v_src,
        state,
        v_dst,
        extrap=mode,
        extrap_guide_down=g_down,
        extrap_guide_up=g_up,
    )
    _posn, ref = rmn_pipeline_cubic_lagrange_extrap(
        v_src,
        state,
        v_dst,
        mode=mode,
        guide_down=g_down,
        guide_up=g_up,
    )
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12)


def test_rmn_import_smoke():
    from support.vertical_oracle import rmn_interpv_available, require_rmn_interpv

    require_rmn_interpv()
    assert rmn_interpv_available()
