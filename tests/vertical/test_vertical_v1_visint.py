"""V1 Visint facade vs composed vgrid + Interp1D/Extrap1D oracle.

Replay Example.f90 + TestVI cases 2–6, 23–25 (float64). SSM ezinterpv is
static-only; oracle is Visint-equivalent composition.

::

    . r.load.dot main/opt/intelcomp/master/inteloneapi-compiler_2025.3.1_amd64-64
    . r.load.dot rpn/libs/20250306/rmn_20.0.8-inteloneapi-2025.0.4_rhel-9-amd64-64
    . r.load.dot rpn/libs/20250306/vgrid_6.9.6.1-inteloneapi-2025.0.4_rhel-9-amd64-64
    . r.load.dot rpn/libs/20260224/rmn_20.0.16-nvhpc-25.9.0_rhel-9-amd64-64
    . r.load.dot 
    pixi run test-vertical
"""

from __future__ import annotations

import numpy as np
import pytest

from aether.vertical import (
    VerticalGrid,
    VerticalInterpolator,
    levels_visint_lnp_mb,
)

pytestmark = pytest.mark.vertical

_ATOL = 1e-12
_GUIDE_DOWN = 0.4
_GUIDE_UP = -0.5
_LOG_MB = float(np.log(0.01))


def _visint_lnp_from_pa(cube_pa_ln: np.ndarray) -> np.ndarray:
    """Cvgd in_log Pa → Visint ln(mb)."""
    return cube_pa_ln + _LOG_MB


def _run_facade(
    src: VerticalGrid,
    dst: VerticalGrid,
    p0_mb: np.ndarray,
    state: np.ndarray,
    *,
    method: str,
    extrap: str,
    guide_down: float = 0.0,
    guide_up: float = 0.0,
    deriv: np.ndarray | None = None,
):
    vi = VerticalInterpolator()
    vi.videfset(dst, src, p0_mb)
    vi.visetopt("interptype", method)
    vi.visetopt("extraptype", extrap)
    return vi.visint(
        state,
        state_deriv_in=deriv,
        extrap_guide_down=guide_down,
        extrap_guide_up=guide_up,
    )


def test_example_shaped_5002_linear_clamped():
    from support.vertical_oracle import require_rmn_interpv, rmn_pipeline_visint
    from support.vgrid_oracle import require_vgrid, rmn_levels_5002

    require_rmn_interpv()
    require_vgrid()

    pref = 100000.0
    # short hybrid-like A/B (thermo = momentum for VIPT-style subset)
    a = np.array([np.log(900.0), np.log(50000.0), np.log(90000.0)])
    b = np.array([0.0, 0.3, 0.8])
    ip1 = np.array([93423264, 95397472, 97371680], dtype=np.int64)
    src = VerticalGrid.from_ab(5002, a, b, pref=pref, ip1=ip1)
    # slightly different top → different A
    a_dst = np.array([np.log(1000.0), np.log(55000.0), np.log(92000.0)])
    b_dst = np.array([0.0, 0.35, 0.85])
    ip1_dst = np.array([93423265, 95397473, 97371681], dtype=np.int64)
    dst = VerticalGrid.from_ab(5002, a_dst, b_dst, pref=pref, ip1=ip1_dst)

    p0_mb = np.array([1000.0, 1000.0])  # 1e5 Pa
    p0_pa = p0_mb / 0.01
    state = np.array(
        [[1010.0, 1020.0, 1030.0], [2010.0, 2020.0, 2030.0]], dtype=np.float64
    )

    out = _run_facade(src, dst, p0_mb, state, method="linear", extrap="clamped")

    v_src = _visint_lnp_from_pa(
        rmn_levels_5002(a, b, ip1, a, b, ip1, ip1, p0_pa, pref, in_log=True)
    )
    v_dst = _visint_lnp_from_pa(
        rmn_levels_5002(
            a_dst, b_dst, ip1_dst, a_dst, b_dst, ip1_dst, ip1_dst, p0_pa, pref, in_log=True
        )
    )
    # Sanity: facade cubes match Visint shift of Cvgd
    np.testing.assert_allclose(
        levels_visint_lnp_mb(
            5002, a=a, b=b, p0_mb=p0_mb, pref=pref, in_log=True, ip1=ip1
        ),
        v_src,
        atol=_ATOL,
    )
    ref = rmn_pipeline_visint("linear", v_src, state, v_dst, extrap="clamped")
    np.testing.assert_allclose(out, ref, atol=_ATOL)


@pytest.mark.parametrize(
    "method,extrap,descending",
    [
        ("cubicwithderivs", "clamped", False),
        ("cubiclagrange", "clamped", False),
        ("nearestneighbour", "lapserate", False),
        ("linear", "clamped", False),
        ("cubicwithderivs", "clamped", True),
    ],
)
def test_testvi_2_to_6_5005(method, extrap, descending):
    from support.vertical_oracle import require_rmn_interpv, rmn_pipeline_visint
    from support.vgrid_oracle import require_vgrid, rmn_levels_5005

    require_rmn_interpv()
    require_vgrid()

    pref = 80000.0
    n_src = 4
    # angles from TestVI as hybrid A placeholders (ln space via build tables)
    levels_inc = np.array([0.64, 1.25, 2.44, 2.97])
    levels_tgt = np.array([1.13, 2.62, 2.79, 0.5, 3.1])
    if descending:
        levels_inc = levels_inc[::-1].copy()

    a_src = levels_inc.copy()
    b_src = np.linspace(0.1, 0.9, n_src)
    ip1_src = np.arange(1000, 1000 + n_src, dtype=np.int64)
    a_dst = levels_tgt.copy()
    b_dst = np.linspace(0.15, 0.95, levels_tgt.size)
    ip1_dst = np.arange(2000, 2000 + levels_tgt.size, dtype=np.int64)

    src = VerticalGrid.from_ab(5005, a_src, b_src, pref=pref, ip1=ip1_src)
    dst = VerticalGrid.from_ab(5005, a_dst, b_dst, pref=pref, ip1=ip1_dst)
    p0_mb = np.array([1000.0, 1000.0])
    p0_pa = p0_mb / 0.01

    state = np.stack(
        [np.sin(levels_inc), np.tan(np.clip(levels_inc, 0.1, 1.5))], axis=0
    )
    deriv = np.stack(
        [np.cos(levels_inc), 1.0 + 0.1 * levels_inc], axis=0
    )

    out = _run_facade(
        src,
        dst,
        p0_mb,
        state,
        method=method,
        extrap=extrap,
        guide_down=_GUIDE_DOWN,
        guide_up=_GUIDE_UP,
        deriv=deriv if "cubicwithderiv" in method else None,
    )

    v_src = _visint_lnp_from_pa(
        rmn_levels_5005(
            a_src,
            b_src,
            ip1_src,
            a_src,
            b_src,
            ip1_src,
            ip1_src,
            p0_pa,
            pref,
            in_log=True,
        )
    )
    v_dst = _visint_lnp_from_pa(
        rmn_levels_5005(
            a_dst,
            b_dst,
            ip1_dst,
            a_dst,
            b_dst,
            ip1_dst,
            ip1_dst,
            p0_pa,
            pref,
            in_log=True,
        )
    )
    ref = rmn_pipeline_visint(
        method,
        v_src,
        state,
        v_dst,
        extrap=extrap,
        guide_down=_GUIDE_DOWN,
        guide_up=_GUIDE_UP,
        state_deriv_src=deriv if "cubicwithderiv" in method else None,
    )
    if isinstance(out, tuple):
        np.testing.assert_allclose(out[0], ref[0], atol=_ATOL)
    else:
        np.testing.assert_allclose(out, ref, atol=_ATOL)


@pytest.mark.parametrize(
    "vcode,builder",
    [
        (1001, "sigma"),
        (2001, "pressure"),
        (1002, "eta"),
    ],
)
def test_testvi_23_25_linear_clamped(vcode, builder):
    from support.vertical_oracle import require_rmn_interpv, rmn_pipeline_visint
    from support.vgrid_oracle import (
        require_vgrid,
        rmn_levels_1001,
        rmn_levels_1002,
    )

    require_rmn_interpv()
    require_vgrid()

    if vcode == 2001:
        a_src = np.array([20000.0, 50000.0, 80000.0, 100000.0])
        b_src = None
        a_dst = np.array([30000.0, 70000.0, 95000.0])
        b_dst = None
        src = VerticalGrid.from_ab(2001, a_src)
        dst = VerticalGrid.from_ab(2001, a_dst)
    else:
        a_src = np.zeros(4)
        b_src = np.array([0.2, 0.4, 0.6, 0.9])
        a_dst = np.zeros(3)
        b_dst = np.array([0.3, 0.55, 0.8])
        ip1_src = np.arange(10, 14, dtype=np.int64)
        ip1_dst = np.arange(20, 23, dtype=np.int64)
        src = VerticalGrid.from_ab(vcode, a_src, b_src, ip1=ip1_src)
        dst = VerticalGrid.from_ab(vcode, a_dst, b_dst, ip1=ip1_dst)

    p0_mb = np.array([1000.0, 990.0])
    p0_pa = p0_mb / 0.01
    state = np.array(
        [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=np.float64
    )

    out = _run_facade(src, dst, p0_mb, state, method="linear", extrap="clamped")

    if vcode == 2001:
        from support.vgrid_oracle import rmn_levels_2001 as rl

        ip1_s = np.arange(a_src.size, dtype=np.int64)
        ip1_d = np.arange(100, 100 + a_dst.size, dtype=np.int64)
        v_src = _visint_lnp_from_pa(
            rl(a_src, ip1_s, p0_pa, in_log=True)
        )
        v_dst = _visint_lnp_from_pa(
            rl(a_dst, ip1_d, p0_pa, in_log=True)
        )
    elif vcode == 1001:
        v_src = _visint_lnp_from_pa(
            rmn_levels_1001(a_src, b_src, ip1_src, p0_pa, in_log=True)
        )
        v_dst = _visint_lnp_from_pa(
            rmn_levels_1001(a_dst, b_dst, ip1_dst, p0_pa, in_log=True)
        )
    else:
        v_src = _visint_lnp_from_pa(
            rmn_levels_1002(a_src, b_src, ip1_src, p0_pa, in_log=True)
        )
        v_dst = _visint_lnp_from_pa(
            rmn_levels_1002(a_dst, b_dst, ip1_dst, p0_pa, in_log=True)
        )

    ref = rmn_pipeline_visint("linear", v_src, state, v_dst, extrap="clamped")
    np.testing.assert_allclose(out, ref, atol=_ATOL)
