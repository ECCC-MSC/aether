"""TestVI cases 7-15: surface / surfacewind extrapolation (V0, always on).

Goldens are the ``r_stateAnswer`` / ``r_derivAnswer`` literals from
``inspiration/ezinterpv/test/TestVI.f90``; tolerances are TestVI's own
(state 1.6e-5, deriv 2e-5).

The vertical grid is the vcode-5005 descriptor in
``inspiration/ezinterpv/test/toctoc_5005``: source levels are VIPT entries
3/5/8/10 and destination levels VIPM entries 2/6/7/9/13 (1-based, as TestVI
selects them). The A/B tables below were dumped with
``scripts/dump_toctoc_5005.py``.

Cases 12, 14 and 15 request ``surfacewind`` but TestVI never passes the
y-component arrays, so ``N_Visint`` returns ``MISSING_SURFACE_DATA`` and leaves
the (zeroed) output untouched -- the all-zero goldens are the error path, which
aether reports as ``MethodError``.
"""

from __future__ import annotations

import numpy as np
import pytest

from aether.errors import MethodError
from aether.vertical import VerticalGrid, VerticalInterpolator

pytestmark = pytest.mark.v0


# --- toctoc_5005 (vcode 5005, pref = 1000 hPa) --------------------------------
PREF = 100000.0

A_SRC = np.array(
    [
        5.13883922057447,
        7.065148175524291,
        9.138038421967572,
        10.025966179704826,
    ]
)
B_SRC = np.array(
    [
        5.8788712027678814e-04,
        3.5948979605566748e-02,
        3.7422978491537096e-01,
        6.4835000662096443e-01,
    ]
)
IP1_SRC = np.array([96639510, 95537462, 96350666, 94597899], dtype=np.int64)

A_DST = np.array(
    [
        3.4780349726083006,
        7.493706961537671,
        8.237452852815832,
        9.40417868877996,
        10.73628797401493,
    ]
)
B_DST = np.array(
    [
        1.1534592961108996e-08,
        5.9031802927192727e-02,
        0.15742239263944088,
        0.45075796750772718,
        0.85632165210487032,
    ]
)
IP1_DST = np.array([97841528, 95600086, 95798406, 94493230, 94831790], dtype=np.int64)

N_IJ = 2
# TestVI r_PSURF; N_VertGridGetLnP treats Visint's surface pressure as mb.
P0_MB = np.full(N_IJ, 100000.0)

ATOL_STATE = 1.6e-5
ATOL_DERIV = 2e-5

DERIV_INCREASING = np.array(
    [
        [0.8020958, 0.3153224, -0.7638, -0.9853],
        [1.554346, 10.057510, 1.7140, 1.03003],
    ]
)
DERIV_DECREASING = DERIV_INCREASING[:, ::-1].copy()


def _grids():
    src = VerticalGrid.from_ab(5005, A_SRC, B_SRC, pref=PREF, ip1=IP1_SRC)
    dst = VerticalGrid.from_ab(5005, A_DST, B_DST, pref=PREF, ip1=IP1_DST)
    return src, dst


def _tile(row: list[float]) -> np.ndarray:
    return np.tile(np.asarray(row, dtype=np.float64), (N_IJ, 1))


def _ilmo(step: float, base: float) -> np.ndarray:
    """TestVI ``r_ilmo(i,j) = base + i*step`` with i 1-based."""
    return np.array([base + (i + 1) * step for i in range(N_IJ)])


def _hbound_tq(state_top: float, z0: np.ndarray) -> np.ndarray:
    """TestVI hBound quality control: max(HMIN, 300, (state2 + 2*z0)*FACTN)."""
    return np.maximum.reduce(
        [
            np.full(N_IJ, 30.0),
            np.full(N_IJ, 300.0),
            (state_top + 2.0 * z0) * 1.2,
        ]
    )


def _run(
    *,
    state,
    interp,
    extrap,
    z_src,
    z_dst,
    z0,
    ilmo,
    hbound,
    lat,
    deriv=None,
    state_y=None,
    deriv_y=None,
    reverse=False,
):
    a_src, b_src, ip1_src = A_SRC, B_SRC, IP1_SRC
    if reverse:
        a_src, b_src, ip1_src = a_src[::-1], b_src[::-1], ip1_src[::-1]
        state = state[:, ::-1].copy()
        z_src = z_src[:, ::-1].copy()

    src = VerticalGrid.from_ab(5005, a_src, b_src, pref=PREF, ip1=ip1_src)
    _, dst = _grids()

    vi = VerticalInterpolator()
    vi.visetopt("interptype", interp)
    vi.visetopt("extraptype", extrap)
    vi.videfset_surface(
        dst,
        src,
        P0_MB,
        z_src=z_src,
        z_dst=z_dst,
        z0=z0,
        ilmo=ilmo,
        hbound=hbound,
        lat=lat,
    )
    return vi.visint(
        state,
        state_deriv_in=deriv,
        state_y_in=state_y,
        state_y_deriv_in=deriv_y,
    )


# --- case 7 / 11: cubic Lagrange, surface, "special values" -------------------

CASE7_STATE = _tile([0.0, 100.0, 103.0, 104.0])
CASE7_Z_SRC = _tile([0.0, 100.0, 1000.0, 1000.0])
CASE7_Z_DST = _tile([0.0, 5.0, 10.0, 15.0, 20.0])
CASE7_Z0 = np.full(N_IJ, 1.0)
CASE7_ILMO = _ilmo(0.01, -0.01)
CASE7_HBOUND = _hbound_tq(100.0, CASE7_Z0)
CASE7_ANSWER = np.array(
    [
        [0.0000000000, 112.4697037, 116.1466980, 99.17175293, 104.0000000],
        [0.0000000000, 121.3532562, 126.9689178, 99.17175293, 104.0000000],
    ]
)


@pytest.mark.parametrize("reverse", [False, True], ids=["case7", "case11"])
def test_testvi_7_and_11_surface_cubiclagrange(reverse):
    state, deriv = _run(
        state=CASE7_STATE,
        interp="cubiclagrange",
        extrap="surface",
        z_src=CASE7_Z_SRC,
        z_dst=CASE7_Z_DST,
        z0=CASE7_Z0,
        ilmo=CASE7_ILMO,
        hbound=CASE7_HBOUND,
        lat=np.zeros(N_IJ),
        reverse=reverse,
    )
    np.testing.assert_allclose(state, CASE7_ANSWER, rtol=0, atol=ATOL_STATE)
    np.testing.assert_allclose(deriv, np.zeros_like(deriv), rtol=0, atol=ATOL_DERIV)


# --- cases 8 / 9 / 10: ascending state ---------------------------------------

CASE8_STATE = _tile([0.0, 100.0, 130.0, 140.0])
CASE8_Z_SRC = _tile([0.0, 100.0, 1000.0, 1000.0])
CASE8_Z_DST = _tile([0.0, 5.0, 10.0, 15.0, 20.0])
CASE8_Z0 = np.full(N_IJ, 1.0)
CASE8_ILMO = _ilmo(0.01, -0.01)
CASE8_HBOUND = _hbound_tq(100.0, CASE8_Z0)


def test_testvi_8_clamped_cubicwithderivs():
    """Baseline for case 9: same grid/state but plain clamped extrapolation."""
    src, dst = _grids()
    vi = VerticalInterpolator()
    vi.visetopt("interptype", "cubicwithderivs")
    vi.visetopt("extraptype", "clamped")
    vi.videfset(dst, src, P0_MB)
    state, deriv = vi.visint(CASE8_STATE, state_deriv_in=DERIV_INCREASING)

    np.testing.assert_allclose(
        state,
        [
            [0.000, 101.9352570, 114.4432526, 131.8916016, 140.0000000],
            [0.000, 105.5573425, 117.9881516, 132.4138641, 140.0000000],
        ],
        rtol=0,
        atol=ATOL_STATE,
    )
    np.testing.assert_allclose(
        deriv,
        [
            [0.8020958, 6.5528378, 12.5041494, 5.9654603, -0.9853000],
            [1.5543460, 10.6199150, 9.6359911, 5.5481100, 1.0300300],
        ],
        rtol=0,
        atol=ATOL_DERIV,
    )


def test_testvi_9_surface_cubicwithderivs():
    state, deriv = _run(
        state=CASE8_STATE,
        interp="cubicwithderivs",
        extrap="surface",
        z_src=CASE8_Z_SRC,
        z_dst=CASE8_Z_DST,
        z0=CASE8_Z0,
        ilmo=CASE8_ILMO,
        hbound=CASE8_HBOUND,
        lat=np.zeros(N_IJ),
        deriv=DERIV_INCREASING,
    )
    np.testing.assert_allclose(
        state,
        [
            [0.0000000, 114.1495895, 129.3231201, 131.8916016, 140.0000000],
            [0.0000000, 122.8666687, 139.0749054, 132.4138641, 140.0000000],
        ],
        rtol=0,
        atol=ATOL_STATE,
    )
    np.testing.assert_allclose(
        deriv,
        [
            [0.8020958, 21.4986687, 5.4256353, 5.9654603, -0.9853000],
            [1.5543460, 31.8001499, -0.3952063, 5.5481100, 1.0300300],
        ],
        rtol=0,
        atol=ATOL_DERIV,
    )


def test_testvi_10_surface_cubiclagrange():
    state, deriv = _run(
        state=CASE8_STATE,
        interp="cubiclagrange",
        extrap="surface",
        z_src=CASE8_Z_SRC,
        z_dst=CASE8_Z_DST,
        z0=CASE8_Z0,
        ilmo=CASE8_ILMO,
        hbound=CASE8_HBOUND,
        lat=np.zeros(N_IJ),
    )
    np.testing.assert_allclose(
        state,
        [
            [0.0000000, 113.6644821, 126.2038116, 130.2463379, 140.0000000],
            [0.0000000, 122.5480347, 137.0260315, 130.2463379, 140.0000000],
        ],
        rtol=0,
        atol=ATOL_STATE,
    )
    np.testing.assert_allclose(deriv, np.zeros_like(deriv), rtol=0, atol=ATOL_DERIV)


# --- case 13: wind y-component baseline (clamped) -----------------------------


def test_testvi_13_clamped_cubicwithderivs():
    src, dst = _grids()
    vi = VerticalInterpolator()
    vi.visetopt("interptype", "cubicwithderivs")
    vi.visetopt("extraptype", "clamped")
    vi.videfset(dst, src, P0_MB)
    state, deriv = vi.visint(
        _tile([0.0, 0.0, 146.0, 147.0]), state_deriv_in=DERIV_INCREASING
    )
    np.testing.assert_allclose(
        state,
        [
            [0.0000000, 8.7456951, 68.4369888, 146.0858002, 147.0000000],
            [0.0000000, 12.3677778, 71.9818954, 146.6080627, 147.0000000],
        ],
        rtol=0,
        atol=ATOL_STATE,
    )
    np.testing.assert_allclose(
        deriv,
        [
            [0.8020958, 30.6324348, 60.3266182, 0.8195000, -0.9853000],
            [1.5543460, 34.6995125, 57.4584618, 0.4021498, 1.0300300],
        ],
        rtol=0,
        atol=ATOL_DERIV,
    )


# --- cases 12 / 14 / 15: surfacewind without y-component arrays ---------------


@pytest.mark.parametrize(
    "interp,ident",
    [("cubiclagrange", "case12"), ("cubicwithderivs", "case14"), ("cubiclagrange", "case15")],
)
def test_testvi_12_14_15_surfacewind_requires_y_component(interp, ident):
    """TestVI never passes r_y_state*, so Visint aborts and leaves output zero."""
    z0 = np.full(N_IJ, 1.0)
    ilmo = _ilmo(0.10, -0.10)
    hbound = 100.0 / np.maximum(ilmo, 1e-9)
    with pytest.raises(MethodError, match="surfacewind"):
        _run(
            state=_tile([1000.0, 10.0, 146.0, 147.0]),
            interp=interp,
            extrap="surfacewind",
            z_src=_tile([0.0, 80.0, 1000.0, 1000.0]),
            z_dst=_tile([12.0, 24.0, 36.0, 48.0, 60.0]),
            z0=z0,
            ilmo=ilmo,
            hbound=hbound,
            lat=np.ones(N_IJ),
            deriv=DERIV_INCREASING,
        )


# --- API guards ---------------------------------------------------------------


def test_visint_surface_requires_videfset_surface():
    src, dst = _grids()
    vi = VerticalInterpolator()
    vi.visetopt("extraptype", "surface")
    vi.visetopt("interptype", "cubiclagrange")
    vi.videfset(dst, src, P0_MB)
    with pytest.raises(MethodError, match="videfset_surface"):
        vi.visint(CASE7_STATE)


def test_surface_rejects_linear_interp():
    with pytest.raises(MethodError, match="cubiclagrange or cubicwithderivs"):
        _run(
            state=CASE7_STATE,
            interp="linear",
            extrap="surface",
            z_src=CASE7_Z_SRC,
            z_dst=CASE7_Z_DST,
            z0=CASE7_Z0,
            ilmo=CASE7_ILMO,
            hbound=CASE7_HBOUND,
            lat=np.zeros(N_IJ),
        )
