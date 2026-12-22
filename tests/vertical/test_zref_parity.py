"""V3 parity: aether ZRef facade vs georef ZRefInterp (optional SSM).

Requires horizontal georef 1.6.0 stack::

    . r.load.dot rpn/libs/20260316-beta/vgrid_6.9.11.1-inteloneapi-2025.1.0_rhel-9-graniterapids-64
    . r.load.dot rpn/libs/20260316-beta/rmn_20.1.0-b6-inteloneapi-2025.1.0_rhel-9-graniterapids-64
    . r.load.dot rpn/libs/20260316-beta/georef_1.6.0-inteloneapi-2025.1.0_rhel-9-graniterapids-64
    . r.load.dot 
    pixi run test-georef-vertical

Each (interp, extrap, orientation) runs in a forked child (sticky
``ZRefInterp_Options`` + libgeoref SEGV hygiene). Mojo forced off in children.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

from support.parity_harness import DiffReport, assert_near, compare_fields, run_in_fork

pytestmark = pytest.mark.georef_vertical

# Measured against georef 1.6.0 float32 ZRefInterp (LVL_PRES); tighten via DEV_LOG.
METHOD_TOL: Dict[str, float] = {
    "NEAREST": 1e-4,
    "LINEAR": 1e-4,
    "CUBIC": 5e-4,
    "CUBICWITHDERIVS": 5e-4,
}

INTERPS = ("NEAREST", "LINEAR", "CUBIC", "CUBICWITHDERIVS")
EXTRAPS = ("CLAMPED", "LAPSERATE")
ORIENTS = ("asc", "desc")

NI, NJ = 2, 2
N_IJ = NI * NJ

# Source / dest pressure (mb); dest includes interior + beyond edges.
SRC_ASC_MB = np.array([100.0, 250.0, 400.0, 600.0, 850.0, 1000.0], dtype=np.float64)
DST_MB = np.array([50.0, 200.0, 500.0, 900.0, 1050.0], dtype=np.float64)
GUIDE_DOWN = 0.0065  # lapserate-ish; unused for clamped
GUIDE_UP = 0.0065


def _analytic(lnp: np.ndarray) -> np.ndarray:
    """f = 1 + 2 ln p + 0.05 (ln p)^2."""
    return 1.0 + 2.0 * lnp + 0.05 * lnp * lnp


def _analytic_deriv(lnp: np.ndarray) -> np.ndarray:
    """df/d(ln p)."""
    return 2.0 + 0.1 * lnp


def _src_levels(orient: str) -> np.ndarray:
    if orient == "asc":
        return SRC_ASC_MB.copy()
    return SRC_ASC_MB[::-1].copy()


def _run_one_case(interp: str, extrap: str, orient: str) -> Dict[str, Any]:
    """Child worker: aether vs georef; return DiffReport fields + max_abs."""
    import aether._mojo as _mojo

    _mojo.available = lambda: False  # type: ignore[method-assign]

    from aether.vertical import LVL_PRES, ZRefInterpolator
    from support.zref_oracle import require_zref, zref_interp_pres

    require_zref()

    src_mb = _src_levels(orient)
    dst_mb = DST_MB.copy()
    lnp_src = np.log(src_mb)
    v_src = np.broadcast_to(lnp_src, (N_IJ, src_mb.size)).copy()
    state = _analytic(v_src)
    deriv = _analytic_deriv(v_src) if interp == "CUBICWITHDERIVS" else None

    zr = ZRefInterpolator()
    zr.set_option("INTERP_DEGREE", interp)
    zr.set_option("EXTRAP_DEGREE", extrap)
    zr.define(
        dst_type=LVL_PRES,
        dst_levels=dst_mb,
        src_type=LVL_PRES,
        src_levels=src_mb,
        ni=NI,
        nj=NJ,
    )
    aether_out = zr.interp(
        state,
        state_deriv_in=deriv,
        extrap_guide_down=GUIDE_DOWN,
        extrap_guide_up=GUIDE_UP,
    )
    if isinstance(aether_out, tuple):
        aether_out = aether_out[0]
    aether_f32 = np.asarray(aether_out, dtype=np.float32)

    geo = zref_interp_pres(
        src_mb,
        dst_mb,
        state,
        ni=NI,
        nj=NJ,
        interp_degree=interp,
        extrap_degree=extrap,
        extrap_guide_down=GUIDE_DOWN,
        extrap_guide_up=GUIDE_UP,
        state_deriv_in_c=deriv,
    )

    # compare_fields expects 2-D; use (n_dst, n_ij) as fake ny×nx for DiffReport
    report = compare_fields(
        aether_f32.T,  # (n_dst, n_ij)
        geo.T,
        halo=0,
    )
    return {
        "max_abs": report.max_abs,
        "rmse": report.rmse,
        "mean_abs": report.mean_abs,
        "n_finite": report.n_finite,
        "n_disagree_nan": report.n_disagree_nan,
        "n_interior": report.n_interior,
        "finite_agree_frac": report.finite_agree_frac,
        "aether_sample": aether_f32[0, :].tolist(),
        "georef_sample": geo[0, :].tolist(),
    }


@pytest.mark.parametrize("interp", INTERPS)
@pytest.mark.parametrize("extrap", EXTRAPS)
@pytest.mark.parametrize("orient", ORIENTS)
def test_zref_field_parity(interp: str, extrap: str, orient: str):
    from support.zref_oracle import require_zref

    require_zref()
    payload = run_in_fork(_run_one_case, interp, extrap, orient)
    report = DiffReport(
        max_abs=float(payload["max_abs"]),
        rmse=float(payload["rmse"]),
        mean_abs=float(payload["mean_abs"]),
        n_finite=int(payload["n_finite"]),
        n_disagree_nan=int(payload["n_disagree_nan"]),
        n_interior=int(payload["n_interior"]),
        finite_agree_frac=float(payload["finite_agree_frac"]),
    )
    tol = METHOD_TOL[interp]
    assert_near(
        report,
        max_abs=tol,
        min_finite_agree=0.99,
        min_finite=N_IJ,  # small grid
        method=f"{interp}/{extrap}",
        scenario=orient,
    )


def test_zref_oracle_importable_or_skip():
    from support.zref_oracle import require_zref, zref_available

    if not zref_available():
        require_zref()  # skip
    assert zref_available()
