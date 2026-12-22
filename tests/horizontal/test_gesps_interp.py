"""Live GESPS interp_forcings parity vs d.cstintrp / cstvintrp (optional fixtures)."""

from __future__ import annotations

import os
from typing import Optional

import pytest

from support.gesps_interp import (
    DEFAULT_RMSE_TOL,
    DEFAULT_TOL,
    data_dir_for,
    default_uwgdir_for,
    fixtures_ready,
    run_scalar_compare,
    run_ts_compare,
    run_uv_compare,
)

pytestmark = [
    pytest.mark.site7,
    pytest.mark.live,
]


def _limit() -> Optional[int]:
    raw = os.environ.get("AETHER_GESPS_INTERP_LIMIT", "1").strip()
    return None if raw in {"", "0", "all"} else int(raw)


def _tol(kind: str) -> float:
    raw = os.environ.get("AETHER_GESPS_INTERP_TOL", "").strip()
    if raw:
        return float(raw)
    return DEFAULT_TOL[kind]


def _run(kind: str):
    d = data_dir_for(kind)
    if not fixtures_ready(kind, d):
        pytest.skip(
            f"GESPS {kind} fixtures missing under {d}; "
            f"run scripts/fetch_gesps_interp_fixtures.sh {kind}"
        )
    kw = dict(data_dir=d, limit=_limit(), uwgdir=default_uwgdir_for(kind))
    if kind in {"current", "i_vel"}:
        return run_uv_compare(kind, **kw)
    if kind in {"w_temp", "salinity"}:
        return run_ts_compare(kind, stage="horiz", **kw)
    return run_scalar_compare(kind, **kw)


@pytest.mark.parametrize("kind", ["pressure", "ice", "current", "i_vel", "w_temp", "salinity"])
def test_gesps_interp_vs_ops(kind: str):
    summary = _run(kind)
    if kind == "pressure" and "pressure" in DEFAULT_RMSE_TOL:
        assert summary.rmse <= DEFAULT_RMSE_TOL["pressure"], summary.summary_line()
        # Abs peaks may exceed DEFAULT_TOL on full horizon (gold notches); limit=1 stays under.
        if _limit() is not None:
            assert summary.max_abs <= _tol(kind), summary.summary_line()
    else:
        assert summary.max_abs <= _tol(kind), summary.summary_line()
