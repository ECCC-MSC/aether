"""Live GESPS wind U→O parity vs d.cstintrp (optional fixtures)."""

from __future__ import annotations

import os

import pytest

from support.gesps_interp import DEFAULT_TOL, default_uwgdir_for
from support.gesps_wind_interp import (
    DEFAULT_DATA_DIR,
    fixtures_ready,
    run_compare,
)

pytestmark = [
    pytest.mark.site7,
    pytest.mark.live,
]


def test_gesps_wind_interp_vs_cstintrp():
    if not fixtures_ready(DEFAULT_DATA_DIR):
        pytest.skip(
            f"GESPS wind fixtures missing under {DEFAULT_DATA_DIR}; "
            "run scripts/fetch_gesps_wind_interp_fixtures.sh"
        )
    raw = os.environ.get("AETHER_GESPS_WIND_LIMIT", "1").strip()
    limit = None if raw in {"", "0", "all"} else int(raw)
    tol = float(os.environ.get("AETHER_GESPS_WIND_TOL", str(DEFAULT_TOL["wind"])))
    reuse = os.environ.get("AETHER_GESPS_WIND_REUSE", "1").strip() not in {
        "0",
        "false",
        "no",
    }
    summary = run_compare(
        DEFAULT_DATA_DIR,
        limit=limit,
        reuse_weights=reuse,
        uwgdir=default_uwgdir_for("wind"),
    )
    assert summary.max_abs <= tol, summary.summary_line()
    assert summary.rmse_uu < 1.0 and summary.rmse_vv < 1.0, summary.summary_line()
