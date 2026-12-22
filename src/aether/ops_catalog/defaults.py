"""Default catalog / suite paths and preferred product pairs."""

from __future__ import annotations

from aether.site_config import join as site_join
import os
from pathlib import Path
from typing import Tuple

DEFAULT_CATALOG = Path(
    os.environ.get(
        "AETHER_CATALOG",
        os.environ.get(
            "FST_COVERAGE_CATALOG",
            str(Path("inspiration/fst-classifier-mojo/all_unique.parquet")),
        ),
    )
)
DEFAULT_OUT_SUITES = Path(
    os.environ.get(
        "AETHER_OUT_SUITES",
        os.environ.get(
            "FST_COVERAGE_OUT_SUITES",
            (str(site_join("classifier_root", "out_suites") or ".cmc-no-site-root")),
        ),
    )
)

# Prefer modest grids for gallery / tests (still real ops products).
PREFERRED_PAIRS: Tuple[Tuple[str, str, str], ...] = (
    # (role, product_key, nomvar)
    ("U", "gewps_20260317_forecast_gridpt_prog_wave", "WH"),
    ("Z", "gewps_20260317_forecast_gridpt_usr_prog_wave", "WH"),
    ("Z", "wcps_20260317_wf_gridpt_prog_pres", "TT"),
    ("Z", "gdps_20260519_g1_gridpt_usr_prog_pres", "TT"),
    ("U", "geps_20260317_e1_gridpt_prog_ens_pres", "TT"),
)
