"""Re-export geometry helpers from scripts/ for pytest."""

from __future__ import annotations

import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from grib_eta_geometry import GeomReport, compare_fst_geometry, summarize_scan  # noqa: E402

__all__ = ["GeomReport", "compare_fst_geometry", "summarize_scan"]
