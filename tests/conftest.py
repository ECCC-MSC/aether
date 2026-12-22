"""Pytest configuration for aether."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow ``from support.georef_oracle import ...``
_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))
