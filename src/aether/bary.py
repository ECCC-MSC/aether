"""Shared barycentric helpers (georef ``Bary_Get`` / ``WithinCell``).

Used by M-TIN weight build and ORCA/tripole O-grid cell search.
"""

from __future__ import annotations

from typing import Optional, Tuple

from aether.constants import BARY_PREC

_DET_EPS = 1e-30


def bary_get(
    x: float,
    y: float,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    prec: float = BARY_PREC,
) -> Optional[Tuple[float, float, float]]:
    """Return ``(b0, b1, b2)`` if ``(x, y)`` is inside the triangle, else ``None``."""
    det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    if abs(det) < _DET_EPS:
        return None
    w = 1.0 / det
    xa, ya = x0 - x, y0 - y
    xb, yb = x1 - x, y1 - y
    xc, yc = x2 - x, y2 - y
    b0 = (xb * yc - xc * yb) * w
    b1 = (xc * ya - xa * yc) * w
    b2 = 1.0 - b0 - b1
    if b0 >= -prec and b1 >= -prec and b2 >= -prec:
        return b0, b1, b2
    return None


def bary_inside(
    x: float,
    y: float,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    prec: float = BARY_PREC,
) -> bool:
    """True if ``(x, y)`` lies inside the triangle (georef ``Bary_Get`` with ``W=0``)."""
    return bary_get(x, y, x0, y0, x1, y1, x2, y2, prec=prec) is not None
