"""B — analytic global lat-lon (pole-inclusive; georef / librmn)."""

from __future__ import annotations

from aether.grids.a import _ABHandler
from aether.registry import register


@register("B")
class BHandler(_ABHandler):
    grtyp = "B"
