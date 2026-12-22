"""Z — deformed / positional axes (often rotated)."""

from __future__ import annotations

from aether.grids._z_hash import _ZHashHandler
from aether.registry import register


@register("Z")
class ZHandler(_ZHashHandler):
    grtyp = "Z"
