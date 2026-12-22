"""N — north polar stereographic."""

from __future__ import annotations

from aether.grids._ns import _NSHandler
from aether.registry import register


@register("N")
class NHandler(_NSHandler):
    grtyp = "N"
