"""S — south polar stereographic."""

from __future__ import annotations

from aether.grids._ns import _NSHandler
from aether.registry import register


@register("S")
class SHandler(_NSHandler):
    grtyp = "S"
