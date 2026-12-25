"""grtyp → human family label."""

from __future__ import annotations


def fst_family(grtyp: str) -> str:
    """Return the FST horizontal-grid family for a grtyp letter."""
    from aether import registry
    from aether.errors import GridError

    g = str(grtyp).strip().upper() or "?"
    try:
        return registry.get(g).family()
    except GridError:
        pass
    # Fallback for unregistered / open types
    _FALLBACK = {
        "O": "ocean / staggered",
        "X": "positional",
        "M": "Mercator",
        "Q": "cubic sphere",
        "W": "wind-rotated",
    }
    return _FALLBACK.get(g, "unknown")
