"""GenPhysX ``-celldim`` → aether remap method."""

from __future__ import annotations

from typing import Optional

from aether.errors import MethodError

_NO_CONSERVATIVE_DEST = frozenset({"M", "U", "Y"})


def method_for_celldim(
    celldim: int,
    dst: Optional[object] = None,
) -> str:
    """Map GenPhysX ``-celldim`` to an aether ``Regridder`` method.

    ``1`` (point / genesis default) → ``nearest``.
    ``2`` (area; required when the model grid is finer than the DEM) →
    ``conservative`` (mass overlap ``w = A_ov / A_src``). Use ``average``
    only when a donor-mean AGG is intended — it is not this mapping.

    If ``dst`` is given and celldim is 2, dest grtyp ``M`` / ``U`` / ``Y``
    raise ``MethodError`` (no silent bilinear fallback).
    """
    try:
        dim = int(celldim)
    except (TypeError, ValueError) as exc:
        raise MethodError(f"invalid celldim={celldim!r}") from exc
    if dim == 1:
        return "nearest"
    if dim != 2:
        raise MethodError(f"celldim must be 1 or 2; got {dim}")
    if dst is not None:
        grtyp = str(getattr(dst, "grtyp", "")).strip().upper()
        if grtyp in _NO_CONSERVATIVE_DEST:
            raise MethodError(
                "conservative remapping is not supported for dest grtyp "
                f"{grtyp!r} (celldim=2). Mosaic AVERAGE in the consumer, "
                "or remap onto L/Z/E/#. Dest M/U/Y conservative is deferred.",
                grtyp=grtyp,
                method="conservative",
            )
    return "conservative"
