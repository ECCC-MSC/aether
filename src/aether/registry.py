"""Plugin registry for horizontal grid type handlers."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, TypeVar

from aether.errors import GridError

if TYPE_CHECKING:
    from aether.grids.protocol import GridHandler

_REGISTRY: dict[str, GridHandler] = {}

H = TypeVar("H", bound=type)


def register(grtyp: str) -> Callable[[H], H]:
    """Decorator: register a GridHandler class (instantiated once)."""

    def deco(cls: H) -> H:
        key = str(grtyp).strip().upper()
        inst = cls()
        inst.grtyp = key
        _REGISTRY[key] = inst
        return cls

    return deco


def _ensure() -> None:
    if not _REGISTRY:
        import aether.grids  # noqa: F401


def get(grtyp: str) -> GridHandler:
    _ensure()
    key = str(grtyp).strip().upper()
    if key not in _REGISTRY:
        raise GridError(f"no grid handler registered for grtyp={grtyp!r}", grtyp=grtyp)
    return _REGISTRY[key]


def known() -> list[str]:
    _ensure()
    return sorted(_REGISTRY)
