"""Typed exceptions for aether (easy to catch, easy to debug)."""

from __future__ import annotations

from typing import Any, Optional


class AetherError(Exception):
    """Base for all aether errors."""

    def __init__(self, message: str = "", **ctx: Any) -> None:
        self.grtyp: Optional[str] = ctx.pop("grtyp", None)
        self.method: Optional[str] = ctx.pop("method", None)
        self.shape: Any = ctx.pop("shape", None)
        self.n_src: Optional[int] = ctx.pop("n_src", None)
        self.n_dst: Optional[int] = ctx.pop("n_dst", None)
        self.variable: Optional[str] = ctx.pop("variable", None)
        self.path: Optional[str] = ctx.pop("path", None)
        self.backend: Optional[str] = ctx.pop("backend", None)
        self._extra = ctx
        bits: list[str] = []
        if self.grtyp is not None:
            bits.append(f"grtyp={self.grtyp!r}")
        if self.method is not None:
            bits.append(f"method={self.method!r}")
        if self.shape is not None:
            bits.append(f"shape={self.shape}")
        if self.n_src is not None:
            bits.append(f"n_src={self.n_src}")
        if self.n_dst is not None:
            bits.append(f"n_dst={self.n_dst}")
        if self.variable is not None:
            bits.append(f"variable={self.variable!r}")
        if self.path is not None:
            bits.append(f"path={self.path!r}")
        if self.backend is not None:
            bits.append(f"backend={self.backend!r}")
        for k, v in self._extra.items():
            bits.append(f"{k}={v!r}")
        if bits:
            suffix = ", ".join(bits)
            message = f"{message} ({suffix})" if message else suffix
        super().__init__(message)


class GridError(AetherError):
    """Horizontal grid construction / coordinate failure."""


class MethodError(AetherError):
    """Unsupported method, remapping failure, or bad combine mode."""


class WeightError(AetherError):
    """COO weight container or apply-path failure."""


class ExtrapAbort(AetherError):
    """Destination point outside source grid under Extrap.ABORT."""
