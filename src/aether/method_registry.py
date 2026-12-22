"""Method builder registry (stencil / agg / geom / control).

Many AGG/GEOM methods are still nearest/bilinear **proxies**: the registry
stores ``MethodHandler.approx`` (e.g. ``"nearest_proxy"``, ``"bilinear_proxy"``)
and weight builders copy that into ``Weights.meta["approx"]``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Literal, Optional

from aether.errors import MethodError
from aether.grid import Grid
from aether.methods import (
    AGG_METHODS,
    GEOM_METHODS,
    STENCIL_METHODS,
    Extrap,
    Method,
    normalize_method,
)
from aether.weights import Weights

Builder = Callable[..., Weights]

Kind = Literal["stencil", "agg", "geom", "control"]

_BILINEAR_PROXY = {
    Method.VECTOR_AVERAGE,
    Method.ALIASED,
}

_AGGREGATION_METHODS = {
    Method.AVERAGE,
}

_SPI_AVERAGE_METHODS = {
    Method.SPI_AVERAGE,
}

_MIXT_METHODS = {
    Method.MIXT,
    Method.MIXTBC,
}

_CONSERVATIVE_METHODS = {
    Method.CONSERVATIVE,
    Method.NORMALIZED_CONSERVATIVE,
    Method.IV_CONSERVATIVE,
    Method.IV_NORMALIZED_CONSERVATIVE,
}


@dataclass(frozen=True)
class MethodHandler:
    method: Method
    kind: Kind
    build: Optional[Builder]
    approx: Optional[str] = None


_REGISTRY: Dict[Method, MethodHandler] = {}


def register_method(
    method: Method,
    *,
    kind: Kind,
    builder: Optional[Builder] = None,
    approx: Optional[str] = None,
) -> None:
    _REGISTRY[method] = MethodHandler(
        method=method, kind=kind, build=builder, approx=approx
    )


def get_method(method: str | Method) -> MethodHandler:
    _ensure()
    m = normalize_method(method)
    if m not in _REGISTRY:
        raise MethodError(f"unsupported method: {m}", method=str(m))
    return _REGISTRY[m]


def known_methods() -> list[str]:
    _ensure()
    return sorted(h.method.value for h in _REGISTRY.values())


def _ensure() -> None:
    if not _REGISTRY:
        _bootstrap()


def _bootstrap() -> None:
    from aether import build as build_mod

    def stencil_builder(
        src: Grid,
        dst: Grid,
        method: Method,
        *,
        extrap: Extrap,
        extrap_value: float,
        **kwargs,
    ) -> Weights:
        grtyp = str(src.grtyp).strip().upper()
        if grtyp == "M":
            return build_mod._build_m_weights(
                src, dst, method, extrap=extrap, extrap_value=extrap_value, **kwargs
            )
        if grtyp == "RG":
            return build_mod._build_reduced_gg_weights(
                src, dst, method, extrap=extrap, extrap_value=extrap_value, **kwargs
            )
        return build_mod._build_stencil_weights(
            src, dst, method, extrap=extrap, extrap_value=extrap_value, **kwargs
        )

    def proxy_builder(
        src: Grid,
        dst: Grid,
        method: Method,
        *,
        extrap: Extrap,
        extrap_value: float,
        **kwargs,
    ) -> Weights:
        return build_mod._build_proxy_weights(
            src, dst, method, extrap=extrap, extrap_value=extrap_value, **kwargs
        )

    def conservative_builder(
        src: Grid,
        dst: Grid,
        method: Method,
        *,
        extrap: Extrap,
        extrap_value: float,
        **kwargs,
    ) -> Weights:
        return build_mod._build_conservative_weights(
            src, dst, method, extrap=extrap, extrap_value=extrap_value, **kwargs
        )

    def aggregation_builder(
        src: Grid,
        dst: Grid,
        method: Method,
        *,
        extrap: Extrap,
        extrap_value: float,
        **kwargs,
    ) -> Weights:
        return build_mod._build_aggregation_weights(
            src, dst, method, extrap=extrap, extrap_value=extrap_value, **kwargs
        )

    def spi_average_builder(
        src: Grid,
        dst: Grid,
        method: Method,
        *,
        extrap: Extrap,
        extrap_value: float,
        **kwargs,
    ) -> Weights:
        return build_mod._build_spi_average_weights(
            src, dst, method, extrap=extrap, extrap_value=extrap_value, **kwargs
        )

    def mixt_builder(
        src: Grid,
        dst: Grid,
        method: Method,
        *,
        extrap: Extrap,
        extrap_value: float,
        **kwargs,
    ) -> Weights:
        return build_mod._build_mixt_weights(
            src, dst, method, extrap=extrap, extrap_value=extrap_value, **kwargs
        )

    for m in STENCIL_METHODS:
        # BILINEAR normalizes to LINEAR; still register LINEAR path only once
        key = Method.LINEAR if m is Method.BILINEAR else m
        if key in _REGISTRY:
            continue
        register_method(key, kind="stencil", builder=stencil_builder, approx=None)

    for m in AGG_METHODS:
        if m in _CONSERVATIVE_METHODS:
            register_method(m, kind="agg", builder=conservative_builder, approx=None)
            continue
        if m in _AGGREGATION_METHODS:
            register_method(m, kind="agg", builder=aggregation_builder, approx=None)
            continue
        if m in _SPI_AVERAGE_METHODS:
            register_method(m, kind="agg", builder=spi_average_builder, approx=None)
            continue
        if m in _MIXT_METHODS:
            register_method(m, kind="agg", builder=mixt_builder, approx=None)
            continue
        approx = "bilinear_proxy" if m in _BILINEAR_PROXY else "nearest_proxy"
        register_method(m, kind="agg", builder=proxy_builder, approx=approx)

    for m in GEOM_METHODS:
        if m in _CONSERVATIVE_METHODS:
            register_method(m, kind="geom", builder=conservative_builder, approx=None)
            continue
        register_method(m, kind="geom", builder=proxy_builder, approx="bilinear_proxy")

    for m in (Method.NOP, Method.BUFFER, Method.WEIGHTINDEX):
        register_method(m, kind="control", builder=None, approx=None)
