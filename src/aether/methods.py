"""Interpolation method and extrapolation enums (georef-inspired names)."""

from __future__ import annotations

from enum import Enum
from typing import Union

from aether.errors import MethodError


class Method(str, Enum):
    NEAREST = "nearest"
    BILINEAR = "bilinear"  # alias for linear
    LINEAR = "linear"
    CUBIC = "cubic"
    NORMALIZED_CONSERVATIVE = "normalized_conservative"
    CONSERVATIVE = "conservative"
    MAXIMUM = "maximum"
    MINIMUM = "minimum"
    SUM = "sum"
    AVERAGE = "average"
    SPI_AVERAGE = "spi_average"
    MIXT = "mixt"
    MIXTBC = "mixtbc"
    VARIANCE = "variance"
    SQUARE = "square"
    NORMALIZED_COUNT = "normalized_count"
    COUNT = "count"
    VECTOR_AVERAGE = "vector_average"
    NOP = "nop"
    ACCUM = "accum"
    BUFFER = "buffer"
    SUBNEAREST = "subnearest"
    SUBLINEAR = "sublinear"
    WEIGHTINDEX = "weightindex"
    # Geometry / raster (IV_*)
    FAST = "fast"
    WITHIN = "within"
    INTERSECT = "intersect"
    CENTROID = "centroid"
    ALIASED = "aliased"
    IV_CONSERVATIVE = "iv_conservative"
    IV_NORMALIZED_CONSERVATIVE = "iv_normalized_conservative"
    IV_POINT_CONSERVATIVE = "iv_point_conservative"
    IV_LENGTH_CONSERVATIVE = "iv_length_conservative"
    IV_LENGTH_NORMALIZED_CONSERVATIVE = "iv_length_normalized_conservative"
    IV_LENGTH_ALIASED = "iv_length_aliased"


class Extrap(str, Enum):
    UNDEF = "undef"
    MAXIMUM = "maximum"
    MINIMUM = "minimum"
    VALUE = "value"
    ABORT = "abort"
    NEAREST = "nearest"


class Combine(str, Enum):
    REPLACE = "replace"
    MIN = "min"
    MAX = "max"
    SUM = "sum"
    AVERAGE = "average"


# Methods implemented via sparse COO stencils (Mojo build/apply).
STENCIL_METHODS = {
    Method.NEAREST,
    Method.BILINEAR,
    Method.LINEAR,
    Method.CUBIC,
    Method.SUBNEAREST,
    Method.SUBLINEAR,
}

# Methods implemented via aggregation over overlapping source cells.
AGG_METHODS = {
    Method.MAXIMUM,
    Method.MINIMUM,
    Method.SUM,
    Method.AVERAGE,
    Method.SPI_AVERAGE,
    Method.MIXT,
    Method.MIXTBC,
    Method.VARIANCE,
    Method.SQUARE,
    Method.COUNT,
    Method.NORMALIZED_COUNT,
    Method.CONSERVATIVE,
    Method.NORMALIZED_CONSERVATIVE,
    Method.VECTOR_AVERAGE,
    Method.ACCUM,
}

# Geometry / polygon methods (partial / simplified ports).
GEOM_METHODS = {
    Method.FAST,
    Method.WITHIN,
    Method.INTERSECT,
    Method.CENTROID,
    Method.ALIASED,
    Method.IV_CONSERVATIVE,
    Method.IV_NORMALIZED_CONSERVATIVE,
    Method.IV_POINT_CONSERVATIVE,
    Method.IV_LENGTH_CONSERVATIVE,
    Method.IV_LENGTH_NORMALIZED_CONSERVATIVE,
    Method.IV_LENGTH_ALIASED,
}


def normalize_method(method: Union[str, Method]) -> Method:
    if isinstance(method, Method):
        m = method
    else:
        key = str(method).strip().lower().replace("-", "_")
        aliases = {
            "bilinear": Method.LINEAR,
            "linear": Method.LINEAR,
            "bi_linear": Method.LINEAR,
            "nn": Method.NEAREST,
            "nearest_neighbour": Method.NEAREST,
            "nearest_neighbor": Method.NEAREST,
            "aggr": Method.AVERAGE,
            "geoscan_average": Method.SPI_AVERAGE,
        }
        if key in aliases:
            return aliases[key]
        try:
            m = Method(key)
        except ValueError as exc:
            raise MethodError(f"unknown remapping method: {method!r}", method=key) from exc
    if m is Method.BILINEAR:
        return Method.LINEAR
    return m


def normalize_extrap(extrap: Union[str, Extrap]) -> Extrap:
    if isinstance(extrap, Extrap):
        return extrap
    key = str(extrap).strip().lower().replace("-", "").replace("_", "")
    aliases = {
        "nearest": Extrap.NEAREST,
        "nearestneighbour": Extrap.NEAREST,
        "nearestneighbor": Extrap.NEAREST,
    }
    if key in aliases:
        return aliases[key]
    try:
        return Extrap(key)
    except ValueError as exc:
        raise MethodError(f"unknown extrap mode: {extrap!r}", method=key) from exc
