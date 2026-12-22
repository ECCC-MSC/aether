"""Science-friendly method / extrap names ↔ Visint / ZRef strings."""

from __future__ import annotations

from aether.errors import MethodError

# Canonical Visint interptype strings
_METHOD_CANON = {
    "nearest": "nearestneighbour",
    "nearestneighbour": "nearestneighbour",
    "nearestneighbor": "nearestneighbour",
    "linear": "linear",
    "cubic": "cubiclagrange",
    "cubiclagrange": "cubiclagrange",
    "cubicwithderivs": "cubicwithderivs",
    "cubicwithderiv": "cubicwithderivs",
}

# Canonical Visint extraptype (Tier-1/2 reject surface*)
_EXTRAP_CANON = {
    "clamp": "clamped",
    "clamped": "clamped",
    "lapse": "lapserate",
    "lapserate": "lapserate",
    "fixed": "fixed",
    "abort": "abort",
    "value": "fixed",
    "nearest": "clamped",
    "nearestneighbour": "clamped",
    "nearestneighbor": "clamped",
}

_ZREF_METHOD = {
    "nearestneighbour": "NEAREST",
    "linear": "LINEAR",
    "cubiclagrange": "CUBIC",
    "cubicwithderivs": "CUBICWITHDERIVS",
}

_ZREF_EXTRAP = {
    "clamped": "CLAMPED",
    "lapserate": "LAPSERATE",
}


def _key(s: str) -> str:
    return str(s).strip().lower().replace("-", "").replace("_", "")


def normalize_vertical_method(value: str) -> str:
    """Map user / legacy method → Visint ``interptype`` string."""
    key = _key(value)
    if key in _METHOD_CANON:
        return _METHOD_CANON[key]
    raise MethodError(f"unknown vertical interp method {value!r}", method=value)


def normalize_vertical_extrap(value: str) -> str:
    """Map user / legacy extrap → Visint ``extraptype`` (no surface*)."""
    key = _key(value)
    if key in ("surface", "surfacewind"):
        raise MethodError(
            "surface/surfacewind are Tier-3 only; use VerticalInterpolator."
            "videfset_surface",
            method=value,
        )
    if key in _EXTRAP_CANON:
        return _EXTRAP_CANON[key]
    raise MethodError(f"unknown vertical extrap {value!r}", method=value)


# Aliases — prefer ``normalize_vertical_*`` to avoid clashing with horizontal
# ``aether.methods.normalize_method`` / ``normalize_extrap``.
normalize_method = normalize_vertical_method
normalize_extrap = normalize_vertical_extrap


def to_zref_method(interptype: str) -> str:
    """Visint interptype → georef INTERP_DEGREE."""
    key = normalize_vertical_method(interptype)
    if key not in _ZREF_METHOD:
        raise MethodError(f"method not supported on ZRef path: {interptype!r}", method=interptype)
    return _ZREF_METHOD[key]


def to_zref_extrap(extraptype: str) -> str:
    """Visint extraptype → georef EXTRAP_DEGREE (CLAMPED/LAPSERATE only)."""
    key = normalize_vertical_extrap(extraptype)
    if key not in _ZREF_EXTRAP:
        raise MethodError(
            f"extrap {extraptype!r} not supported on pressure ZRef path "
            f"(use clamp or lapse; fixed/abort need Visint/kernels)",
            method=extraptype,
        )
    return _ZREF_EXTRAP[key]
