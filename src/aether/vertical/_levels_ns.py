"""Tier-1 ``levels.*`` constructors (thin wrappers around :class:`Axis`)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Union

import numpy as np

from aether.vertical._axis import Axis


def pressure_hpa(values: Union[Sequence[float], np.ndarray], *, dim_name: str = "vertical") -> Axis:
    return Axis.pressure(hpa=values, dim_name=dim_name)


def pressure_pa(values: Union[Sequence[float], np.ndarray], *, dim_name: str = "vertical") -> Axis:
    return Axis.pressure(pa=values, dim_name=dim_name)


def sigma(values: Union[Sequence[float], np.ndarray], *, dim_name: str = "vertical") -> Axis:
    return Axis.sigma(values, dim_name=dim_name)


def eta(
    values: Union[Sequence[float], np.ndarray],
    *,
    ptop_hpa: float | None = None,
    ptop_pa: float | None = None,
    dim_name: str = "vertical",
) -> Axis:
    return Axis.eta(values, ptop_hpa=ptop_hpa, ptop_pa=ptop_pa, dim_name=dim_name)


def height_agl_m(values: Union[Sequence[float], np.ndarray], *, dim_name: str = "vertical") -> Axis:
    return Axis.height_agl(values, dim_name=dim_name)


def height_asl_m(values: Union[Sequence[float], np.ndarray], *, dim_name: str = "vertical") -> Axis:
    return Axis.height_asl(values, dim_name=dim_name)


def hybrid(
    vcode: int,
    a: Union[Sequence[float], np.ndarray],
    b: Union[Sequence[float], np.ndarray] | None = None,
    c: Union[Sequence[float], np.ndarray] | None = None,
    *,
    pref: float | None = None,
    ip1: Union[Sequence[int], np.ndarray] | None = None,
    hyb: Union[Sequence[float], np.ndarray] | None = None,
    values: Union[Sequence[float], np.ndarray] | None = None,
    dim_name: str = "vertical",
) -> Axis:
    return Axis.hybrid(
        vcode,
        a,
        b=b,
        c=c,
        pref=pref,
        ip1=ip1,
        hyb=hyb,
        values=values,
        dim_name=dim_name,
    )


def from_dataarray(da: Any, *, vertical_dim: str | None = None) -> Axis:
    return Axis.from_dataarray(da, vertical_dim=vertical_dim)


def from_dataset(ds: Any, *, var: str | None = None, vertical_dim: str | None = None) -> Axis:
    return Axis.from_dataset(ds, var=var, vertical_dim=vertical_dim)


# Namespace object so ``levels.pressure_hpa`` works when imported as ``levels``.
class _LevelsNS:
    pressure_hpa = staticmethod(pressure_hpa)
    pressure_pa = staticmethod(pressure_pa)
    sigma = staticmethod(sigma)
    eta = staticmethod(eta)
    height_agl_m = staticmethod(height_agl_m)
    height_asl_m = staticmethod(height_asl_m)
    hybrid = staticmethod(hybrid)
    from_dataarray = staticmethod(from_dataarray)
    from_dataset = staticmethod(from_dataset)


levels = _LevelsNS()
