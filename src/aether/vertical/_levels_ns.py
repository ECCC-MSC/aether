"""Tier-1 ``levels.*`` constructors (thin wrappers around :class:`Axis`)."""

from __future__ import annotations

from typing import Any, Optional, Sequence, Union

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
    ptop_hpa: Optional[float] = None,
    ptop_pa: Optional[float] = None,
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
    b: Optional[Union[Sequence[float], np.ndarray]] = None,
    c: Optional[Union[Sequence[float], np.ndarray]] = None,
    *,
    pref: Optional[float] = None,
    ip1: Optional[Union[Sequence[int], np.ndarray]] = None,
    hyb: Optional[Union[Sequence[float], np.ndarray]] = None,
    values: Optional[Union[Sequence[float], np.ndarray]] = None,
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


def from_dataarray(da: Any, *, vertical_dim: Optional[str] = None) -> Axis:
    return Axis.from_dataarray(da, vertical_dim=vertical_dim)


def from_dataset(ds: Any, *, var: Optional[str] = None, vertical_dim: Optional[str] = None) -> Axis:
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
