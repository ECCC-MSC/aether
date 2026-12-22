"""TypedDict helpers for common RPN grid ``attrs`` keys.

``Grid.attrs`` remains ``Dict[str, Any]`` for fingerprint / JSON; builders
construct via these helpers for static typing only (no runtime validation).
"""

from __future__ import annotations

from typing import NotRequired, TypedDict


class GridAttrsBase(TypedDict, total=False):
    ig1: int
    ig2: int
    ig3: int
    ig4: int
    ni: int
    nj: int


class RotatedAttrs(GridAttrsBase, total=False):
    xlat1: float
    xlon1: float
    xlat2: float
    xlon2: float


class PolarStereoAttrs(GridAttrsBase, total=False):
    ps_pi: float
    ps_pj: float
    ps_d60: float
    ps_dlon: float
    ps_earth_radius: NotRequired[float]


class ObliqueStereoAttrs(GridAttrsBase, total=False):
    clat: float
    clon: float
    d60: float
    dgrw: NotRequired[float]


class LambertAttrs(GridAttrsBase, total=False):
    latin1: float
    latin2: float
    yaxislon: float
    yaxislat: float
    xlat11: float
    xlon11: float
    dx_km: float
    dy_km: float


def base_attrs(
    *,
    ig1: int,
    ig2: int,
    ig3: int,
    ig4: int,
    ni: int,
    nj: int,
) -> GridAttrsBase:
    return {"ig1": ig1, "ig2": ig2, "ig3": ig3, "ig4": ig4, "ni": ni, "nj": nj}


def rotated_attrs(
    *,
    ig1: int,
    ig2: int,
    ig3: int,
    ig4: int,
    ni: int,
    nj: int,
    xlat1: float,
    xlon1: float,
    xlat2: float,
    xlon2: float,
) -> RotatedAttrs:
    out: RotatedAttrs = base_attrs(ig1=ig1, ig2=ig2, ig3=ig3, ig4=ig4, ni=ni, nj=nj)
    out.update(xlat1=xlat1, xlon1=xlon1, xlat2=xlat2, xlon2=xlon2)
    return out


def polar_stereo_attrs(
    *,
    ig1: int,
    ig2: int,
    ig3: int,
    ig4: int,
    ni: int,
    nj: int,
    ps_pi: float,
    ps_pj: float,
    ps_d60: float,
    ps_dlon: float,
) -> PolarStereoAttrs:
    out: PolarStereoAttrs = base_attrs(
        ig1=ig1, ig2=ig2, ig3=ig3, ig4=ig4, ni=ni, nj=nj
    )
    out.update(ps_pi=ps_pi, ps_pj=ps_pj, ps_d60=ps_d60, ps_dlon=ps_dlon)
    return out


def oblique_stereo_attrs(
    *,
    ig1: int,
    ig2: int,
    ig3: int,
    ig4: int,
    ni: int,
    nj: int,
    clat: float,
    clon: float,
    d60: float,
    dgrw: float = 0.0,
) -> ObliqueStereoAttrs:
    out: ObliqueStereoAttrs = base_attrs(
        ig1=ig1, ig2=ig2, ig3=ig3, ig4=ig4, ni=ni, nj=nj
    )
    out.update(clat=clat, clon=clon, d60=d60, dgrw=dgrw)
    return out


def lambert_attrs(
    *,
    ig1: int,
    ig2: int,
    ig3: int,
    ig4: int,
    ni: int,
    nj: int,
    latin1: float,
    latin2: float,
    yaxislon: float,
    yaxislat: float,
    xlat11: float,
    xlon11: float,
    dx_km: float,
    dy_km: float,
) -> LambertAttrs:
    out: LambertAttrs = base_attrs(ig1=ig1, ig2=ig2, ig3=ig3, ig4=ig4, ni=ni, nj=nj)
    out.update(
        latin1=latin1,
        latin2=latin2,
        yaxislon=yaxislon,
        yaxislat=yaxislat,
        xlat11=xlat11,
        xlon11=xlon11,
        dx_km=dx_km,
        dy_km=dy_km,
    )
    return out
