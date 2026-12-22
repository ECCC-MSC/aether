"""Surface-layer physics stubs from ezinterpv TestVI (Yves Delage / Blezius).

Float32-primary (TestVI notes surface routines do not work with real(8)).
TQ stubs: ``sl_state_value`` / ``sl_flux_gradient``.
Wind stubs: ``sl_state_value_wind`` / ``sl_flux_gradient_wind``.
"""

from __future__ import annotations

import numpy as np

# TQ surfcon (TestVI m_slStateValueStub / m_slFluxGradientStub)
_AS_TQ = np.float32(12.0)
_ASX_TQ = np.float32(5.0)
_CI = np.float32(40.0)
_BETA = np.float32(1.0)
_FACTN_TQ = np.float32(1.2)
_HMIN_TQ = np.float32(30.0)

# Wind surfcon (slightly different ASX / HMIN)
_AS_W = np.float32(12.0)
_ASX_W = np.float32(13.0)
_FACTN_W = np.float32(1.2)
_HMIN_W = np.float32(40.0)
_ANGMAX = np.float32(0.85)

_RAC3 = np.float32(np.sqrt(3.0))


def _f32(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32).reshape(-1))


def sl_state_value(
    z: np.ndarray,
    z0t: np.ndarray,
    ilmo: np.ndarray,
    h: np.ndarray,
) -> np.ndarray:
    """Integrated SL function for T/q (TestVI ``m_slStateValueStub``)."""
    z = _f32(z)
    z0t = _f32(z0t)
    ilmo = _f32(ilmo)
    h = _f32(h)
    n = int(z.size)
    fh = np.empty(n, dtype=np.float32)
    for j in range(n):
        lzz0t = np.log(z[j] / z0t[j] + np.float32(1.0))
        if ilmo[j] <= 0.0:
            fh[j] = _fhi_tq(z[j] + z0t[j], z0t[j], ilmo[j], lzz0t)
        else:
            hi = np.float32(
                1.0
                / max(
                    float(h[j]),
                    float(_HMIN_TQ),
                    float(_FACTN_TQ / (4.0 * _AS_TQ * _BETA * ilmo[j])),
                    float((z[j] + 10.0 * z0t[j]) * _FACTN_TQ),
                )
            )
            fh[j] = _BETA * (
                lzz0t
                + min(
                    _psi(z[j] + z0t[j], ilmo[j], hi)
                    - _psi(z0t[j], ilmo[j], hi),
                    float(_ASX_TQ * _BETA * ilmo[j] * z[j]),
                )
            )
    return fh


def sl_flux_gradient(
    ttop: np.ndarray,
    tsurf: np.ndarray,
    ztop: np.ndarray,
    z0t: np.ndarray,
    ilmo: np.ndarray,
    h: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Surface flux + dT/dz at SL top (TestVI ``m_slFluxGradientStub``).

    ``FH`` and ``PHIH`` are evaluated in float32 (the stub downcasts), while
    ``ft`` / ``dtdz`` accumulate in float64 as Visint's ``real(8)`` build does.
    """
    ttop64 = np.asarray(ttop, dtype=np.float64).reshape(-1)
    tsurf64 = np.asarray(tsurf, dtype=np.float64).reshape(-1)
    ztop64 = np.asarray(ztop, dtype=np.float64).reshape(-1)
    z0t64 = np.asarray(z0t, dtype=np.float64).reshape(-1)
    ztop32 = _f32(ztop)
    z0t32 = _f32(z0t)
    ilmo32 = _f32(ilmo)
    h32 = _f32(h)
    fh = sl_state_value(ztop32, z0t32, ilmo32, h32).astype(np.float64)
    ft = (ttop64 - tsurf64) / fh
    dtdz = np.empty_like(ft)
    for j in range(ft.size):
        dtdz[j] = (
            ft[j]
            * float(_phih(ztop32[j], ilmo32[j], h32[j]))
            / (ztop64[j] + z0t64[j])
        )
    return ft, dtdz


def sl_state_value_wind(
    z: np.ndarray,
    z0: np.ndarray,
    ilmo: np.ndarray,
    h: np.ndarray,
) -> np.ndarray:
    """Integrated SL function for wind (TestVI ``m_slStateValueWindStub``)."""
    z = _f32(z)
    z0 = _f32(z0)
    ilmo = _f32(ilmo)
    h = _f32(h)
    n = int(z.size)
    fm = np.empty(n, dtype=np.float32)
    for j in range(n):
        lzz0 = np.log(z[j] / z0[j] + np.float32(1.0))
        if ilmo[j] <= 0.0:
            fm[j] = _fmi_w(z[j] + z0[j], z0[j], ilmo[j], lzz0)
        else:
            hi = np.float32(
                1.0
                / max(
                    float(h[j]),
                    float(_HMIN_W),
                    float(_FACTN_W / (4.0 * _AS_W * _BETA * ilmo[j])),
                    float((z[j] + 10.0 * z0[j]) * _FACTN_W),
                )
            )
            fm[j] = lzz0 + min(
                _psi(z[j] + z0[j], ilmo[j], hi) - _psi(z0[j], ilmo[j], hi),
                float(_ASX_W * _BETA * ilmo[j] * z[j]),
            )
    return fm


def sl_flux_gradient_wind(
    utop: np.ndarray,
    vtop: np.ndarray,
    ztop: np.ndarray,
    z0: np.ndarray,
    ilmo: np.ndarray,
    h: np.ndarray,
    lat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Wind stress + slopes at SL top. Returns nss, dudz, dvdz, angtop, angmax."""
    utop = _f32(utop)
    vtop = _f32(vtop)
    ztop = _f32(ztop)
    z0 = _f32(z0)
    ilmo = _f32(ilmo)
    h = _f32(h)
    lat = _f32(lat)
    fm = sl_state_value_wind(ztop, z0, ilmo, h)
    n = utop.size
    nss = np.empty(n, dtype=np.float32)
    dudz = np.empty(n, dtype=np.float32)
    dvdz = np.empty(n, dtype=np.float32)
    angtop = np.empty(n, dtype=np.float32)
    for j in range(n):
        speed = np.sqrt(utop[j] ** 2 + vtop[j] ** 2)
        angtop[j] = np.arctan2(
            vtop[j], np.copysign(np.abs(utop[j]) + np.float32(1.0e-5), utop[j])
        )
        nss[j] = speed / fm[j]
        ph = _phim_w(ztop[j], ilmo[j], h[j])
        dudz[j] = (
            nss[j] * ph * np.cos(angtop[j]) / (ztop[j] + z0[j])
            + speed * np.sin(angtop[j]) * _ANGMAX * np.sin(lat[j]) / h[j]
        )
        dvdz[j] = (
            nss[j] * ph * np.sin(angtop[j]) / (ztop[j] + z0[j])
            - speed * np.cos(angtop[j]) * _ANGMAX * np.sin(lat[j]) / h[j]
        )
    return nss, dudz, dvdz, angtop, float(_ANGMAX)


def _phih(z: float, ilmo: float, h: float) -> np.float32:
    hh = max(1.0 - z / h, float(_FACTN_TQ) - 1.0)
    if ilmo > 0.0:
        return _BETA * min(
            1.0 + float(_ASX_TQ) * float(_BETA) * z * ilmo,
            0.5 * (hh + np.sqrt(hh**2 + 4.0 * float(_AS_TQ) * float(_BETA) * z * ilmo * hh)),
        )
    return (1.0 - float(_CI) * float(_BETA) * z * ilmo) ** (-1.0 / 3.0)


def _phim_w(z: float, ilmo: float, h: float) -> np.float32:
    hh = max(1.0 - z / h, float(_FACTN_W) - 1.0)
    if ilmo > 0.0:
        return min(
            1.0 + float(_ASX_W) * float(_BETA) * z * ilmo,
            0.5 * (hh + np.sqrt(hh**2 + 4.0 * float(_AS_W) * float(_BETA) * z * ilmo * hh)),
        )
    return (1.0 - float(_CI) * float(_BETA) * z * ilmo) ** (-1.0 / 6.0)


def _psi(z: float, ilmo: float, hi: float) -> float:
    d = 4.0 * float(_AS_TQ) * float(_BETA) * ilmo
    c = d * hi - hi**2
    b = d - 2.0 * hi
    a = np.sqrt(1.0 + b * z - c * z**2)
    return 0.5 * (
        a
        - z * hi
        - np.log(1.0 + b * z * 0.5 + a)
        - b / (2.0 * np.sqrt(c)) * np.arcsin((b - 2.0 * c * z) / d)
    )


def _fhi_tq(z: float, z0t: float, ilmo: float, lzz0t: float) -> np.float32:
    y = (1.0 - float(_CI) * z * float(_BETA) * ilmo) ** (1.0 / 3.0)
    y0 = (1.0 - float(_CI) * z0t * float(_BETA) * ilmo) ** (1.0 / 3.0)
    return _BETA * (
        lzz0t
        + 1.5 * np.log((y0**2 + y0 + 1.0) / (y**2 + y + 1.0))
        + float(_RAC3)
        * np.arctan(float(_RAC3) * 2.0 * (y - y0) / ((2.0 * y0 + 1.0) * (2.0 * y + 1.0) + 3.0))
    )


def _fmi_w(z: float, z0: float, ilmo: float, lzz0: float) -> np.float32:
    x = (1.0 - float(_CI) * z * float(_BETA) * ilmo) ** (1.0 / 6.0)
    x0 = (1.0 - float(_CI) * z0 * float(_BETA) * ilmo) ** (1.0 / 6.0)
    return lzz0 + np.log(
        (x0 + 1.0) ** 2
        * np.sqrt(x0**2 - x0 + 1.0)
        * (x0**2 + x0 + 1.0) ** 1.5
        / ((x + 1.0) ** 2 * np.sqrt(x**2 - x + 1.0) * (x**2 + x + 1.0) ** 1.5)
    ) + float(_RAC3) * np.arctan(
        float(_RAC3)
        * ((x**2 - 1.0) * x0 - (x0**2 - 1.0) * x)
        / ((x0**2 - 1.0) * (x**2 - 1.0) + 3.0 * x * x0)
    )
