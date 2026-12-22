"""Pure-NumPy RPN grid math (ported from RPN / python-rpn; no C deps)."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from aether.constants import DEG2RAD, RAD2DEG

_DEG2RAD = DEG2RAD
_RAD2DEG = RAD2DEG
_IDENTITY_E = (0.0, 180.0, 0.0, 270.0)
# Polar-stereo (N/S): librmn / georef ez_gfxyfll style (scientific notation).
_PS_EARTH_RADIUS = 6.371e6
_PS_SCALE_60 = 1.866025


def wrap_longitude(lon: np.ndarray) -> np.ndarray:
    """Wrap longitudes into ``[-180, 180)``.

    Fast path: if the array is already C-contiguous float64 in range, return it
    unchanged (no ``mod``). This matters for ``Grid.from_dataset`` which historically
    wrapped in both ``extract_lon_lat`` and ``Grid.__post_init__`` (#40).
    """
    arr = np.asarray(lon)
    if arr.dtype != np.float64 or not arr.flags["C_CONTIGUOUS"]:
        arr = np.ascontiguousarray(arr, dtype=np.float64)
    if arr.size == 0:
        return arr
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if lo >= -180.0 and hi < 180.0:
        return arr
    return np.mod(arr + 180.0, 360.0) - 180.0


def decode_egrid_ig_params(
    ig1: int, ig2: int, ig3: int, ig4: int
) -> Tuple[float, float, float, float]:
    i2b = ig3 & 3
    lg3 = ig3 >> 2
    lg1 = (ig1 << 2) | i2b
    i2b = ig4 & 3
    lg4 = ig4 >> 2
    lg2 = (ig2 << 2) | i2b
    if lg2 > 3600:
        lg2 = lg2 - 7201
    xg1 = (lg1 - 3600.0) / 40.0
    if lg3 < 3559:
        lg3 = lg3 + 16384
    xg2 = (lg3 - 3600.0) / 40.0
    xg3 = lg2 / 40.0
    xg4 = lg4 / 40.0
    return float(xg1), float(xg2), float(xg3), float(xg4)


def egrid_rot_matrix(
    xlat1: float, xlon1: float, xlat2: float, xlon2: float
) -> np.ndarray:
    rlat = np.array([xlat1, xlat2], dtype=np.float64) * _DEG2RAD
    rlon = np.array([xlon1, xlon2], dtype=np.float64) * _DEG2RAD
    clat = np.cos(rlat)
    xyz = np.stack((clat * np.cos(rlon), clat * np.sin(rlon), np.sin(rlat)), axis=1)
    xyz1, xyz2 = xyz[0], xyz[1]
    a = float(np.dot(xyz1, xyz2))
    b = float(
        np.sqrt(
            (xyz1[1] * xyz2[2] - xyz2[1] * xyz1[2]) ** 2
            + (xyz2[0] * xyz1[2] - xyz1[0] * xyz2[2]) ** 2
            + (xyz1[0] * xyz2[1] - xyz2[0] * xyz1[1]) ** 2
        )
    )
    c = float(np.linalg.norm(xyz1))
    d = float(
        np.sqrt(
            (((a * xyz1[0]) - xyz2[0]) / b) ** 2
            + (((a * xyz1[1]) - xyz2[1]) / b) ** 2
            + (((a * xyz1[2]) - xyz2[2]) / b) ** 2
        )
    )
    rot = np.empty((3, 3), dtype=np.float64)
    rot[0, :] = -xyz1 / c
    rot[1, 0] = (((a * xyz1[0]) - xyz2[0]) / b) / d
    rot[1, 1] = (((a * xyz1[1]) - xyz2[1]) / b) / d
    rot[1, 2] = (((a * xyz1[2]) - xyz2[2]) / b) / d
    rot[2, 0] = (xyz1[1] * xyz2[2] - xyz2[1] * xyz1[2]) / b
    rot[2, 1] = (xyz2[0] * xyz1[2] - xyz1[0] * xyz2[2]) / b
    rot[2, 2] = (xyz1[0] * xyz2[1] - xyz2[0] * xyz1[1]) / b
    return rot


def _rotated_mesh_to_xyz(
    rlon: np.ndarray, rlat: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rlon = np.asarray(rlon, dtype=np.float64).reshape(-1)
    rlat = np.asarray(rlat, dtype=np.float64).reshape(-1)
    clon = np.cos(rlon * _DEG2RAD)
    slon = np.sin(rlon * _DEG2RAD)
    clat = np.cos(rlat * _DEG2RAD)
    slat = np.sin(rlat * _DEG2RAD)
    x = clat[:, None] * clon[None, :]
    y = clat[:, None] * slon[None, :]
    z = np.broadcast_to(slat[:, None], (rlat.size, rlon.size))
    return x, y, z


def _xyz_to_lonlat(
    x: np.ndarray, y: np.ndarray, z: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    lat = np.arcsin(np.clip(z, -1.0, 1.0)) * _RAD2DEG
    lon = wrap_longitude(np.arctan2(y, x) * _RAD2DEG)
    return lon, lat


def rotated_egrid_to_lonlat(
    xlat1: float,
    xlon1: float,
    xlat2: float,
    xlon2: float,
    rlat: np.ndarray,
    rlon: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    if (
        abs(xlat1 - _IDENTITY_E[0]) < 1e-12
        and abs(xlon1 - _IDENTITY_E[1]) < 1e-12
        and abs(xlat2 - _IDENTITY_E[2]) < 1e-12
        and abs(xlon2 - _IDENTITY_E[3]) < 1e-12
    ):
        rlat_a = np.asarray(rlat, dtype=np.float64)
        rlon_a = np.asarray(rlon, dtype=np.float64)
        if rlat_a.ndim == 1 and rlon_a.ndim == 1:
            lon2d, lat2d = np.meshgrid(wrap_longitude(rlon_a), rlat_a, indexing="xy")
            return lat2d, lon2d
        return rlat_a, wrap_longitude(rlon_a)

    try:
        from aether import _mojo

        if _mojo.available():
            return _mojo.rotated_egrid_to_lonlat(
                xlat1, xlon1, xlat2, xlon2, rlat, rlon
            )
    except Exception:
        pass

    invrot = egrid_rot_matrix(xlat1, xlon1, xlat2, xlon2).T
    if np.ndim(rlat) == 1 and np.ndim(rlon) == 1:
        x, y, z = _rotated_mesh_to_xyz(rlon, rlat)
        xyz = np.stack((x, y, z), axis=-1)
        xyz3 = xyz @ invrot.T
        lon, lat = _xyz_to_lonlat(xyz3[..., 0], xyz3[..., 1], xyz3[..., 2])
        return lat, lon

    rlat_a = np.asarray(rlat, dtype=np.float64)
    rlon_a = np.asarray(rlon, dtype=np.float64)
    clat = np.cos(rlat_a * _DEG2RAD)
    xyz = np.stack(
        (
            clat * np.cos(rlon_a * _DEG2RAD),
            clat * np.sin(rlon_a * _DEG2RAD),
            np.sin(rlat_a * _DEG2RAD),
        ),
        axis=-1,
    )
    xyz3 = xyz @ invrot.T
    lon, lat = _xyz_to_lonlat(xyz3[..., 0], xyz3[..., 1], xyz3[..., 2])
    return lat, lon


def geographic_to_rotated_egrid(
    xlat1: float,
    xlon1: float,
    xlat2: float,
    xlon2: float,
    lat: np.ndarray,
    lon: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    if (
        abs(xlat1 - _IDENTITY_E[0]) < 1e-12
        and abs(xlon1 - _IDENTITY_E[1]) < 1e-12
        and abs(xlat2 - _IDENTITY_E[2]) < 1e-12
        and abs(xlon2 - _IDENTITY_E[3]) < 1e-12
    ):
        return np.asarray(lat, dtype=np.float64), wrap_longitude(np.asarray(lon, dtype=np.float64))

    try:
        from aether import _mojo

        if _mojo.available():
            return _mojo.geographic_to_rotated_egrid(
                xlat1, xlon1, xlat2, xlon2, lat, lon
            )
    except Exception:
        pass

    rot = egrid_rot_matrix(xlat1, xlon1, xlat2, xlon2)
    lat_a = np.asarray(lat, dtype=np.float64)
    lon_a = wrap_longitude(np.asarray(lon, dtype=np.float64))
    clat = np.cos(lat_a * _DEG2RAD)
    xyz = np.stack(
        (
            clat * np.cos(lon_a * _DEG2RAD),
            clat * np.sin(lon_a * _DEG2RAD),
            np.sin(lat_a * _DEG2RAD),
        ),
        axis=-1,
    )
    xyz3 = xyz @ rot.T
    rlon, rlat = _xyz_to_lonlat(xyz3[..., 0], xyz3[..., 1], xyz3[..., 2])
    return rlat, rlon


def _xyfll32(
    dlat: np.float32, dlon: np.float32, d60: np.float32, dgrw: np.float32, nhem: int
) -> Tuple[np.float32, np.float32]:
    """Geographic → pole-relative PS grid units in IEEE-754 float32 (librmn ``xyfll``)."""
    dgtord = np.float32(1.7453292519943e-2)
    re = np.float32(_PS_SCALE_60) * np.float32(_PS_EARTH_RADIUS) / d60
    glon = -dlon if int(nhem) == 2 else dlon
    glat = -dlat if int(nhem) == 2 else dlat
    rlon = dgtord * (glon + dgrw)
    rlat = dgtord * glat
    sinlat = np.sin(rlat)
    r = re * np.sqrt((np.float32(1.0) - sinlat) / (np.float32(1.0) + sinlat))
    return np.float32(r * np.cos(rlon)), np.float32(r * np.sin(rlon))


def decode_ps_ig_params(
    grtyp: str, ig1: int, ig2: int, ig3: int, ig4: int
) -> Tuple[float, float, float, float]:
    """Decode N/S ``ig1..ig4`` → ``(pi, pj, d60_m, dgrw_deg)``.

    Port of librmn ``cigaxg('N'/'S')`` (old packing when ``ig4 < 32768``;
    new packing otherwise, IEEE-754 float32).
    """
    g = str(grtyp).strip().upper()
    if g not in {"N", "S"}:
        raise ValueError(f"decode_ps_ig_params expects N/S; got {grtyp!r}")
    if int(ig4) < 32768:
        # Old packing: pi←ig2, pj←ig1 (note the swap vs raw ig order)
        pi = np.float32(ig2) * np.float32(0.1)
        pj = np.float32(ig1) * np.float32(0.1)
        d60 = np.float32(ig4) * np.float32(100.0)
        dgrw = np.float32(ig3) * np.float32(0.01)
        return float(pi), float(pj), float(d60), float(dgrw)

    # New packing: lat/lon of grid point (1,1) → pole-relative (pi, pj) in float32
    jg3 = int(ig3)
    jg4 = int(ig4) - 32768
    d60 = np.float32(ig1) * np.float32(100.0)
    if int(ig3) > 32767:
        d60 = d60 * np.float32(10.0)
        jg3 = jg3 - 32768
    dgrw = np.float32(ig2) * np.float32(0.1)
    if jg4 > 16383:
        dgrw = np.float32(360.0) - dgrw
        jg4 = jg4 - 16384
    dlat = np.float32(90.0) - (np.float32(jg4) * np.float32(180.0) / np.float32(16383.0))
    dlon = np.float32(jg3) * np.float32(360.0) / np.float32(32767.0)
    nhem = 1 if g == "N" else 2
    x_rel, y_rel = _xyfll32(dlat, dlon, d60, dgrw, nhem)
    pi = np.float32(1.0) - x_rel
    pj = np.float32(1.0) - y_rel
    return float(pi), float(pj), float(d60), float(dgrw)


def decode_l_ig_params(
    ig1: int, ig2: int, ig3: int, ig4: int
) -> Tuple[float, float, float, float]:
    """Decode L ``ig1..ig4`` → ``(lat0, lon0, dlat, dlon)`` (librmn ``cigaxg('L')``)."""
    lat0 = np.float32(ig3) * np.float32(0.01) - np.float32(90.0)
    lon0 = np.float32(ig4) * np.float32(0.01)
    dlat = np.float32(ig1) * np.float32(0.01)
    dlon = np.float32(ig2) * np.float32(0.01)
    return float(lat0), float(lon0), float(dlat), float(dlon)


def _nint(x: float) -> int:
    """Fortran ``nint``: nearest integer, ties away from zero."""
    v = float(x)
    return int(np.floor(v + 0.5)) if v >= 0.0 else int(np.ceil(v - 0.5))


def encode_ps_ig_params(
    grtyp: str, pi: float, pj: float, d60: float, dgrw: float
) -> Tuple[int, int, int, int]:
    """Encode N/S ``(pi, pj, d60_m, dgrw_deg)`` → ``ig1..ig4``.

    Port of librmn ``cxgaig('N'/'S')`` (old packing when pole indices and
    ``d60`` fit; new packing otherwise). Inverse of :func:`decode_ps_ig_params`.
    """
    g = str(grtyp).strip().upper()
    if g not in {"N", "S"}:
        raise ValueError(f"encode_ps_ig_params expects N/S; got {grtyp!r}")
    xg1 = float(pi)
    xg2 = float(pj)
    xg3 = float(d60)
    xg4 = float(dgrw)
    ig1 = _nint(xg2 * 10.0)
    ig2 = _nint(xg1 * 10.0)
    ig3 = _nint(xg4 * 100.0)
    ig4 = _nint(xg3 * 0.01)
    while ig3 < 0:
        ig3 += 36000
    if ig1 < 0 or ig2 < 0 or ig1 > 2047 or ig2 > 2047 or ig4 > 32000:
        ig1 = 0
        ig2 = 0
        ig3 = 0
        ig4 = 32768
        if xg3 > 204700.0:
            ig3 = 32768
            ig1 = _nint(xg3 * 0.001)
        else:
            ig3 = 0
            ig1 = _nint(xg3 * 0.01)
        ig2 = _nint(xg4 * 10.0)
        if ig2 < 0:
            ig2 = abs(ig2)
            ig4 += 16384
        if ig2 > 1800:
            ig2 = abs(ig2 - 3600)
            ig4 += 16384
        nhem = 1 if g == "N" else 2
        lat, lon = _ps_llfxy(
            np.asarray(1.0 - xg1),
            np.asarray(1.0 - xg2),
            xg3,
            xg4,
            nhem,
        )
        dlat = 90.0 - float(np.asarray(lat).reshape(-1)[0])
        dlon = float(np.asarray(lon).reshape(-1)[0])
        if dlon < 0.0:
            dlon += 360.0
        ig3 += _nint(dlon * 32767.0 / 360.0)
        ig4 += _nint(dlat * 16383.0 / 180.0)
    return int(ig1), int(ig2), int(ig3), int(ig4)


def encode_l_ig_params(
    lat0: float, lon0: float, dlat: float, dlon: float
) -> Tuple[int, int, int, int]:
    """Encode L ``(lat0, lon0, dlat, dlon)`` → ``ig1..ig4`` (librmn ``cxgaig('L')``)."""
    ig1 = _nint(float(dlat) * 100.0)
    ig2 = _nint(float(dlon) * 100.0)
    ig3 = _nint((90.0 + float(lat0)) * 100.0)
    ig4 = _nint(float(lon0) * 100.0)
    while ig4 < 0:
        ig4 += 36000
    return int(ig1), int(ig2), int(ig3), int(ig4)


def _ps_xyfll(
    dlat: float, dlon: float, d60: float, dgrw: float, nhem: int
) -> Tuple[float, float]:
    """Geographic → pole-relative PS grid units (librmn ``xyfll``)."""
    re = _PS_SCALE_60 * _PS_EARTH_RADIUS / float(d60)
    glon = float(dlon)
    glat = float(dlat)
    if int(nhem) == 2:
        glon = -glon
        glat = -glat
    rlon = (glon + float(dgrw)) * _DEG2RAD
    rlat = glat * _DEG2RAD
    sinlat = np.sin(rlat)
    r = re * np.sqrt((1.0 - sinlat) / (1.0 + sinlat))
    return float(r * np.cos(rlon)), float(r * np.sin(rlon))


def _ps_llfxy(
    x: np.ndarray, y: np.ndarray, d60: float, dgrw: float, nhem: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Pole-relative PS grid units → geographic ``(lat, lon)`` (librmn ``llfxy``)."""
    x_a = np.asarray(x, dtype=np.float64)
    y_a = np.asarray(y, dtype=np.float64)
    re = _PS_SCALE_60 * _PS_EARTH_RADIUS / float(d60)
    re2 = re * re
    lat = np.full(x_a.shape, 90.0, dtype=np.float64)
    lon = np.zeros(x_a.shape, dtype=np.float64)
    mask = (x_a != 0.0) | (y_a != 0.0)
    lon_m = np.arctan2(y_a, x_a) * _RAD2DEG - float(dgrw)
    lon_m = np.where(lon_m > 180.0, lon_m - 360.0, lon_m)
    lon_m = np.where(lon_m < -180.0, lon_m + 360.0, lon_m)
    r2 = x_a * x_a + y_a * y_a
    lat_m = np.arcsin(np.clip((re2 - r2) / (re2 + r2), -1.0, 1.0)) * _RAD2DEG
    lat = np.where(mask, lat_m, lat)
    lon = np.where(mask, lon_m, lon)
    if int(nhem) == 2:
        lat = -lat
        lon = -lon
    return lat, wrap_longitude(lon)


def latlon_from_ps(
    grtyp: str, ni: int, nj: int, ig1: int, ig2: int, ig3: int, ig4: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Polar stereographic grid → 2D (lat, lon) shaped (nj, ni)."""
    g = str(grtyp).strip().upper()
    pi, pj, d60, dgrw = decode_ps_ig_params(g, ig1, ig2, ig3, ig4)
    if d60 == 0.0:
        d60 = 5000.0
    ii = np.arange(1, ni + 1, dtype=np.float64)
    jj = np.arange(1, nj + 1, dtype=np.float64)
    i2d, j2d = np.meshgrid(ii, jj, indexing="xy")
    x = i2d - float(pi)
    y = j2d - float(pj)
    nhem = 1 if g == "N" else 2
    return _ps_llfxy(x, y, d60, dgrw, nhem)

def ps_ll_to_xy(
    lat: np.ndarray,
    lon: np.ndarray,
    *,
    pi: float,
    pj: float,
    d60: float,
    dlon: float,
    grtyp: str = "N",
    earth_radius: float = _PS_EARTH_RADIUS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Geographic → polar-stereo fractional (i, j) in 0-based index space.

    Inverse of ``latlon_from_ps`` / librmn ``xyfll`` (true at 60°).
    ``pi``/``pj`` are 1-based pole indices; ``dlon`` is ``dgrw``.
    """
    del earth_radius  # llfxy/xyfll use fixed R; kept for call-site compat
    g = str(grtyp).strip().upper()
    try:
        from aether import _mojo

        if _mojo.available():
            return _mojo.ps_ll_to_xy(
                lat, lon, pi=pi, pj=pj, d60=d60, dlon=dlon, grtyp=g
            )
    except Exception:
        pass

    nhem = 1 if g == "N" else 2
    lat_a = np.asarray(lat, dtype=np.float64)
    lon_a = wrap_longitude(np.asarray(lon, dtype=np.float64))
    # Vectorized xyfll
    re = _PS_SCALE_60 * _PS_EARTH_RADIUS / float(d60)
    glon = lon_a.copy()
    glat = lat_a.copy()
    if nhem == 2:
        glon = -glon
        glat = -glat
    rlon = (glon + float(dlon)) * _DEG2RAD
    rlat = glat * _DEG2RAD
    sinlat = np.sin(rlat)
    # The opposite pole projects to infinity; keep it out of bounds, not NaN.
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(sinlat <= -1.0, np.inf, (1.0 - sinlat) / (1.0 + sinlat))
    r = re * np.sqrt(np.clip(ratio, 0.0, None))
    x = r * np.cos(rlon)
    y = r * np.sin(rlon)
    # 1-based i,j then 0-based fractional indices
    fx = x + float(pi) - 1.0
    fy = y + float(pj) - 1.0
    return fx, fy


def ps_xy_to_ll(
    x: np.ndarray,
    y: np.ndarray,
    *,
    pi: float,
    pj: float,
    d60: float,
    dlon: float,
    grtyp: str = "N",
    earth_radius: float = _PS_EARTH_RADIUS,
) -> Tuple[np.ndarray, np.ndarray]:
    """0-based polar-stereo indices → geographic ``(lon, lat)`` degrees."""
    del earth_radius
    g = str(grtyp).strip().upper()
    nhem = 1 if g == "N" else 2
    x_a = np.asarray(x, dtype=np.float64)
    y_a = np.asarray(y, dtype=np.float64)
    xr = x_a + 1.0 - float(pi)
    yr = y_a + 1.0 - float(pj)
    lat, lon = _ps_llfxy(xr, yr, d60, dlon, nhem)
    return wrap_longitude(lon), lat


def latlon_from_gaussian(ni: int, nj: int) -> Tuple[np.ndarray, np.ndarray]:
    from numpy.polynomial.legendre import leggauss

    if ni < 1 or nj < 1:
        raise ValueError(f"Gaussian grid needs positive ni/nj; got ni={ni}, nj={nj}")
    mu, _w = leggauss(int(nj))
    lat1d = np.degrees(np.arcsin(mu))
    lon1d = wrap_longitude(np.arange(int(ni), dtype=np.float64) * (360.0 / float(ni)))
    lon2d, lat2d = np.meshgrid(lon1d, lat1d, indexing="xy")
    return lat2d, lon2d


# --- T-grid (oblique stereographic; port of georef ez8_vtxyfll / ez8_vtllfxy) ---
# Integer metres — matches georef T-grid constants; do not merge with _PS_*.
_T_EARTH_RADIUS = 6_371_000.0


def t_ll_to_xy(
    lat: np.ndarray,
    lon: np.ndarray,
    *,
    clat: float,
    clon: float,
    d60: float,
    ni: int,
    nj: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Geographic → T-grid (i, j) indices (1-based Fortran style, float)."""
    try:
        from aether import _mojo

        if _mojo.available():
            return _mojo.t_ll_to_xy(
                lat, lon, clat=clat, clon=clon, d60=d60, ni=ni, nj=nj
            )
    except Exception:
        pass

    lat_a = np.asarray(lat, dtype=np.float64)
    lon_a = np.asarray(lon, dtype=np.float64)
    sinclat = np.sin(clat * _DEG2RAD)
    cosclat = np.cos(clat * _DEG2RAD)
    offsetx = (-ni - 1) * 0.5
    offsety = (-nj - 1) * 0.5
    dlon = (lon_a - clon) * _DEG2RAD
    slat = np.sin(lat_a * _DEG2RAD)
    clat_p = np.cos(lat_a * _DEG2RAD)
    k = 2.0 / (1.0 + sinclat * slat + cosclat * clat_p * np.cos(dlon))
    x = _T_EARTH_RADIUS * k * clat_p * np.sin(dlon)
    y = _T_EARTH_RADIUS * k * (cosclat * slat - sinclat * clat_p * np.cos(dlon))
    return x / d60 - offsetx, y / d60 - offsety


def t_xy_to_ll(
    x: np.ndarray,
    y: np.ndarray,
    *,
    clat: float,
    clon: float,
    d60: float,
    ni: int,
    nj: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """T-grid (i, j) → geographic lat, lon (degrees)."""
    x_a = np.asarray(x, dtype=np.float64)
    y_a = np.asarray(y, dtype=np.float64)
    sinclat = np.sin(clat * _DEG2RAD)
    cosclat = np.cos(clat * _DEG2RAD)
    offsetx = (-ni - 1) * 0.5
    offsety = (-nj - 1) * 0.5
    xm = (x_a + offsetx) * d60
    ym = (y_a + offsety) * d60
    rho = np.sqrt(xm * xm + ym * ym)
    lat = np.empty_like(xm)
    lon = np.empty_like(xm)
    zero = rho == 0.0
    lat[zero] = clat
    lon[zero] = clon
    nz = ~zero
    c = 2.0 * np.arctan(rho[nz] / (2.0 * _T_EARTH_RADIUS))
    sc, cc = np.sin(c), np.cos(c)
    temp = cc * sinclat + (ym[nz] * sc * cosclat) / rho[nz]
    lat[nz] = np.degrees(np.arcsin(np.clip(temp, -1.0, 1.0)))
    a = xm[nz] * sc
    b = rho[nz] * cosclat * cc - ym[nz] * sinclat * sc
    lon[nz] = clon + np.degrees(np.arctan2(a, b))
    return lat, wrap_longitude(lon)


def latlon_from_t(
    ni: int,
    nj: int,
    *,
    clat: float,
    clon: float,
    d60: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build T-grid geographic meshes shaped (nj, ni)."""
    ii = np.arange(1, ni + 1, dtype=np.float64)
    jj = np.arange(1, nj + 1, dtype=np.float64)
    x2d, y2d = np.meshgrid(ii, jj, indexing="xy")
    return t_xy_to_ll(x2d, y2d, clat=clat, clon=clon, d60=d60, ni=ni, nj=nj)


# --- Lambert conformal `!` (port of georef ez8_lamb*99; igaxg95 via gribtable) ---
# WGS84/GRIB-style sphere used by georef Lambert; intentionally ≠ PS/T radii.
_LAMBERT_R = 6_370_997.0


def _lambert_cone(latin1: float, latin2: float) -> Tuple[float, float, float]:
    """Return (n, F, rho0) helpers for standard parallels (degrees)."""
    pisur4 = np.pi / 4.0
    rphi1 = latin1 * _DEG2RAD
    rphi2 = latin2 * _DEG2RAD
    if abs(rphi1 - rphi2) < 1e-14:
        n = float(np.sin(rphi1))
    else:
        n = float(
            np.log(np.cos(rphi1) / np.cos(rphi2))
            / np.log(np.tan(pisur4 + 0.5 * rphi2) / np.tan(pisur4 + 0.5 * rphi1))
        )
    rtan = np.tan(pisur4 + 0.5 * rphi1)
    f = float((np.cos(rphi1) * (rtan**n)) / n)
    return n, f, float(_LAMBERT_R * f)


def lambert_ll_to_xy_m(
    lat: np.ndarray,
    lon: np.ndarray,
    *,
    latin1: float,
    latin2: float,
    yaxislat: float,
    yaxislon: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Geographic → Lambert conformal metres (false origin at yaxislat/yaxislon)."""
    try:
        from aether import _mojo

        if _mojo.available():
            return _mojo.lambert_ll_to_xy_m(
                lat,
                lon,
                latin1=latin1,
                latin2=latin2,
                yaxislat=yaxislat,
                yaxislon=yaxislon,
            )
    except Exception:
        pass

    n, f, _ = _lambert_cone(latin1, latin2)
    pisur4 = np.pi / 4.0
    lat_a = np.clip(np.asarray(lat, dtype=np.float64), -89.95, 89.95)
    lon_a = np.asarray(lon, dtype=np.float64)
    rho0 = _LAMBERT_R * f / (np.tan(pisur4 + yaxislat * _DEG2RAD * 0.5) ** n)
    rho = _LAMBERT_R * f / (np.tan(pisur4 + lat_a * _DEG2RAD * 0.5) ** n)
    dlon = lon_a - yaxislon
    dlon = np.where(dlon < -180.0, dlon + 360.0, dlon)
    dlon = np.where(dlon > 180.0, dlon - 360.0, dlon)
    theta = n * dlon * _DEG2RAD
    x = rho * np.sin(theta)
    y = rho0 - rho * np.cos(theta)
    return x, y


def lambert_xy_m_to_ll(
    x: np.ndarray,
    y: np.ndarray,
    *,
    latin1: float,
    latin2: float,
    yaxislat: float,
    yaxislon: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Lambert conformal metres → geographic lat, lon."""
    try:
        from aether import _mojo

        if _mojo.available():
            return _mojo.lambert_xy_m_to_ll(
                x,
                y,
                latin1=latin1,
                latin2=latin2,
                yaxislat=yaxislat,
                yaxislon=yaxislon,
            )
    except Exception:
        pass

    n, f, _ = _lambert_cone(latin1, latin2)
    pisur4 = np.pi / 4.0
    x_a = np.asarray(x, dtype=np.float64)
    y_a = np.asarray(y, dtype=np.float64)
    rho0 = _LAMBERT_R * f / (np.tan(pisur4 + yaxislat * _DEG2RAD * 0.5) ** n)
    rho = np.sign(n) * np.sqrt(x_a * x_a + (rho0 - y_a) ** 2)
    theta = np.arctan2(x_a, rho0 - y_a)
    lat = (2.0 * np.arctan(((_LAMBERT_R * f) / rho) ** (1.0 / n)) - 0.5 * np.pi) * _RAD2DEG
    lon = wrap_longitude(theta / (n * _DEG2RAD) + yaxislon)
    return lat, lon


def latlon_from_lambert(
    ni: int,
    nj: int,
    *,
    latin1: float,
    latin2: float,
    yaxislon: float,
    xlat11: float,
    xlon11: float,
    dx_km: float,
    dy_km: float,
    yaxislat: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build ``!`` Lambert mesh: point (1,1) at (xlat11,xlon11), spacing dx/dy km.

    ``yaxislat`` defaults to ``xlat11`` (georef uses mid of SW/NE corners when known).
    """
    ya = xlat11 if yaxislat is None else float(yaxislat)
    dx = dx_km * 1000.0
    dy = dy_km * 1000.0
    x11, y11 = lambert_ll_to_xy_m(
        np.array([xlat11]),
        np.array([xlon11]),
        latin1=latin1,
        latin2=latin2,
        yaxislat=ya,
        yaxislon=yaxislon,
    )
    ii = np.arange(ni, dtype=np.float64)
    jj = np.arange(nj, dtype=np.float64)
    i2d, j2d = np.meshgrid(ii, jj, indexing="xy")
    xm = x11[0] + dx * i2d
    ym = y11[0] + dy * j2d
    return lambert_xy_m_to_ll(
        xm, ym, latin1=latin1, latin2=latin2, yaxislat=ya, yaxislon=yaxislon
    )
