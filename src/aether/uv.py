"""UV / wind rotation — georef InterpUV + weightindex cosa/sina.

Weightindex (``IR_WEIGHTINDEX``)::

    u' = cosa * u - sina * v
    v' = sina * u + cosa * v

InterpUV::

    remap UU, VV → UV2WD(src grid at dest lon/lat) → WD2UV(dst grid)

``UV2WD`` / ``WD2UV`` for L/A/B/G follow librmn ``ez_llwfgdw`` / ``ez_gdwfllw``.
Rotated E (and Z/#/Y with E poles) use ``egrid_rot_matrix`` + local EN↔XYZ.
N/S polar stereo use ``ps_dlon`` (librmn ``xg4`` / dgrw).
O/X use mesh-local ``di3d``/``dj3d`` (cstintrp ``get_delta_xyz``).
M is treated as geographic EN (georef / cstintrp).
Yin-Yang U ``uv2wd`` / ``wd2uv`` split stacked panels and run the E path;
U→non-U remap uses panel SpMV + MaskYY merge of speed/direction (InterpYYUV).
Non-U→U remap runs full InterpUV onto each dest panel then concatenates
(georef ``yyin==0 && yyout==1``) — never SpMV the stacked U as one mesh.
``grid_uv_to_en`` is georef ``UV2UV`` / ezscint ``gdlluvfuv`` (geographic
east/north, not meteorological WD).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Union

import numpy as np

from aether.constants import DEG2RAD, RAD2DEG
from aether.errors import MethodError
from aether.rpn_grids import (
    egrid_rot_matrix,
    geographic_to_rotated_egrid,
    wrap_longitude,
)

if TYPE_CHECKING:
    from aether.grid import Grid
    from aether.weights import Weights

_DEG2RAD = DEG2RAD
_RAD2DEG = RAD2DEG
_LABG = frozenset({"L", "A", "B", "G"})
_OX = frozenset({"O", "X"})
_UNSUPPORTED = frozenset({"T", "!", "Q", "W", "R"})
_Pole = tuple[float, float, float, float]


def rotate_uv(
    uu: np.ndarray,
    vv: np.ndarray,
    cosa: np.ndarray,
    sina: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Georef weightindex UV rotation (per-destination angles)."""
    u = np.asarray(uu, dtype=np.float64)
    v = np.asarray(vv, dtype=np.float64)
    c = np.asarray(cosa, dtype=np.float64).reshape(-1)
    s = np.asarray(sina, dtype=np.float64).reshape(-1)
    shape = u.shape
    uf = u.reshape(-1)
    vf = v.reshape(-1)
    if c.size != uf.size or s.size != uf.size:
        raise MethodError(
            f"cosa/sina size {c.size} must match flattened UV size {uf.size}",
            method="uv_weightindex",
        )
    u_out = c * uf - s * vf
    v_out = s * uf + c * vf
    return u_out.reshape(shape), v_out.reshape(shape)


def angles_from_ang_deg(ang_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coupling reindexer convention: ``a = -ANG * π/180``."""
    a = -np.asarray(ang_deg, dtype=np.float64) * _DEG2RAD
    return np.cos(a), np.sin(a)


def compute_weightindex_angles(
    grid_in: Grid,
    grid_out: Grid,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-destination ``(cosa, sina)`` matching ``rotate_uv``.

    Evaluates ``uv2wd(grid_in) -> wd2uv(grid_out)`` on unit basis vectors
    ``(1, 0)`` and ``(0, 1)`` at destination lon/lat coordinates. Raises
    :class:`MethodError` if the transform is not a proper rotation (e.g.
    polar-stereo hemisphere reflection).
    """
    ones = np.ones(grid_out.shape, dtype=np.float64)
    zeros = np.zeros(grid_out.shape, dtype=np.float64)
    spd0, wd0 = uv2wd(grid_in, ones, zeros, grid_out.lat, grid_out.lon)
    u0, v0 = wd2uv(grid_out, spd0, wd0, grid_out.lat, grid_out.lon)
    spd1, wd1 = uv2wd(grid_in, zeros, ones, grid_out.lat, grid_out.lon)
    u1, v1 = wd2uv(grid_out, spd1, wd1, grid_out.lat, grid_out.lon)
    # rotate_uv does: u' = cosa*u - sina*v, v' = sina*u + cosa*v.
    # For a proper rotation: det = u0*v1 - u1*v0 = +1, u0 == v1, v0 == -u1.
    det = u0 * v1 - u1 * v0
    finite = np.isfinite(det)
    if np.any(finite) and bool(np.any(det[finite] < 0.0)):
        raise MethodError(
            "weightindex cosa/sina unsupported for reflection transform "
            f"({grid_in.grtyp} -> {grid_out.grtyp}); use mode='interpuv'",
            method="uv_weightindex",
        )
    cosa = np.asarray(u0, dtype=np.float64).reshape(-1)
    sina = np.asarray(v0, dtype=np.float64).reshape(-1)
    return cosa, sina


def _mod360(x: np.ndarray) -> np.ndarray:
    return np.mod(np.mod(x, 360.0) + 360.0, 360.0)


def _labg_uv2wd(uu: np.ndarray, vv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """librmn ``ez_llwfgdw`` for A/B/G/L."""
    uu = np.asarray(uu, dtype=np.float64)
    vv = np.asarray(vv, dtype=np.float64)
    spd = np.hypot(uu, vv)
    dir0 = np.zeros_like(spd)
    zero = spd == 0.0
    uu0 = uu == 0.0
    pos_v = vv >= 0.0
    dir0 = np.where(zero, 0.0, dir0)
    dir0 = np.where(~zero & uu0 & pos_v, 180.0, dir0)
    dir0 = np.where(~zero & uu0 & ~pos_v, 0.0, dir0)
    dir0 = np.where(~zero & ~uu0, 270.0 - _RAD2DEG * np.arctan2(vv, uu), dir0)
    return spd, _mod360(dir0)


def _labg_wd2uv(spd: np.ndarray, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """librmn ``ez_gdwfllw`` for A/B/G/L."""
    spd = np.asarray(spd, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)
    psi = (270.0 - direction) * _DEG2RAD
    return np.cos(psi) * spd, np.sin(psi) * spd


def _ps_dgrw(grid: Grid) -> float:
    if "ps_dlon" in grid.attrs:
        return float(grid.attrs["ps_dlon"])
    raise MethodError(
        "N/S UV needs attrs ps_dlon (dgrw / xg4)",
        method="uv_interpuv",
        grtyp=str(grid.grtyp),
    )


def _n_uv2wd(uu: np.ndarray, vv: np.ndarray, lon: np.ndarray, dgrw: float) -> tuple[np.ndarray, np.ndarray]:
    """librmn ``ez_llwfgdw`` for grtyp N."""
    uu = np.asarray(uu, dtype=np.float64)
    vv = np.asarray(vv, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    spd = np.hypot(uu, vv)
    dir0 = np.zeros_like(spd)
    zero = spd == 0.0
    uu0 = uu == 0.0
    pos_v = vv >= 0.0
    dir0 = np.where(zero, 0.0, dir0)
    dir0 = np.where(~zero & uu0 & pos_v, lon + dgrw - 90.0, dir0)
    dir0 = np.where(~zero & uu0 & ~pos_v, lon + dgrw + 90.0, dir0)
    dir0 = np.where(~zero & ~uu0, lon + dgrw - _RAD2DEG * np.arctan2(vv, uu), dir0)
    return spd, _mod360(dir0)


def _n_wd2uv(spd: np.ndarray, direction: np.ndarray, lon: np.ndarray, dgrw: float) -> tuple[np.ndarray, np.ndarray]:
    """librmn ``ez_gdwfllw`` for grtyp N."""
    spd = np.asarray(spd, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    psi = (lon + dgrw - direction) * _DEG2RAD
    return np.cos(psi) * spd, np.sin(psi) * spd


def _s_uv2wd(uu: np.ndarray, vv: np.ndarray, lon: np.ndarray, dgrw: float) -> tuple[np.ndarray, np.ndarray]:
    """librmn ``ez_llwfgdw`` for grtyp S."""
    uu = np.asarray(uu, dtype=np.float64)
    vv = np.asarray(vv, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    spd = np.hypot(uu, vv)
    dir0 = np.zeros_like(spd)
    zero = spd == 0.0
    uu0 = uu == 0.0
    pos_v = vv >= 0.0
    dir0 = np.where(zero, 0.0, dir0)
    dir0 = np.where(~zero & uu0 & pos_v, 90.0 - lon + dgrw, dir0)
    dir0 = np.where(~zero & uu0 & ~pos_v, 270.0 - lon + dgrw, dir0)
    dir0 = np.where(
        ~zero & ~uu0,
        180.0 - lon + dgrw - _RAD2DEG * np.arctan2(vv, uu),
        dir0,
    )
    return spd, _mod360(dir0)


def _s_wd2uv(spd: np.ndarray, direction: np.ndarray, lon: np.ndarray, dgrw: float) -> tuple[np.ndarray, np.ndarray]:
    """librmn ``ez_gdwfllw`` for grtyp S."""
    spd = np.asarray(spd, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    psi = (180.0 - lon + dgrw - direction) * _DEG2RAD
    return np.cos(psi) * spd, np.sin(psi) * spd


def _uv_to_xyz(uu: np.ndarray, vv: np.ndarray, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Local east/north wind → ECEF-like XYZ (ez8_uvacart / GDI basis)."""
    lon_r = np.asarray(lon, dtype=np.float64) * _DEG2RAD
    lat_r = np.asarray(lat, dtype=np.float64) * _DEG2RAD
    slat, clat = np.sin(lat_r), np.cos(lat_r)
    slon, clon = np.sin(lon_r), np.cos(lon_r)
    u_b = np.stack((-slon, clon, np.zeros_like(slon)), axis=-1)
    v_b = np.stack((-slat * clon, -slat * slon, clat), axis=-1)
    uu = np.asarray(uu, dtype=np.float64)[..., None]
    vv = np.asarray(vv, dtype=np.float64)[..., None]
    return u_b * uu + v_b * vv


def _xyz_to_uv(xyz: np.ndarray, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lon_r = np.asarray(lon, dtype=np.float64) * _DEG2RAD
    lat_r = np.asarray(lat, dtype=np.float64) * _DEG2RAD
    slat, clat = np.sin(lat_r), np.cos(lat_r)
    slon, clon = np.sin(lon_r), np.cos(lon_r)
    u_b = np.stack((-slon, clon, np.zeros_like(slon)), axis=-1)
    v_b = np.stack((-slat * clon, -slat * slon, clat), axis=-1)
    uu = np.sum(u_b * xyz, axis=-1)
    vv = np.sum(v_b * xyz, axis=-1)
    return uu, vv


def _e_pole(grid: Grid) -> tuple[float, float, float, float]:
    attrs = grid.attrs
    keys = ("xlat1", "xlon1", "xlat2", "xlon2")
    if all(k in attrs for k in keys):
        return tuple(float(attrs[k]) for k in keys)  # type: ignore[return-value]
    pole = attrs.get("panel_pole") or attrs.get("yin_pole")
    if pole is not None and len(pole) == 4:
        return tuple(float(v) for v in pole)  # type: ignore[return-value]
    raise MethodError(
        "E / Z#E / Y UV needs attrs xlat1/xlon1/xlat2/xlon2",
        method="uv_interpuv",
        grtyp=str(grid.grtyp),
    )


def _grtyp(grid: Grid) -> str:
    return str(grid.grtyp).strip().upper()


def _is_e_like(grid: Grid) -> bool:
    g = _grtyp(grid)
    if g == "E":
        return True
    if g in {"Z", "#", "Y"}:
        grref = str(grid.attrs.get("grref", "")).strip().upper()
        if grref == "E":
            return True
        return all(k in grid.attrs for k in ("xlat1", "xlon1", "xlat2", "xlon2")) or (
            grid.attrs.get("panel_pole") is not None and len(grid.attrs.get("panel_pole", ())) == 4
        )
    return False


def _u_split_meta(grid: Grid) -> tuple[int, _Pole, _Pole]:
    """Yin/Yang split and poles; raise if a stacked U cube cannot be split."""
    attrs = grid.attrs
    yin_ny = attrs.get("yin_ny")
    yin_pole = attrs.get("yin_pole")
    yang_pole = attrs.get("yang_pole")
    if yin_ny is None or yin_pole is None or yang_pole is None:
        raise MethodError(
            "UV2WD/WD2UV for grtyp 'U' needs attrs yin_ny, yin_pole, yang_pole",
            method="uv_interpuv",
            grtyp="U",
        )
    yin_ny_i = int(yin_ny)
    if yin_ny_i <= 0 or yin_ny_i >= int(grid.ny):
        raise MethodError(
            f"UV2WD/WD2UV for grtyp 'U' needs 0 < yin_ny < ny; got yin_ny={yin_ny_i} ny={grid.ny}",
            method="uv_interpuv",
            grtyp="U",
        )
    if len(yin_pole) != 4 or len(yang_pole) != 4:
        raise MethodError(
            "UV2WD/WD2UV for grtyp 'U' needs yin_pole and yang_pole of length 4",
            method="uv_interpuv",
            grtyp="U",
        )
    return (
        yin_ny_i,
        (float(yin_pole[0]), float(yin_pole[1]), float(yin_pole[2]), float(yin_pole[3])),
        (
            float(yang_pole[0]),
            float(yang_pole[1]),
            float(yang_pole[2]),
            float(yang_pole[3]),
        ),
    )


def _e_panel(lon: np.ndarray, lat: np.ndarray, pole: _Pole) -> Grid:
    """E grid for one Yin-Yang panel (rotation uses pole attrs only)."""
    from aether.grid import Grid

    xlat1, xlon1, xlat2, xlon2 = pole
    return Grid(
        lon,
        lat,
        grtyp="E",
        attrs={
            "grref": "E",
            "xlat1": xlat1,
            "xlon1": xlon1,
            "xlat2": xlat2,
            "xlon2": xlon2,
            "panel_pole": pole,
        },
    )


def _slice_u(arr: np.ndarray, yin_ny: int) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(arr)
    return a[..., :yin_ny, :], a[..., yin_ny:, :]


def _u_panel_rlat_rlon(
    rlat: np.ndarray | None,
    rlon: np.ndarray | None,
    yin_ny: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    yin_kw: dict[str, np.ndarray] = {}
    yang_kw: dict[str, np.ndarray] = {}
    if rlat is not None:
        rlat_y, rlat_a = _slice_u(rlat, yin_ny)
        yin_kw["rlat"] = rlat_y
        yang_kw["rlat"] = rlat_a
    if rlon is not None:
        rlon_y, rlon_a = _slice_u(rlon, yin_ny)
        yin_kw["rlon"] = rlon_y
        yang_kw["rlon"] = rlon_a
    return yin_kw, yang_kw


def _u_uv2wd(
    grid: Grid,
    uu: np.ndarray,
    vv: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    *,
    rlat: np.ndarray | None = None,
    rlon: np.ndarray | None = None,
    want_speed: bool = True,
) -> Union[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    yin_ny, yin_pole, yang_pole = _u_split_meta(grid)
    lat_y, lat_a = _slice_u(lat, yin_ny)
    lon_y, lon_a = _slice_u(lon, yin_ny)
    uu_y, uu_a = _slice_u(uu, yin_ny)
    vv_y, vv_a = _slice_u(vv, yin_ny)
    yin_kw, yang_kw = _u_panel_rlat_rlon(rlat, rlon, yin_ny)
    g_yin = _e_panel(grid.lon[:yin_ny], grid.lat[:yin_ny], yin_pole)
    g_yang = _e_panel(grid.lon[yin_ny:], grid.lat[yin_ny:], yang_pole)
    if want_speed:
        spd_y, dir_y = uv2wd(g_yin, uu_y, vv_y, lat_y, lon_y, **yin_kw)
        spd_a, dir_a = uv2wd(g_yang, uu_a, vv_a, lat_a, lon_a, **yang_kw)
        return (
            np.concatenate([spd_y, spd_a], axis=-2),
            np.concatenate([dir_y, dir_a], axis=-2),
        )
    dir_y = uv2dir(g_yin, uu_y, vv_y, lat_y, lon_y, **yin_kw)
    dir_a = uv2dir(g_yang, uu_a, vv_a, lat_a, lon_a, **yang_kw)
    return np.concatenate([dir_y, dir_a], axis=-2)


def _u_wd2uv(
    grid: Grid,
    spd: np.ndarray,
    direction: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    *,
    rlat: np.ndarray | None = None,
    rlon: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    yin_ny, yin_pole, yang_pole = _u_split_meta(grid)
    lat_y, lat_a = _slice_u(lat, yin_ny)
    lon_y, lon_a = _slice_u(lon, yin_ny)
    spd_y, spd_a = _slice_u(spd, yin_ny)
    dir_y, dir_a = _slice_u(direction, yin_ny)
    yin_kw, yang_kw = _u_panel_rlat_rlon(rlat, rlon, yin_ny)
    g_yin = _e_panel(grid.lon[:yin_ny], grid.lat[:yin_ny], yin_pole)
    g_yang = _e_panel(grid.lon[yin_ny:], grid.lat[yin_ny:], yang_pole)
    uu_y, vv_y = wd2uv(g_yin, spd_y, dir_y, lat_y, lon_y, **yin_kw)
    uu_a, vv_a = wd2uv(g_yang, spd_a, dir_a, lat_a, lon_a, **yang_kw)
    return (
        np.concatenate([uu_y, uu_a], axis=-2),
        np.concatenate([vv_y, vv_a], axis=-2),
    )


def _as_f64(arr: np.ndarray) -> np.ndarray:
    """C-contiguous float64 view when possible (no copy)."""
    a = np.asarray(arr)
    if a.dtype == np.float64 and a.flags["C_CONTIGUOUS"]:
        return a
    return np.ascontiguousarray(a, dtype=np.float64)


def _lon_for_uv(grid: Grid, lon: np.ndarray) -> np.ndarray:
    """Reuse ``grid.lon`` (already wrapped); otherwise wrap a copy."""
    if lon is grid.lon:
        return lon
    return wrap_longitude(_as_f64(lon))


def _ravel_like(arr: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Broadcast ``arr`` to ``shape`` and return a contiguous 1-D view."""
    a = np.asarray(arr, dtype=np.float64)
    if a.shape == shape:
        if a.flags["C_CONTIGUOUS"]:
            return a.reshape(-1)
        return np.ascontiguousarray(a).reshape(-1)
    return np.ascontiguousarray(np.broadcast_to(a, shape)).reshape(-1)


def _pack_uv2wd(
    spd: np.ndarray,
    direction: np.ndarray,
    shape: tuple[int, ...],
    want_speed: bool,
) -> Union[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    direction = np.asarray(direction, dtype=np.float64).reshape(shape)
    if not want_speed:
        return direction
    return np.asarray(spd, dtype=np.float64).reshape(shape), direction


def _labg_uv2wd_mojo(
    uu: np.ndarray,
    vv: np.ndarray,
    want_speed: bool,
) -> Union[np.ndarray, tuple[np.ndarray, np.ndarray]] | None:
    try:
        from aether import _mojo

        if not (_mojo.available() and hasattr(_mojo, "labg_uv2wd_compact")):
            return None
        spd, direction = _mojo.labg_uv2wd_compact(
            _as_f64(uu).reshape(-1),
            _as_f64(vv).reshape(-1),
            want_speed,
        )
        return _pack_uv2wd(spd, direction, uu.shape, want_speed)
    except Exception:
        return None


def _ns_uv2wd_mojo(
    kind: str,
    uu: np.ndarray,
    vv: np.ndarray,
    lon: np.ndarray,
    dgrw: float,
    want_speed: bool,
) -> Union[np.ndarray, tuple[np.ndarray, np.ndarray]] | None:
    name = "n_uv2wd_compact" if kind == "N" else "s_uv2wd_compact"
    try:
        from aether import _mojo

        if not (_mojo.available() and hasattr(_mojo, name)):
            return None
        fn = getattr(_mojo, name)
        spd, direction = fn(
            _as_f64(uu).reshape(-1),
            _as_f64(vv).reshape(-1),
            _ravel_like(lon, uu.shape),
            float(dgrw),
            want_speed,
        )
        return _pack_uv2wd(spd, direction, uu.shape, want_speed)
    except Exception:
        return None


def _e_uv2wd_mojo(
    uu: np.ndarray,
    vv: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    rlat: np.ndarray,
    rlon: np.ndarray,
    rot: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Fused E UV2WD via ``e_uv2wd_compact`` (on-grid or compact 1-D)."""
    try:
        from aether import _mojo

        if not (_mojo.available() and hasattr(_mojo, "e_uv2wd_compact")):
            return None
        shape = uu.shape
        spd, direction = _mojo.e_uv2wd_compact(
            _as_f64(uu).reshape(-1),
            _as_f64(vv).reshape(-1),
            _ravel_like(lon, shape),
            _ravel_like(lat, shape),
            _ravel_like(rlon, shape),
            _ravel_like(rlat, shape),
            np.ascontiguousarray(rot, dtype=np.float64),
        )
        return (
            np.asarray(spd, dtype=np.float64).reshape(shape),
            np.asarray(direction, dtype=np.float64).reshape(shape),
        )
    except Exception:
        return None


def _e_grid_uv_to_en(
    grid: Grid,
    uu: np.ndarray,
    vv: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    *,
    rlat: np.ndarray | None = None,
    rlon: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """E-like grid UU/VV → geographic east/north (librmn ``ez_llwfgff``)."""
    xlat1, xlon1, xlat2, xlon2 = _e_pole(grid)
    if rlat is None or rlon is None:
        rlat, rlon = geographic_to_rotated_egrid(xlat1, xlon1, xlat2, xlon2, lat, lon)
    else:
        rlat = np.asarray(rlat, dtype=np.float64)
        rlon = np.asarray(rlon, dtype=np.float64)
    xyz_r = _uv_to_xyz(uu, vv, rlon, rlat)
    rot = egrid_rot_matrix(xlat1, xlon1, xlat2, xlon2)
    xyz_g = np.einsum("ij,...j->...i", rot.T, xyz_r)
    return _xyz_to_uv(xyz_g, lon, lat)


def _uv2wd(
    grid: Grid,
    uu: np.ndarray,
    vv: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    *,
    rlat: np.ndarray | None = None,
    rlon: np.ndarray | None = None,
    di: np.ndarray | None = None,
    dj: np.ndarray | None = None,
    want_speed: bool = True,
) -> Union[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    g = _grtyp(grid)
    if g in _UNSUPPORTED:
        raise MethodError(
            f"UV2WD not supported for grtyp {g!r}",
            method="uv_interpuv",
            grtyp=g,
        )
    uu = _as_f64(uu)
    vv = _as_f64(vv)
    needs_ll = g == "U" or g in _OX or g in {"N", "S"} or _is_e_like(grid)
    if needs_ll:
        lat = _as_f64(lat) if lat is not grid.lat else lat
        lon = _lon_for_uv(grid, lon)
    if g == "U":
        return _u_uv2wd(grid, uu, vv, lat, lon, rlat=rlat, rlon=rlon, want_speed=want_speed)
    if g in _OX:
        from aether.uv_ocean import o_uv2wd

        spd, direction = o_uv2wd(grid, uu, vv, lat, lon, di=di, dj=dj)
        return (spd, direction) if want_speed else direction
    if g in {"N", "S"}:
        dgrw = _ps_dgrw(grid)
        mojo = _ns_uv2wd_mojo(g, uu, vv, lon, dgrw, want_speed)
        if mojo is not None:
            return mojo
        spd, direction = _n_uv2wd(uu, vv, lon, dgrw) if g == "N" else _s_uv2wd(uu, vv, lon, dgrw)
        return (spd, direction) if want_speed else direction
    if _is_e_like(grid):
        xlat1, xlon1, xlat2, xlon2 = _e_pole(grid)
        if rlat is None or rlon is None:
            rlat, rlon = geographic_to_rotated_egrid(xlat1, xlon1, xlat2, xlon2, lat, lon)
        else:
            rlat = _as_f64(rlat)
            rlon = _as_f64(rlon)
        rot = egrid_rot_matrix(xlat1, xlon1, xlat2, xlon2)
        mojo_e = _e_uv2wd_mojo(uu, vv, lat, lon, rlat, rlon, rot)
        if mojo_e is not None:
            spd, direction = mojo_e
            return (spd, direction) if want_speed else direction
        uu_g, vv_g = _e_grid_uv_to_en(grid, uu, vv, lat, lon, rlat=rlat, rlon=rlon)
        spd, direction = _labg_uv2wd(uu_g, vv_g)
        return (spd, direction) if want_speed else direction
    if g in _LABG or g in {"Z", "#", "Y", "M"}:
        mojo_l = _labg_uv2wd_mojo(uu, vv, want_speed)
        if mojo_l is not None:
            return mojo_l
        spd, direction = _labg_uv2wd(uu, vv)
        return (spd, direction) if want_speed else direction
    raise MethodError(
        f"UV2WD not supported for grtyp {g!r}",
        method="uv_interpuv",
        grtyp=g,
    )


def uv2wd(
    grid: Grid,
    uu: np.ndarray,
    vv: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    *,
    rlat: np.ndarray | None = None,
    rlon: np.ndarray | None = None,
    di: np.ndarray | None = None,
    dj: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Grid UU/VV → meteorological speed / direction (georef ``UV2WD``).

    Optional ``rlat``/``rlon`` (E-like) or ``di``/``dj`` (O/X) skip warm
    geometry work when callers already hold a full-mesh cache.
    ``grid.lon`` is already wrapped; passing it skips ``wrap_longitude``.
    L/A/B/G ignore ``lat``/``lon``. Direction-only: :func:`uv2dir`.
    """
    out = _uv2wd(grid, uu, vv, lat, lon, rlat=rlat, rlon=rlon, di=di, dj=dj, want_speed=True)
    assert isinstance(out, tuple)
    return out


def uv2dir(
    grid: Grid,
    uu: np.ndarray,
    vv: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    *,
    rlat: np.ndarray | None = None,
    rlon: np.ndarray | None = None,
    di: np.ndarray | None = None,
    dj: np.ndarray | None = None,
) -> np.ndarray:
    """Meteorological wind direction only (same as ``uv2wd(...)[1]``).

    Skips allocating/storing speed on L/A/B/G/N/S Mojo paths.
    """
    out = _uv2wd(grid, uu, vv, lat, lon, rlat=rlat, rlon=rlon, di=di, dj=dj, want_speed=False)
    assert not isinstance(out, tuple)
    return out


def wd2uv(
    grid: Grid,
    spd: np.ndarray,
    direction: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    *,
    rlat: np.ndarray | None = None,
    rlon: np.ndarray | None = None,
    di: np.ndarray | None = None,
    dj: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Meteorological speed / direction → grid UU/VV (georef ``WD2UV``).

    Optional ``rlat``/``rlon`` (E-like) or ``di``/``dj`` (O/X) skip warm
    geometry work when callers already hold a full-mesh cache.
    """
    g = _grtyp(grid)
    if g in _UNSUPPORTED:
        raise MethodError(
            f"WD2UV not supported for grtyp {g!r}",
            method="uv_interpuv",
            grtyp=g,
        )
    spd = np.asarray(spd, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    lon = wrap_longitude(np.asarray(lon, dtype=np.float64))
    if g == "U":
        return _u_wd2uv(grid, spd, direction, lat, lon, rlat=rlat, rlon=rlon)
    if g in _OX:
        from aether.uv_ocean import o_wd2uv

        return o_wd2uv(grid, spd, direction, lat, lon, di=di, dj=dj)
    if g == "N":
        return _n_wd2uv(spd, direction, lon, _ps_dgrw(grid))
    if g == "S":
        return _s_wd2uv(spd, direction, lon, _ps_dgrw(grid))
    if _is_e_like(grid):
        uu_g, vv_g = _labg_wd2uv(spd, direction)
        xlat1, xlon1, xlat2, xlon2 = _e_pole(grid)
        if rlat is None or rlon is None:
            rlat, rlon = geographic_to_rotated_egrid(xlat1, xlon1, xlat2, xlon2, lat, lon)
        else:
            rlat = np.asarray(rlat, dtype=np.float64)
            rlon = np.asarray(rlon, dtype=np.float64)
        xyz_g = _uv_to_xyz(uu_g, vv_g, lon, lat)
        rot = egrid_rot_matrix(xlat1, xlon1, xlat2, xlon2)
        xyz_r = np.einsum("ij,...j->...i", rot, xyz_g)
        return _xyz_to_uv(xyz_r, rlon, rlat)
    if g in _LABG or g in {"Z", "#", "Y", "M"}:
        return _labg_wd2uv(spd, direction)
    raise MethodError(
        f"WD2UV not supported for grtyp {g!r}",
        method="uv_interpuv",
        grtyp=g,
    )


def grid_uv_to_en(
    grid: Grid,
    uu: np.ndarray,
    vv: np.ndarray,
    lat: np.ndarray | None = None,
    lon: np.ndarray | None = None,
    *,
    rlat: np.ndarray | None = None,
    rlon: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Grid UU/VV → geographic east/north (georef ``UV2UV`` / ezscint ``gdlluvfuv``).

    Default ``lat``/``lon`` are ``grid.lat``/``grid.lon``. E-like grids use the
    same 3D rotation as ``uv2wd`` without the meteorological WD conversion.
    """
    g = _grtyp(grid)
    if g == "U" or g in _UNSUPPORTED or g in _OX:
        raise MethodError(
            f"grid_uv_to_en not supported for grtyp {g!r}",
            method="uv_uv2uv",
            grtyp=g,
        )
    uu = np.asarray(uu, dtype=np.float64)
    vv = np.asarray(vv, dtype=np.float64)
    if lat is None:
        lat = grid.lat
    if lon is None:
        lon = grid.lon
    lat = np.asarray(lat, dtype=np.float64)
    lon = wrap_longitude(np.asarray(lon, dtype=np.float64))
    if g == "N":
        spd, direction = _n_uv2wd(uu, vv, lon, _ps_dgrw(grid))
        return _labg_wd2uv(spd, direction)
    if g == "S":
        spd, direction = _s_uv2wd(uu, vv, lon, _ps_dgrw(grid))
        return _labg_wd2uv(spd, direction)
    if _is_e_like(grid):
        return _e_grid_uv_to_en(grid, uu, vv, lat, lon, rlat=rlat, rlon=rlon)
    if g in _LABG or g in {"Z", "#", "Y", "M"}:
        return uu, vv
    raise MethodError(
        f"grid_uv_to_en not supported for grtyp {g!r}",
        method="uv_uv2uv",
        grtyp=g,
    )


def _fin_indices(mask: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.asarray(mask, dtype=bool).ravel())


def _take_fin(arr: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Gather scalars at flat indices ``idx`` (``arr.ravel()[idx]``)."""
    return np.asarray(arr).ravel()[idx]


def _take_fin_vec3(arr: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Gather ``(..., 3)`` XYZ rows (ocean ``di``/``dj``) at spatial ``idx``."""
    return np.asarray(arr).reshape(-1, 3)[np.asarray(idx)]


def _spatial_fin_indices(idx: np.ndarray, n_spatial: int) -> np.ndarray:
    """Map flat indices of ``(..., ny, nx)`` fields onto the dest mesh.

    Lat/lon (and O ``di``/``dj``) are sized ``n_spatial``; UV remaps may carry
    leading time/level dims so ``flatnonzero`` indices must wrap per level.
    """
    if n_spatial <= 0:
        raise MethodError(
            f"invalid dest spatial size {n_spatial}",
            method="uv_interpuv",
        )
    return np.mod(np.asarray(idx, dtype=np.int64), int(n_spatial))


def _broadcast_dst_mask(dst_mask: np.ndarray, shape: tuple[int, ...], n_spatial: int) -> np.ndarray:
    wet = np.asarray(dst_mask, dtype=bool)
    if wet.shape == shape:
        return wet
    if wet.size == n_spatial:
        spatial = shape[-2:] if len(shape) >= 2 else (n_spatial,)
        return np.broadcast_to(wet.reshape(spatial), shape)
    raise MethodError(
        f"dst_mask shape {wet.shape} incompatible with UV field {shape}",
        method="uv_interpuv",
    )


def _compact_interpuv_rotate(
    grid_in: Grid,
    grid_out: Grid,
    uu_r: np.ndarray,
    vv_r: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    *,
    dst_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """UV2WD(src)→WD2UV(dst) on finite (and optionally wet) dest samples.

    Warms full-mesh O ``di``/``dj`` caches once, then gathers compact samples
    with ``flatnonzero`` so warm hours do not re-locate ~15M points.

    ``uu_r``/``vv_r`` may have leading dims ``(..., ny, nx)``; lat/lon stay on
    the 2-D dest mesh and are gathered with spatial-modulo indices.

    Yin-Yang ``U`` panels need a full 2-D spatial layout for panel splits, so
    U src/dest skip the compact gather and rotate on the full mesh (``#37``).
    """
    from aether.uv_profile import uv_stage

    shape = uu_r.shape
    n_spatial = int(grid_out.ny) * int(grid_out.nx)
    if shape[-2:] != grid_out.shape and (len(shape) < 2 or int(np.prod(shape[-2:])) != n_spatial):
        # Allow flat trailing spatial (n_dst,) from weight builders.
        if shape[-1:] != (n_spatial,) and int(np.prod(shape)) % n_spatial != 0:
            raise MethodError(
                f"UV remap shape {shape} incompatible with dest {grid_out.shape}",
                method="uv_interpuv",
            )
    uu_out = np.full(shape, np.nan, dtype=np.float64)
    vv_out = np.full(shape, np.nan, dtype=np.float64)
    fin = np.isfinite(uu_r) & np.isfinite(vv_r)
    if dst_mask is not None:
        fin = fin & _broadcast_dst_mask(dst_mask, shape, n_spatial)
    if not np.any(fin):
        return uu_out, vv_out

    use_u = _grtyp(grid_in) == "U" or _grtyp(grid_out) == "U"
    if use_u:
        # Full-mesh path: _u_uv2wd / _u_wd2uv slice yin_ny on trailing (ny, nx).
        lat2 = np.asarray(lat, dtype=np.float64)
        lon2 = np.asarray(lon, dtype=np.float64)
        if lat2.shape != grid_out.shape:
            lat2 = np.broadcast_to(lat2, grid_out.shape)
        if lon2.shape != grid_out.shape:
            lon2 = np.broadcast_to(lon2, grid_out.shape)
        # Broadcast lat/lon across leading dims when present.
        if uu_r.ndim > 2:
            lead = uu_r.shape[:-2]
            lat_b = np.broadcast_to(lat2, lead + grid_out.shape)
            lon_b = np.broadcast_to(lon2, lead + grid_out.shape)
        else:
            lat_b, lon_b = lat2, lon2
        di_in = dj_in = di_out = dj_out = None
        if _grtyp(grid_in) in _OX:
            from aether.uv_ocean import _dij_at_ll

            di_in, dj_in = _dij_at_ll(grid_in, lat2, lon2)
        if _grtyp(grid_out) in _OX:
            from aether.uv_ocean import _dij_at_ll

            di_out, dj_out = _dij_at_ll(grid_out, lat2, lon2)
        with uv_stage("u_uv2wd"):
            spd, direction = uv2wd(grid_in, uu_r, vv_r, lat_b, lon_b, di=di_in, dj=dj_in)
        with uv_stage("u_wd2uv"):
            u, v = wd2uv(grid_out, spd, direction, lat_b, lon_b, di=di_out, dj=dj_out)
        uu_out = np.where(fin, u, uu_out)
        vv_out = np.where(fin, v, vv_out)
        return uu_out, vv_out

    di_in = dj_in = di_out = dj_out = None
    idx = _fin_indices(fin)
    spatial_idx = _spatial_fin_indices(idx, n_spatial)
    if _grtyp(grid_in) in _OX:
        from aether.uv_ocean import _dij_at_ll

        di_full, dj_full = _dij_at_ll(grid_in, lat, lon)
        di_in, dj_in = _take_fin_vec3(di_full, spatial_idx), _take_fin_vec3(dj_full, spatial_idx)
    if _grtyp(grid_out) in _OX:
        from aether.uv_ocean import _dij_at_ll

        di_full, dj_full = _dij_at_ll(grid_out, lat, lon)
        di_out, dj_out = _take_fin_vec3(di_full, spatial_idx), _take_fin_vec3(dj_full, spatial_idx)

    lat_f = _take_fin(lat, spatial_idx)
    lon_f = _take_fin(lon, spatial_idx)
    with uv_stage("o_uv2wd"):
        spd, direction = uv2wd(
            grid_in,
            _take_fin(uu_r, idx),
            _take_fin(vv_r, idx),
            lat_f,
            lon_f,
            di=di_in,
            dj=dj_in,
        )
    with uv_stage("o_wd2uv"):
        u, v = wd2uv(grid_out, spd, direction, lat_f, lon_f, di=di_out, dj=dj_out)
    uu_out.ravel()[idx] = u
    vv_out.ravel()[idx] = v
    return uu_out, vv_out


def apply_uv_weightindex(
    weights: Weights,
    uu: np.ndarray,
    vv: np.ndarray,
    *,
    extrap_value: float = np.nan,
    out_shape: tuple[int, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """SpMV UU/VV then per-dest cosa/sina rotate."""
    from aether.build import apply_weights

    if weights.cosa is None or weights.sina is None:
        raise MethodError(
            "weightindex UV requires weights.cosa and weights.sina",
            method="uv_weightindex",
        )
    shape = out_shape
    if shape is None:
        shape = (int(weights.n_dst),)
    uu = np.asarray(uu, dtype=np.float64)
    vv = np.asarray(vv, dtype=np.float64)
    if uu.ndim == 2 and vv.ndim == 2:
        remapped = apply_weights(
            np.stack([uu, vv], axis=0),
            weights,
            extrap_value=extrap_value,
            out_shape=shape,
        )
        uu_r, vv_r = remapped[0], remapped[1]
    else:
        uu_r = apply_weights(uu, weights, extrap_value=extrap_value, out_shape=shape)
        vv_r = apply_weights(vv, weights, extrap_value=extrap_value, out_shape=shape)
    # Angles are 2-D dest (or flat n_dst); broadcast over leading UV dims.
    cosa = np.broadcast_to(
        np.asarray(weights.cosa, dtype=np.float64).reshape(shape),
        uu_r.shape,
    )
    sina = np.broadcast_to(
        np.asarray(weights.sina, dtype=np.float64).reshape(shape),
        vv_r.shape,
    )
    return rotate_uv(uu_r, vv_r, cosa, sina)


def apply_uv_interpuv(
    weights: Weights,
    grid_in: Grid,
    grid_out: Grid,
    uu: np.ndarray,
    vv: np.ndarray,
    *,
    extrap_value: float = np.nan,
    dst_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """SpMV UU/VV then UV2WD(src) → WD2UV(dst) at destination lon/lat."""
    from aether.build import apply_weights
    from aether.uv_profile import uv_stage

    shape = grid_out.shape
    uu = np.asarray(uu, dtype=np.float64)
    vv = np.asarray(vv, dtype=np.float64)
    with uv_stage("spmv_uv"):
        if uu.ndim == 2 and vv.ndim == 2:
            remapped = apply_weights(
                np.stack([uu, vv], axis=0),
                weights,
                extrap_value=extrap_value,
                out_shape=shape,
            )
            uu_r, vv_r = remapped[0], remapped[1]
        else:
            uu_r = apply_weights(uu, weights, extrap_value=extrap_value, out_shape=shape)
            vv_r = apply_weights(vv, weights, extrap_value=extrap_value, out_shape=shape)
    lat = np.asarray(grid_out.lat, dtype=np.float64)
    lon = np.asarray(grid_out.lon, dtype=np.float64)
    return _compact_interpuv_rotate(grid_in, grid_out, uu_r, vv_r, lat, lon, dst_mask=dst_mask)


@dataclass
class ToUUvCache:
    """Cached src→yin / src→yang remappers for :func:`apply_uv_interpuv_to_u`."""

    method: str = ""
    yin: Any = None
    yang: Any = None
    w_yin: Weights | None = None
    w_yang: Weights | None = None
    yin_ny: int = 0

    def ready(self, method: str) -> bool:
        return (
            self.yin is not None
            and self.yang is not None
            and self.w_yin is not None
            and self.w_yang is not None
            and self.yin_ny > 0
            and str(self.method) == str(method)
        )


def apply_uv_interpuv_to_u(
    grid_in: Grid,
    grid_out: Grid,
    uu: np.ndarray,
    vv: np.ndarray,
    *,
    method: str = "bilinear",
    extrap_value: float = np.nan,
    dst_mask: np.ndarray | None = None,
    cache: ToUUvCache | None = None,
    extrap: str = "undef",
) -> tuple[np.ndarray, np.ndarray]:
    """Non-U → U UV remap (georef ``InterpYYUV`` when ``yyin==0 && yyout==1``).

    Runs full InterpUV (SpMV + UV2WD(src) + WD2UV(panel)) onto each Yin/Yang
    dest panel, then concatenates. Stacked-U SpMV bridges the yin|yang seam and
    applies the wrong dest rotation frame — do not use :func:`apply_uv_interpuv`
    on the joined U mesh for this path (``#37`` IHG Z→U).
    """
    from aether.build import build_weights
    from aether.grids.u import y_panel_from_u
    from aether.methods import normalize_extrap, normalize_method
    from aether.uv_profile import uv_stage

    if _grtyp(grid_out) != "U":
        raise MethodError(
            f"apply_uv_interpuv_to_u requires dest grtyp 'U'; got {grid_out.grtyp!r}",
            method="uv_interpuv_to_u",
            grtyp=str(grid_out.grtyp),
        )
    if _grtyp(grid_in) == "U":
        raise MethodError(
            "apply_uv_interpuv_to_u is for non-U sources; use apply_uv_interpuv_yy",
            method="uv_interpuv_to_u",
            grtyp="U",
        )

    uu = np.asarray(uu, dtype=np.float64)
    vv = np.asarray(vv, dtype=np.float64)
    method_key = str(method)
    meth = normalize_method(method_key)
    ex = normalize_extrap(extrap)

    if cache is not None and cache.ready(method_key):
        yin = cache.yin
        yang = cache.yang
        w_yin = cache.w_yin
        w_yang = cache.w_yang
        yin_ny = int(cache.yin_ny)
    else:
        yin_ny, yin_pole, yang_pole = _u_split_meta(grid_out)
        yin = y_panel_from_u(
            grid_out.lon[:yin_ny, :],
            grid_out.lat[:yin_ny, :],
            grid_out.attrs,
            yin_pole,
        )
        yang = y_panel_from_u(
            grid_out.lon[yin_ny:, :],
            grid_out.lat[yin_ny:, :],
            grid_out.attrs,
            yang_pole,
        )
        with uv_stage("to_u_build"):
            w_yin = build_weights(grid_in, yin, meth, extrap=ex, extrap_value=extrap_value)
            w_yang = build_weights(grid_in, yang, meth, extrap=ex, extrap_value=extrap_value)
        if cache is not None:
            cache.method = method_key
            cache.yin = yin
            cache.yang = yang
            cache.w_yin = w_yin
            cache.w_yang = w_yang
            cache.yin_ny = yin_ny

    dst_yin = dst_yang = None
    if dst_mask is not None:
        wet = np.asarray(dst_mask, dtype=bool)
        if wet.shape == grid_out.shape:
            dst_yin = wet[:yin_ny, :]
            dst_yang = wet[yin_ny:, :]
        elif wet.size == int(grid_out.size):
            wet2 = wet.reshape(grid_out.shape)
            dst_yin = wet2[:yin_ny, :]
            dst_yang = wet2[yin_ny:, :]
        else:
            raise MethodError(
                f"dst_mask shape {wet.shape} incompatible with U dest {grid_out.shape}",
                method="uv_interpuv_to_u",
            )

    with uv_stage("to_u_yin"):
        uu_y, vv_y = apply_uv_interpuv(w_yin, grid_in, yin, uu, vv, extrap_value=extrap_value, dst_mask=dst_yin)
    with uv_stage("to_u_yang"):
        uu_a, vv_a = apply_uv_interpuv(w_yang, grid_in, yang, uu, vv, extrap_value=extrap_value, dst_mask=dst_yang)
    return (
        np.concatenate([uu_y, uu_a], axis=-2),
        np.concatenate([vv_y, vv_a], axis=-2),
    )


@dataclass
class YyUvCache:
    """Cached yin/yang panel remappers for :func:`apply_uv_interpuv_yy`."""

    method: str = ""
    yin: Any = None
    yang: Any = None
    mask_yin: np.ndarray | None = None
    mask_yang: np.ndarray | None = None
    rg_yin: Any = None
    rg_yang: Any = None
    yin_ny: int = 0
    yang_owned: np.ndarray | None = None
    # Warm dest geometry for panel E UV2WD (full dest mesh).
    yin_rlat: np.ndarray | None = None
    yin_rlon: np.ndarray | None = None
    yang_rlat: np.ndarray | None = None
    yang_rlon: np.ndarray | None = None

    def ready(self, method: str) -> bool:
        """True when warm path can reuse panel remappers (empty footprint → ``rg_*`` may be None)."""
        if (
            self.yin is None
            or self.yang is None
            or self.mask_yin is None
            or self.mask_yang is None
            or self.yang_owned is None
            or str(self.method) != str(method)
        ):
            return False
        if np.any(self.mask_yin) and self.rg_yin is None:
            return False
        if np.any(self.mask_yang) and self.rg_yang is None:
            return False
        return True


def _yy_panel_rlat_rlon(
    panel: Any,
    lat: np.ndarray,
    lon: np.ndarray,
    cache: YyUvCache | None,
    which: str,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Full-mesh rotated E axes for a YY panel; cache on ``YyUvCache``."""
    if not _is_e_like(panel):
        return None, None
    attr_lat = f"{which}_rlat"
    attr_lon = f"{which}_rlon"
    if cache is not None:
        rlat = getattr(cache, attr_lat, None)
        rlon = getattr(cache, attr_lon, None)
        if rlat is not None and rlon is not None and rlat.shape == lat.shape and rlon.shape == lon.shape:
            return rlat, rlon
    xlat1, xlon1, xlat2, xlon2 = _e_pole(panel)
    rlat, rlon = geographic_to_rotated_egrid(xlat1, xlon1, xlat2, xlon2, lat, lon)
    if cache is not None:
        setattr(cache, attr_lat, rlat)
        setattr(cache, attr_lon, rlon)
    return rlat, rlon


def _yy_yang_owned(
    yin: Any,
    yang: Any,
    grid_out: Grid,
    lon: np.ndarray,
    lat: np.ndarray,
) -> np.ndarray:
    """Geometry-only yang-owned mask (MaskYY when possible, else closer panel)."""
    from scipy.spatial import cKDTree

    from aether.grids._common import kd_workers
    from aether.grids.yymask import maskyy_can_apply, maskyy_ownership

    if maskyy_can_apply(yin):
        return maskyy_ownership(grid_out, yin)
    yin_pts = np.column_stack([yin.lon.ravel(), yin.lat.ravel()])
    yang_pts = np.column_stack([yang.lon.ravel(), yang.lat.ravel()])
    tree_y = cKDTree(yin_pts)
    tree_a = cKDTree(yang_pts)
    q = np.column_stack([lon.ravel(), lat.ravel()])
    nw = kd_workers()
    dy, _ = tree_y.query(q, k=1, workers=nw)
    da, _ = tree_a.query(q, k=1, workers=nw)
    return (da < dy).reshape(grid_out.shape)


def apply_uv_interpuv_yy(
    grid_in: Grid,
    grid_out: Grid,
    uu: np.ndarray,
    vv: np.ndarray,
    *,
    method: str = "bilinear",
    extrap_value: float = np.nan,
    cache: YyUvCache | None = None,
    nsprd: int = 0,
    src_mask: np.ndarray | None = None,
    dst_mask: np.ndarray | None = None,
    nearest: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Yin-Yang → single-grid UV (georef ``InterpYYUV`` U→L style).

    Remap each panel's UU/VV, UV2WD per panel, MaskYY-merge speed/direction,
    then WD2UV on the destination.

    Pass a :class:`YyUvCache` to reuse yin/yang panel remappers across calls
    (same ``grid_in`` / ``grid_out`` / ``method``). Cold path builds two
    remappers (UU and VV share them); warm path is SpMV + rotate only.

    ``nsprd`` / ``src_mask`` run per Yin/Yang panel before SpMV (ops
    ``mapospread_direct`` on each U subgrid). ``src_mask`` is wet=True,
    stacked U shape; if omitted with ``nsprd>0``, finite UU/VV mark wet.
    ``dst_mask`` (wet=True) restricts UV2WD/WD2UV to ocean samples.
    """
    from aether.grids.u import (
        build_panel_masked_regridder,
        panel_footprint_mask,
        regrid_panel_to_masked_dst,
        y_panel_from_u,
    )
    from aether.masks import spread_stacked_u
    from aether.uv_profile import uv_stage

    uu = np.asarray(uu, dtype=np.float64)
    vv = np.asarray(vv, dtype=np.float64)
    method_key = str(method)
    yin_ny = int(grid_in.attrs["yin_ny"])
    nsprd_n = max(0, int(nsprd))
    wet = None
    if src_mask is not None:
        wet = np.asarray(src_mask, dtype=np.bool_)
        if wet.shape != uu.shape[-2:] and wet.size == int(np.prod(uu.shape[-2:])):
            wet = wet.reshape(uu.shape[-2:])
        elif wet.size == uu.size and wet.shape != uu.shape:
            wet = wet.reshape(uu.shape)
    with uv_stage("nsprd"):
        if nsprd_n > 0:
            if wet is None:
                wet = np.isfinite(uu) & np.isfinite(vv)
            uu, wet_u = spread_stacked_u(uu, wet, nsprd_n, yin_ny, nearest=nearest)
            vv, wet_v = spread_stacked_u(vv, wet, nsprd_n, yin_ny, nearest=nearest)
            wet = wet_u & wet_v
        if wet is not None:
            land = ~wet
            uu = np.array(uu, copy=True)
            vv = np.array(vv, copy=True)
            uu[land] = np.nan
            vv[land] = np.nan

    if cache is not None and cache.ready(method_key):
        yin = cache.yin
        yang = cache.yang
        mask_yin = cache.mask_yin
        mask_yang = cache.mask_yang
        rg_yin = cache.rg_yin
        rg_yang = cache.rg_yang
        yin_ny = int(cache.yin_ny)
        yang_owned = cache.yang_owned
    else:
        yin_ny = int(grid_in.attrs["yin_ny"])
        yin_pole = grid_in.attrs.get("yin_pole")
        yang_pole = grid_in.attrs.get("yang_pole")
        yin = y_panel_from_u(
            grid_in.lon[:yin_ny, :],
            grid_in.lat[:yin_ny, :],
            grid_in.attrs,
            yin_pole,
        )
        yang = y_panel_from_u(
            grid_in.lon[yin_ny:, :],
            grid_in.lat[yin_ny:, :],
            grid_in.attrs,
            yang_pole,
        )
        mask_yin = panel_footprint_mask(yin.lon, yin.lat, grid_out.lon, grid_out.lat, yin_pole)
        mask_yang = panel_footprint_mask(yang.lon, yang.lat, grid_out.lon, grid_out.lat, yang_pole)
        rg_yin = build_panel_masked_regridder(yin, grid_out, mask_yin, method_key) if np.any(mask_yin) else None
        rg_yang = build_panel_masked_regridder(yang, grid_out, mask_yang, method_key) if np.any(mask_yang) else None
        yang_owned = None
        if cache is not None:
            cache.method = method_key
            cache.yin = yin
            cache.yang = yang
            cache.mask_yin = mask_yin
            cache.mask_yang = mask_yang
            cache.rg_yin = rg_yin
            cache.rg_yang = rg_yang
            cache.yin_ny = yin_ny

    # Panel split is always on the stacked-U y axis (trailing spatial y), not
    # leading time/level dims — ``uu[:yin_ny]`` wrongly slices levels.
    uu_yin_src = uu[..., :yin_ny, :]
    vv_yin_src = vv[..., :yin_ny, :]
    uu_yang_src = uu[..., yin_ny:, :]
    vv_yang_src = vv[..., yin_ny:, :]

    def _panel_uv(rg, panel, uu_p, vv_p, mask):
        stacked = np.stack([uu_p, vv_p], axis=0)
        remapped = regrid_panel_to_masked_dst(panel, stacked, grid_out, mask, method=method_key, rg=rg)
        return remapped[0], remapped[1]

    with uv_stage("spmv_yy"):
        uu_yin = vv_yin = uu_yang = vv_yang = None
        if rg_yin is not None or np.any(mask_yin):
            if rg_yang is not None or np.any(mask_yang):
                import os
                from concurrent.futures import ThreadPoolExecutor

                from aether._regridder_apply import _blas_thread_limit

                cpus = os.cpu_count() or 4
                blas_per = max(1, cpus // 2)

                def _yin():
                    with _blas_thread_limit(blas_per):
                        return _panel_uv(rg_yin, yin, uu_yin_src, vv_yin_src, mask_yin)

                def _yang():
                    with _blas_thread_limit(blas_per):
                        return _panel_uv(
                            rg_yang,
                            yang,
                            uu_yang_src,
                            vv_yang_src,
                            mask_yang,
                        )

                with ThreadPoolExecutor(max_workers=2) as pool:
                    fy = pool.submit(_yin)
                    fa = pool.submit(_yang)
                    uu_yin, vv_yin = fy.result()
                    uu_yang, vv_yang = fa.result()
            else:
                uu_yin, vv_yin = _panel_uv(rg_yin, yin, uu_yin_src, vv_yin_src, mask_yin)
                uu_yang = np.full(uu_yin.shape, np.nan, dtype=np.float64)
                vv_yang = np.full(vv_yin.shape, np.nan, dtype=np.float64)
        else:
            uu_yang, vv_yang = _panel_uv(rg_yang, yang, uu_yang_src, vv_yang_src, mask_yang)
            uu_yin = np.full(uu_yang.shape, np.nan, dtype=np.float64)
            vv_yin = np.full(vv_yang.shape, np.nan, dtype=np.float64)

    lat = np.asarray(grid_out.lat, dtype=np.float64)
    lon = np.asarray(grid_out.lon, dtype=np.float64)
    if yang_owned is None:
        yang_owned = _yy_yang_owned(yin, yang, grid_out, lon, lat)
        if cache is not None:
            cache.yang_owned = yang_owned

    out_shape = uu_yin.shape
    n_spatial = int(grid_out.ny) * int(grid_out.nx)
    spd_yin = np.full(out_shape, np.nan, dtype=np.float64)
    dir_yin = np.full(out_shape, np.nan, dtype=np.float64)
    spd_yang = np.full(out_shape, np.nan, dtype=np.float64)
    dir_yang = np.full(out_shape, np.nan, dtype=np.float64)
    wet_dst = None
    if dst_mask is not None:
        wet_dst = _broadcast_dst_mask(dst_mask, out_shape, n_spatial)
    fin_yin = np.isfinite(uu_yin) & np.isfinite(vv_yin)
    fin_yang = np.isfinite(uu_yang) & np.isfinite(vv_yang)
    if wet_dst is not None:
        fin_yin = fin_yin & wet_dst
        fin_yang = fin_yang & wet_dst
    yin_rlat, yin_rlon = _yy_panel_rlat_rlon(yin, lat, lon, cache, "yin")
    yang_rlat, yang_rlon = _yy_panel_rlat_rlon(yang, lat, lon, cache, "yang")
    yang_owned_b = np.broadcast_to(yang_owned, out_shape)
    with uv_stage("panel_uv2wd"):
        if np.any(fin_yin):
            idx = _fin_indices(fin_yin)
            sidx = _spatial_fin_indices(idx, n_spatial)
            s, d = uv2wd(
                yin,
                _take_fin(uu_yin, idx),
                _take_fin(vv_yin, idx),
                _take_fin(lat, sidx),
                _take_fin(lon, sidx),
                rlat=None if yin_rlat is None else _take_fin(yin_rlat, sidx),
                rlon=None if yin_rlon is None else _take_fin(yin_rlon, sidx),
            )
            spd_yin.ravel()[idx] = s
            dir_yin.ravel()[idx] = d
        if np.any(fin_yang):
            idx = _fin_indices(fin_yang)
            sidx = _spatial_fin_indices(idx, n_spatial)
            s, d = uv2wd(
                yang,
                _take_fin(uu_yang, idx),
                _take_fin(vv_yang, idx),
                _take_fin(lat, sidx),
                _take_fin(lon, sidx),
                rlat=None if yang_rlat is None else _take_fin(yang_rlat, sidx),
                rlon=None if yang_rlon is None else _take_fin(yang_rlon, sidx),
            )
            spd_yang.ravel()[idx] = s
            dir_yang.ravel()[idx] = d

    with uv_stage("merge"):
        only_yin = fin_yin & ~fin_yang
        only_yang = fin_yang & ~fin_yin
        both = fin_yin & fin_yang
        spd = np.full(out_shape, np.nan, dtype=np.float64)
        direction = np.full(out_shape, np.nan, dtype=np.float64)
        spd[only_yin] = spd_yin[only_yin]
        direction[only_yin] = dir_yin[only_yin]
        spd[only_yang] = spd_yang[only_yang]
        direction[only_yang] = dir_yang[only_yang]
        if np.any(both):
            pick_yin = ~yang_owned_b[both]
            spd[both] = np.where(pick_yin, spd_yin[both], spd_yang[both])
            direction[both] = np.where(pick_yin, dir_yin[both], dir_yang[both])

    # Dest WD2UV on finite (merged) samples; warm O di/dj on full mesh first.
    uu_out = np.full(out_shape, np.nan, dtype=np.float64)
    vv_out = np.full(out_shape, np.nan, dtype=np.float64)
    fin = np.isfinite(spd) & np.isfinite(direction)
    with uv_stage("dest_wd2uv"):
        if np.any(fin):
            if _grtyp(grid_out) == "U":
                # Panel split needs full (ny, nx); compact 1-D gather breaks (#37).
                lat_b = lat
                lon_b = lon
                if spd.ndim > 2:
                    lead = spd.shape[:-2]
                    lat_b = np.broadcast_to(lat, lead + grid_out.shape)
                    lon_b = np.broadcast_to(lon, lead + grid_out.shape)
                u, v = wd2uv(grid_out, spd, direction, lat_b, lon_b)
                uu_out = np.where(fin, u, uu_out)
                vv_out = np.where(fin, v, vv_out)
            else:
                idx = _fin_indices(fin)
                sidx = _spatial_fin_indices(idx, n_spatial)
                di_kw: dict[str, Any] = {}
                if _grtyp(grid_out) in _OX:
                    from aether.uv_ocean import _dij_at_ll

                    di_full, dj_full = _dij_at_ll(grid_out, lat, lon)
                    di_kw["di"] = _take_fin_vec3(di_full, sidx)
                    di_kw["dj"] = _take_fin_vec3(dj_full, sidx)
                u, v = wd2uv(
                    grid_out,
                    _take_fin(spd, idx),
                    _take_fin(direction, idx),
                    _take_fin(lat, sidx),
                    _take_fin(lon, sidx),
                    **di_kw,
                )
                uu_out.ravel()[idx] = u
                vv_out.ravel()[idx] = v
    if np.isfinite(extrap_value):
        miss = ~np.isfinite(uu_out) | ~np.isfinite(vv_out)
        uu_out = np.where(miss, extrap_value, uu_out)
        vv_out = np.where(miss, extrap_value, vv_out)
    return uu_out, vv_out


def apply_uv(
    weights: Weights,
    grid_in: Grid,
    grid_out: Grid,
    uu: np.ndarray,
    vv: np.ndarray,
    *,
    mode: str = "auto",
    extrap_value: float = np.nan,
    dst_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Dispatch UV remap: ``auto`` → weightindex if angles present else interpuv."""
    m = str(mode).strip().lower()
    if m == "auto":
        m = "weightindex" if weights.cosa is not None else "interpuv"
    if m == "weightindex":
        return apply_uv_weightindex(
            weights,
            uu,
            vv,
            extrap_value=extrap_value,
            out_shape=grid_out.shape,
        )
    if m == "interpuv":
        return apply_uv_interpuv(
            weights,
            grid_in,
            grid_out,
            uu,
            vv,
            extrap_value=extrap_value,
            dst_mask=dst_mask,
        )
    raise MethodError(
        f"unknown UV mode {mode!r}; use auto|interpuv|weightindex",
        method=str(mode),
    )
