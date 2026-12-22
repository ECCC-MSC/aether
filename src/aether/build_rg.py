"""Reduced-Gaussian (RG) weight builders."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from aether.errors import ExtrapAbort, MethodError
from aether.grid import Grid
from aether.methods import Extrap, Method
from aether.rpn_grids import wrap_longitude
from aether.weights import Weights

_RG_STENCIL_OK = frozenset(
    {
        Method.NEAREST,
        Method.SUBNEAREST,
        Method.LINEAR,
        Method.BILINEAR,
        Method.SUBLINEAR,
        Method.CUBIC,  # bilinear on reduced-GG (no true bicubic)
    }
)


def rg_lon_brackets(
    lon_deg: np.ndarray, nlon: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Periodic lon brackets on rows with per-row ``nlon``.

    Returns ``(i0, i1, tx)`` with ``lon = (i0 + tx) * (360/nlon)`` modulo row.
    """
    lon = np.mod(np.asarray(lon_deg, dtype=np.float64), 360.0)
    nlon_f = np.asarray(nlon, dtype=np.float64)
    x = lon * nlon_f / 360.0
    i0 = np.floor(x).astype(np.int64)
    tx = x - i0.astype(np.float64)
    # guard float edge: x == nlon → i0 == nlon
    wrap = i0 >= nlon.astype(np.int64)
    i0 = np.where(wrap, 0, i0)
    tx = np.where(wrap, 0.0, tx)
    i1 = i0 + 1
    i1 = np.where(i1 >= nlon.astype(np.int64), 0, i1)
    return i0, i1, tx


def build_reduced_gg_weights(
    src: Grid,
    dst: Grid,
    method: Method,
    *,
    extrap: Extrap,
    extrap_value: float,
    **_ignored,
) -> Weights:
    """Nearest / bilinear on reduced-Gaussian ``pl`` rows (vectorized NumPy)."""
    if method not in _RG_STENCIL_OK:
        raise MethodError(
            f"RG-grid does not support method {method.value!r} "
            "(use nearest, linear/bilinear, or cubic≈bilinear)",
            method=method.value,
            grtyp="RG",
        )

    pl = src.attrs.get("pl")
    offsets = src.attrs.get("offsets")
    if pl is None or offsets is None:
        raise MethodError(
            "RG-grid missing attrs['pl'] / attrs['offsets']",
            method=method.value,
            grtyp="RG",
        )
    pl_a = np.asarray(pl, dtype=np.int64).reshape(-1)
    off = np.asarray(offsets, dtype=np.int64).reshape(-1)
    if off.size != pl_a.size + 1:
        raise MethodError(
            f"RG offsets length {off.size} != len(pl)+1={pl_a.size + 1}",
            method=method.value,
            grtyp="RG",
        )

    lat_nodes = np.asarray(src.lat, dtype=np.float64).ravel()
    n_src = int(src.size)
    if int(off[-1]) != n_src:
        raise MethodError(
            f"RG sum(pl)={int(off[-1])} != src.size={n_src}",
            method=method.value,
            grtyp="RG",
        )
    # One latitude per row (constant along the parallel).
    lat1d = lat_nodes[off[:-1]]
    ny = int(lat1d.size)
    n_dst = int(dst.size)
    q_lon = wrap_longitude(np.asarray(dst.lon, dtype=np.float64)).ravel()
    q_lat = np.asarray(dst.lat, dtype=np.float64).ravel()
    if q_lon.size != n_dst or q_lat.size != n_dst:
        raise MethodError("dst lon/lat size mismatch", method=method.value)

    # lat1d is north→south (decreasing). Bracket in south→north ascending space.
    lat_sn = lat1d[::-1]
    pos = np.searchsorted(lat_sn, q_lat, side="left")
    # Outside: pos==0 → south of southernmost; pos==ny → north of northernmost.
    inside = (pos > 0) & (pos < ny)
    j0 = np.zeros(n_dst, dtype=np.int64)  # northern row (N→S index)
    j1 = np.zeros(n_dst, dtype=np.int64)
    ty = np.zeros(n_dst, dtype=np.float64)
    j0_in = (ny - 1 - pos[inside]).astype(np.int64)
    j1_in = (j0_in + 1).astype(np.int64)
    j0[inside] = j0_in
    j1[inside] = j1_in
    denom = lat1d[j0_in] - lat1d[j1_in]
    ty[inside] = np.where(
        np.abs(denom) < 1e-15,
        0.0,
        (lat1d[j0_in] - q_lat[inside]) / denom,
    )

    nearest_mode = method in {Method.NEAREST, Method.SUBNEAREST}
    miss = int((~inside).sum())

    if nearest_mode:
        if miss and extrap == Extrap.ABORT:
            raise ExtrapAbort(
                f"RG-grid: {miss} destinations outside latitude range",
                method=method.value,
            )
        j_near = np.empty(n_dst, dtype=np.int64)
        j_near[inside] = np.where(ty[inside] < 0.5, j0[inside], j1[inside])
        j_near[pos <= 0] = ny - 1
        j_near[pos >= ny] = 0
        use = inside if extrap == Extrap.UNDEF else np.ones(n_dst, dtype=bool)

        nlon = pl_a[j_near]
        i0, _i1, tx = rg_lon_brackets(q_lon, nlon)
        i_pick = np.where(tx < 0.5, i0, np.where(i0 + 1 >= nlon, 0, i0 + 1))
        cols_all = off[j_near] + i_pick
        rows = np.nonzero(use)[0].astype(np.int64)
        cols = cols_all[use].astype(np.int64)
        wts = np.ones(rows.size, dtype=np.float64)
        meta = {
            "src": src.fingerprint(),
            "dst": dst.fingerprint(),
            "extrap": extrap.value,
            "extrap_value": extrap_value,
            "backend": "reduced_gg_nearest",
            "n_miss": miss,
        }
        return Weights(
            row=rows,
            col=cols,
            weight=wts,
            n_src=n_src,
            n_dst=n_dst,
            method=method.value,
            meta=meta,
        )

    # Bilinear (also used for cubic≈bilinear on RG).
    if miss and extrap == Extrap.ABORT:
        raise ExtrapAbort(
            f"RG-grid: {miss} destinations outside latitude range",
            method=method.value,
        )

    if extrap == Extrap.UNDEF:
        use = inside
    else:
        # Clamp latitude fraction to edge row (degenerate bilinear → linear along lon).
        use = np.ones(n_dst, dtype=bool)
        south = pos <= 0
        north = pos >= ny
        j0[south] = ny - 1
        j1[south] = ny - 1
        ty[south] = 0.0
        j0[north] = 0
        j1[north] = 0
        ty[north] = 0.0

    nlon0 = pl_a[j0]
    nlon1 = pl_a[j1]
    i00, i10, tx0 = rg_lon_brackets(q_lon, nlon0)
    i01, i11, tx1 = rg_lon_brackets(q_lon, nlon1)

    col00 = off[j0] + i00
    col10 = off[j0] + i10
    col01 = off[j1] + i01
    col11 = off[j1] + i11

    w00 = (1.0 - ty) * (1.0 - tx0)
    w10 = (1.0 - ty) * tx0
    w01 = ty * (1.0 - tx1)
    w11 = ty * tx1

    rows_u = np.nonzero(use)[0].astype(np.int64)
    n_use = int(rows_u.size)
    rows = np.repeat(rows_u, 4)
    cols = np.empty(n_use * 4, dtype=np.int64)
    wts = np.empty(n_use * 4, dtype=np.float64)
    cols[0::4] = col00[use]
    cols[1::4] = col10[use]
    cols[2::4] = col01[use]
    cols[3::4] = col11[use]
    wts[0::4] = w00[use]
    wts[1::4] = w10[use]
    wts[2::4] = w01[use]
    wts[3::4] = w11[use]

    meta = {
        "src": src.fingerprint(),
        "dst": dst.fingerprint(),
        "extrap": extrap.value,
        "extrap_value": extrap_value,
        "backend": "reduced_gg_bilinear",
        "n_miss": miss,
    }
    if method is Method.CUBIC:
        meta["approx"] = "bilinear_on_reduced_gg"

    return Weights(
        row=rows,
        col=cols,
        weight=wts,
        n_src=n_src,
        n_dst=n_dst,
        method=method.value,
        meta=meta,
    )


_build_reduced_gg_weights = build_reduced_gg_weights
_rg_lon_brackets = rg_lon_brackets
