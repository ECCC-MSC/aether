"""Ocean depth remapping (d.cstintrp ``cstvintrp`` companion).

Horizontal grids already match. Depths are cell centers (metres). Cell-edge
reconstruction and overlap weights follow ``cstvintrp.F90``. Distinct from
atmospheric :class:`~aether.vertical.VerticalRemapper`.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from aether.errors import AetherError
from aether.masks import near_coast_spread
from aether.vertical._convip import ip1_to_hyb_kind


def ip1_to_depth(ip1: np.ndarray) -> np.ndarray:
    """Decode RPN ``ip1`` to depth (m) via ``convip_plus`` (kind 4/5 height)."""
    ip1 = np.asarray(ip1, dtype=np.int64).reshape(-1)
    out = np.empty(ip1.shape, dtype=np.float64)
    for i, v in enumerate(ip1):
        level, kind = ip1_to_hyb_kind(int(v))
        out[i] = float(level)
        _ = kind
    return out


def cell_edges_from_centers(
    depths: np.ndarray,
    *,
    upper_bound_0: bool = True,
) -> np.ndarray:
    """Rebuild ``n+1`` cell edges from ``n`` centered depths (``upbns0``/``upbnr0``)."""
    z = np.asarray(depths, dtype=np.float64).reshape(-1)
    if z.size == 0:
        raise AetherError("cell_edges_from_centers needs at least one depth")
    edges = np.empty(z.size + 1, dtype=np.float64)
    if upper_bound_0:
        edges[0] = 0.0
    else:
        d1 = z[1] - z[0] if z.size >= 2 else abs(float(z[0]))
        d2 = (z[2] - z[1]) if z.size >= 3 else d1
        d0 = 2.0 * d1 - d2
        edges[0] = z[0] - 0.5 * d0
    for k in range(1, z.size + 1):
        edges[k] = 2.0 * z[k - 1] - edges[k - 1]
    return edges


def depth_overlap_weights(
    src_edges: np.ndarray,
    dst_edges: np.ndarray,
) -> np.ndarray:
    """Conservative cell–cell overlap ``wwgt[ks, kd]`` (``cstvintrp.F90`` ~L514)."""
    ws = np.asarray(src_edges, dtype=np.float64).reshape(-1)
    wd = np.asarray(dst_edges, dtype=np.float64).reshape(-1)
    nzs = ws.size - 1
    nzd = wd.size - 1
    if nzs < 1 or nzd < 1:
        raise AetherError("depth_overlap_weights needs at least one source and dest cell")
    wwgt = np.zeros((nzs, nzd), dtype=np.float64)
    if nzd == 1 and nzs == 1:
        wwgt[0, 0] = 1.0
        return wwgt
    for kd in range(nzd):
        denom = wd[kd + 1] - wd[kd]
        if denom == 0.0:
            continue
        for ks in range(nzs):
            a = ws[ks] - wd[kd]
            b = ws[ks + 1] - wd[kd + 1]
            c = ws[ks + 1] - wd[kd]
            d = ws[ks] - wd[kd + 1]
            if d > 0.0:
                w = 0.0
            elif c < 0.0:
                w = 0.0
            elif a >= 0.0 and b <= 0.0:
                w = (ws[ks + 1] - ws[ks]) / denom
            elif a >= 0.0 and b > 0.0:
                w = (wd[kd + 1] - ws[ks]) / denom
            elif a < 0.0 and b <= 0.0:
                w = (ws[ks + 1] - wd[kd]) / denom
            elif a <= 0.0 and b >= 0.0:
                w = 1.0
            else:
                w = 0.0
            wwgt[ks, kd] = w
    return wwgt


def spread_vertical(
    field: np.ndarray,
    wet: np.ndarray,
    nsprdv: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fill dry levels from neighbouring wet kup/kdn (``nsprdv``).

    ``field`` / ``wet`` are ``(nz, ny, nx)``.
    """
    n = max(0, int(nsprdv))
    f = np.array(field, dtype=np.float64, copy=True)
    m = np.array(wet, dtype=np.bool_, copy=True)
    if f.ndim != 3 or m.shape != f.shape:
        raise AetherError(
            "spread_vertical expects (nz, ny, nx) field and wet mask",
            shape=getattr(field, "shape", None),
        )
    nz = f.shape[0]
    for _ in range(n):
        mtmp = m.copy()
        for ks in range(nz):
            dry = ~m[ks]
            if not np.any(dry):
                continue
            kup = max(0, ks - 1)
            kdn = min(nz - 1, ks + 1)
            wup = m[kup] & dry
            wdn = m[kdn] & dry
            both = wup & wdn
            only_up = wup & ~wdn
            only_dn = wdn & ~wup
            f[ks][only_up] = f[kup][only_up]
            f[ks][only_dn] = f[kdn][only_dn]
            f[ks][both] = 0.5 * (f[kup][both] + f[kdn][both])
            mtmp[ks][wup | wdn] = True
        m = mtmp
    return f, m


def apply_ocean_vinterp(
    field: np.ndarray,
    src_depths: np.ndarray,
    dst_depths: np.ndarray,
    *,
    src_wet: Optional[np.ndarray] = None,
    dst_wet: Optional[np.ndarray] = None,
    nsprdh: int = 0,
    nsprdv: int = 0,
    upper_bound_src: bool = True,
    upper_bound_dst: bool = True,
    ignmrf: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Column depth remap after horizontal interpolation.

    Parameters
    ----------
    field
        Source cube ``(nzs, ny, nx)``.
    src_depths, dst_depths
        Cell-center depths (metres), length ``nzs`` / ``nzd``.
    src_wet, dst_wet
        Optional ``(nz, ny, nx)`` wet masks (True = ocean).
    nsprdh, nsprdv
        Horizontal then vertical mask-spread iterations (GESPS call uses 0).
    ignmrf
        If True, ignore dest mask when depositing (``-ignmrf T``).

    Returns
    -------
    out, out_wet
        ``(nzd, ny, nx)`` field and wet mask.
    """
    src = np.asarray(field, dtype=np.float64)
    if src.ndim != 3:
        raise AetherError(
            "apply_ocean_vinterp expects field shaped (nz, ny, nx)",
            shape=getattr(field, "shape", None),
        )
    nzs, ny, nx = src.shape
    zsrc = np.asarray(src_depths, dtype=np.float64).reshape(-1)
    zdst = np.asarray(dst_depths, dtype=np.float64).reshape(-1)
    if zsrc.size != nzs:
        raise AetherError("src_depths length must match field nz")
    nzd = int(zdst.size)
    wet_s = (
        np.ones((nzs, ny, nx), dtype=np.bool_)
        if src_wet is None
        else np.asarray(src_wet, dtype=np.bool_).reshape(nzs, ny, nx)
    )
    wet_d = (
        np.ones((nzd, ny, nx), dtype=np.bool_)
        if dst_wet is None
        else np.asarray(dst_wet, dtype=np.bool_).reshape(nzd, ny, nx)
    )
    work = np.array(src, copy=True)
    work_w = np.array(wet_s, copy=True)
    if int(nsprdh) > 0:
        for ks in range(nzs):
            work[ks], work_w[ks] = near_coast_spread(
                work[ks], work_w[ks], int(nsprdh)
            )
    if int(nsprdv) > 0:
        work, work_w = spread_vertical(work, work_w, int(nsprdv))

    wwgt = depth_overlap_weights(
        cell_edges_from_centers(zsrc, upper_bound_0=upper_bound_src),
        cell_edges_from_centers(zdst, upper_bound_0=upper_bound_dst),
    )
    out = np.full((nzd, ny, nx), np.nan, dtype=np.float64)
    out_w = np.zeros((nzd, ny, nx), dtype=np.bool_)
    for kd in range(nzd):
        allow = np.ones((ny, nx), dtype=np.bool_) if ignmrf else wet_d[kd]
        num = np.zeros((ny, nx), dtype=np.float64)
        den = np.zeros((ny, nx), dtype=np.float64)
        for ks in range(nzs):
            w = float(wwgt[ks, kd])
            if w == 0.0:
                continue
            donor = work_w[ks] & allow
            num[donor] += w * work[ks][donor]
            den[donor] += w
        ok = allow & (den > 0.0)
        out[kd][ok] = num[ok] / den[ok]
        out_w[kd] = ok
    return out, out_w
