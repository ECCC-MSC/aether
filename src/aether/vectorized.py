"""Vectorized NumPy / SciPy weight build + apply (primary CPU path).

Fractional indices ``fx`` / ``fy`` are column / row positions in
``[0, nx)`` × ``[0, ny)`` — the output of ``Grid.ll_to_xy`` (0-based,
origin at the first grid point). RPN ``ig*`` descriptors stay domain
language elsewhere and are not renamed here.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from aether.errors import ExtrapAbort
from aether.methods import Extrap, Method


def fortran_nint(x: np.ndarray) -> np.ndarray:
    """Fortran ``NINT``: half away from zero (aether-spec ``c2_nint_half``, ``d_e_nearest_n``).

    ``np.rint`` ties to even, so ``0.5`` becomes ``0`` instead of ``1``.
    """
    arr = np.asarray(x, dtype=np.float64)
    rounded = np.where(arr >= 0.0, np.floor(arr + 0.5), np.ceil(arr - 0.5))
    return rounded.astype(np.int64)


def _within_half_cell(
    fx: np.ndarray,
    fy: np.ndarray,
    nx: int,
    ny: int,
    *,
    periodic_lon: bool,
) -> np.ndarray:
    """Global pole band: within 0.5 index in y on lon-periodic sources only.

    IHP poles sit at fy = −0.5 / ny−0.5 when the last lat is ±89.85. Regional /
    non-periodic sources keep strict UNDEF (no x/y edge half-cell) so O→L UV
    and other interior remaps do not pick up edge clamps (#37).
    """
    if not periodic_lon:
        return np.zeros(np.asarray(fy).shape, dtype=bool)
    # ll_to_xy poles are often −0.50001 / ny−0.5+ε (glbdiag SN ±89.85).
    lo, hi = -0.5 - 1e-4, float(ny) - 0.5 + 1e-4
    return (fy >= lo) & (fy <= hi)


def build_stencil_vectorized(
    fx: np.ndarray,
    fy: np.ndarray,
    nx: int,
    ny: int,
    method: Method,
    extrap: Extrap,
    *,
    periodic_lon: bool = False,
    lon_period: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build COO stencils with fully vectorized NumPy (no Python per-point loop).

    ``lon_period`` is the longitude wrap modulus when ``periodic_lon`` (default
    ``nx``). Repeated-seam axes (first/last lon identical, e.g. Z AX ``0…360``
    with ``ni`` points) must pass ``nx - 1`` so the ghost column is not double-
    counted (#37 IHG Z→U).
    """
    fx = np.ascontiguousarray(fx, dtype=np.float64).ravel()
    fy = np.ascontiguousarray(fy, dtype=np.float64).ravel()
    n = fx.size
    d_idx = np.arange(n, dtype=np.int64)
    finite = np.isfinite(fx) & np.isfinite(fy)
    # Replace non-finite with 0 so astype/floor never warn; masked out via `finite`.
    fx = np.where(finite, fx, 0.0)
    fy = np.where(finite, fy, 0.0)
    period = int(lon_period) if (periodic_lon and lon_period is not None) else int(nx)
    if periodic_lon and period < 1:
        period = int(nx)

    if method in {Method.NEAREST, Method.SUBNEAREST}:
        i = fortran_nint(fx)
        j = fortran_nint(fy)
        if periodic_lon and period > 0:
            i = np.mod(i, period)
            ok = finite & (j >= 0) & (j < ny)
        else:
            ok = finite & (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
        if extrap is Extrap.VALUE or extrap is Extrap.NEAREST:
            edge = finite & ~ok
            if not periodic_lon:
                i = np.where(edge, np.clip(i, 0, nx - 1), i)
            j = np.where(edge, np.clip(j, 0, ny - 1), j)
            ok = ok | edge
        elif extrap is Extrap.UNDEF:
            # Lon-periodic only: y half-cell halo for global poles; else strict.
            edge = finite & ~ok & _within_half_cell(fx, fy, nx, ny, periodic_lon=periodic_lon)
            j = np.where(edge, np.clip(j, 0, ny - 1), j)
            ok = ok | edge
        elif extrap is Extrap.ABORT and not bool(np.all(ok[finite])):
            raise ExtrapAbort("points outside source grid")
        sel = ok
        return (
            d_idx[sel],
            (j[sel] * nx + i[sel]).astype(np.int64),
            np.ones(int(sel.sum()), dtype=np.float64),
        )

    if method is Method.CUBIC and nx >= 4 and ny >= 4:
        return _cubic_vectorized(
            fx,
            fy,
            d_idx,
            finite,
            nx,
            ny,
            extrap,
            periodic_lon=periodic_lon,
            lon_period=period,
        )

    # bilinear / linear / sublinear
    return _bilinear_vectorized(
        fx,
        fy,
        d_idx,
        finite,
        nx,
        ny,
        extrap,
        periodic_lon=periodic_lon,
        lon_period=period,
    )


def _nearest_outside_coo(
    fx, fy, d_idx, mask, nx, ny, *, periodic_lon: bool, lon_period: Optional[int] = None
):
    """Weight-1 hit on the nearest source cell (Fortran NINT of clipped fx, fy)."""
    if not np.any(mask):
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.float64),
        )
    period = int(lon_period) if (periodic_lon and lon_period is not None) else int(nx)
    fxc = np.where(periodic_lon, fx, np.clip(fx, 0.0, max(nx - 1, 0)))
    fyc = np.clip(fy, 0.0, max(ny - 1, 0))
    i = fortran_nint(fxc)
    j = fortran_nint(fyc)
    if periodic_lon and period > 0:
        i = np.mod(i, period)
    else:
        i = np.clip(i, 0, max(nx - 1, 0))
    j = np.clip(j, 0, max(ny - 1, 0))
    sel = mask
    return (
        d_idx[sel],
        (j[sel] * nx + i[sel]).astype(np.int64),
        np.ones(int(np.count_nonzero(sel)), dtype=np.float64),
    )


def _concat_coo(*parts):
    rows = [p[0] for p in parts if p[0].size]
    if not rows:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.float64),
        )
    return (
        np.concatenate(rows),
        np.concatenate([p[1] for p in parts if p[1].size]),
        np.concatenate([p[2] for p in parts if p[2].size]),
    )


def _bilinear_vectorized(
    fx,
    fy,
    d_idx,
    finite,
    nx,
    ny,
    extrap: Extrap,
    *,
    periodic_lon: bool = False,
    lon_period: Optional[int] = None,
):
    period = int(lon_period) if (periodic_lon and lon_period is not None) else int(nx)
    i0 = np.floor(fx).astype(np.int64)
    j0 = np.floor(fy).astype(np.int64)
    tx = fx - i0.astype(np.float64)
    ty = fy - j0.astype(np.float64)

    # Exact last latitude row: allow ty=0 sampling (pole / northern edge).
    on_top = finite & (j0 == ny - 1) & (np.abs(ty) < 1e-12)
    j0 = np.where(on_top, ny - 2 if ny >= 2 else 0, j0)
    ty = np.where(on_top, 1.0 if ny >= 2 else 0.0, ty)

    if periodic_lon and period > 1:
        # Fractional index may sit in the last→first seam (i0 == period-1).
        i0 = np.mod(i0, period)
        inside = finite & (j0 >= 0) & (j0 < ny - 1)
        i1 = np.mod(i0 + 1, period)
    else:
        inside = finite & (i0 >= 0) & (i0 < nx - 1) & (j0 >= 0) & (j0 < ny - 1)
        i1 = np.minimum(i0 + 1, nx - 1)

    nearest_out = None
    if extrap is Extrap.UNDEF:
        # Strict interior; lon-periodic adds y 0.5-index pole halo (VALUE clamp).
        halo = finite & _within_half_cell(fx, fy, nx, ny, periodic_lon=periodic_lon)
        use = inside | halo
        clamp = use & ~inside
        bottom = clamp & (j0 < 0)
        top = clamp & (j0 > ny - 2)
        j0 = np.where(bottom, 0, j0)
        ty = np.where(bottom, 0.0, ty)
        j0 = np.where(top, max(ny - 2, 0), j0)
        ty = np.where(top, 1.0 if ny > 1 else 0.0, ty)
        tx = np.where(clamp, np.clip(tx, 0.0, 1.0), tx)
        ty = np.where(clamp, np.clip(ty, 0.0, 1.0), ty)
        if periodic_lon and period > 1:
            i0 = np.mod(i0, period)
            i1 = np.mod(i0 + 1, period)
    elif extrap is Extrap.ABORT:
        if not bool(np.all(inside[finite])):
            raise ExtrapAbort("points outside source grid for bilinear")
        use = inside
    elif extrap is Extrap.NEAREST:
        use = inside
        nearest_out = _nearest_outside_coo(
            fx,
            fy,
            d_idx,
            finite & ~inside,
            nx,
            ny,
            periodic_lon=periodic_lon,
            lon_period=period,
        )
    elif extrap in (Extrap.MAXIMUM, Extrap.MINIMUM):
        # Spooki tip-tac MAXIMUM/MINIMUM: bilinear on the edge pair with
        # tx/ty allowed past [0, 1] (linear past the last interval). VALUE
        # still clamps t→0|1 (below).
        use = finite.copy()
        if not periodic_lon:
            left = finite & (i0 < 0)
            right = finite & (i0 > nx - 2)
            i0 = np.where(left, 0, i0)
            i0 = np.where(right, max(nx - 2, 0), i0)
            tx = np.where(left | right, fx - i0.astype(np.float64), tx)
            i1 = np.minimum(i0 + 1, nx - 1)
        bottom = finite & (j0 < 0)
        top = finite & (j0 > ny - 2)
        j0 = np.where(bottom, 0, j0)
        j0 = np.where(top, max(ny - 2, 0), j0)
        ty = np.where(bottom | top, fy - j0.astype(np.float64), ty)
        use = use & (nx >= 1) & (ny >= 1)
        if periodic_lon and period > 1:
            i0 = np.mod(i0, period)
            i1 = np.mod(i0 + 1, period)
    else:
        # VALUE: clamp onto edge with tx/ty → 0 or 1
        use = finite.copy()
        if not periodic_lon:
            left = finite & (i0 < 0)
            right = finite & (i0 > nx - 2)
            i0 = np.where(left, 0, i0)
            tx = np.where(left, 0.0, tx)
            i0 = np.where(right, max(nx - 2, 0), i0)
            tx = np.where(right, 1.0 if nx > 1 else 0.0, tx)
            i1 = np.minimum(i0 + 1, nx - 1)
        bottom = finite & (j0 < 0)
        top = finite & (j0 > ny - 2)
        j0 = np.where(bottom, 0, j0)
        ty = np.where(bottom, 0.0, ty)
        j0 = np.where(top, max(ny - 2, 0), j0)
        ty = np.where(top, 1.0 if ny > 1 else 0.0, ty)
        tx = np.clip(tx, 0.0, 1.0)
        ty = np.clip(ty, 0.0, 1.0)
        # still require a valid 2-point span when nx/ny == 1
        use = use & (nx >= 1) & (ny >= 1)
        if periodic_lon and period > 1:
            i0 = np.mod(i0, period)
            i1 = np.mod(i0 + 1, period)

    i0 = i0[use]
    j0 = j0[use]
    tx = tx[use]
    ty = ty[use]
    d = d_idx[use]
    if not (periodic_lon and period > 1):
        i1 = np.minimum(i0 + 1, nx - 1)
    else:
        i1 = np.mod(i0 + 1, period)
    j1 = np.minimum(j0 + 1, ny - 1)

    w00 = (1.0 - tx) * (1.0 - ty)
    w10 = tx * (1.0 - ty)
    w01 = (1.0 - tx) * ty
    w11 = tx * ty

    rows = np.concatenate([d, d, d, d])
    cols = np.concatenate(
        [
            j0 * nx + i0,
            j0 * nx + i1,
            j1 * nx + i0,
            j1 * nx + i1,
        ]
    ).astype(np.int64)
    wts = np.concatenate([w00, w10, w01, w11])
    m = wts != 0.0
    bilin = (rows[m], cols[m], wts[m])
    if nearest_out is None:
        return bilin
    return _concat_coo(bilin, nearest_out)


def _cubic_kernel_vec(t: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """librmn ``interp_mod.cubic`` / ``ez_rgdint_3_*`` weights on (i-1…i+2).

    Not Keys/Catmull-Rom — Spooki goldens and georef ``IR_CUBIC`` use the RPN
    polynomial (``#37`` IHG Z→U).
    """
    t = np.asarray(t, dtype=np.float64)
    w0 = -t * (t - 2.0) * (t - 1.0) / 6.0
    w1 = (t - 2.0) * (t - 1.0) * (t + 1.0) / 2.0
    w2 = -t * (t - 2.0) * (t + 1.0) / 2.0
    w3 = t * (t - 1.0) * (t + 1.0) / 6.0
    return w0, w1, w2, w3


def _cubic_vectorized(
    fx,
    fy,
    d_idx,
    finite,
    nx,
    ny,
    extrap: Extrap,
    *,
    periodic_lon: bool = False,
    lon_period: Optional[int] = None,
):
    """RPN/ezscint cubic in x/y. Lon-periodic sources wrap the 4-point x stencil."""
    period = int(lon_period) if (periodic_lon and lon_period is not None) else int(nx)
    if nx < 4 or ny < 4:
        return _bilinear_vectorized(
            fx,
            fy,
            d_idx,
            finite,
            nx,
            ny,
            extrap,
            periodic_lon=periodic_lon,
            lon_period=period,
        )
    i0 = np.floor(fx).astype(np.int64)
    j0 = np.floor(fy).astype(np.int64)
    tx = fx - i0.astype(np.float64)
    ty = fy - j0.astype(np.float64)
    if periodic_lon:
        # x wraps; only y needs a 4-point interior window.
        inside = finite & (j0 >= 1) & (j0 <= ny - 3)
    else:
        inside = finite & (i0 >= 1) & (i0 <= nx - 3) & (j0 >= 1) & (j0 <= ny - 3)
    nearest_out = None
    if extrap is Extrap.UNDEF:
        halo = finite & _within_half_cell(fx, fy, nx, ny, periodic_lon=periodic_lon)
        use = inside | halo
        clamp = use & ~inside
        # Pole halo is y-only (periodic lon); clamp the 4-point y window.
        j0 = np.where(clamp, np.clip(j0, 1, ny - 3), j0)
        tx = np.where(clamp, np.clip(tx, 0.0, 1.0), tx)
        ty = np.where(clamp, np.clip(ty, 0.0, 1.0), ty)
    elif extrap is Extrap.ABORT:
        if not bool(np.all(inside[finite])):
            raise ExtrapAbort("points outside source grid for cubic")
        use = inside
    elif extrap is Extrap.NEAREST:
        use = inside
        nearest_out = _nearest_outside_coo(
            fx,
            fy,
            d_idx,
            finite & ~inside,
            nx,
            ny,
            periodic_lon=periodic_lon,
            lon_period=period,
        )
    else:
        use = finite.copy()
        if periodic_lon:
            j0 = np.clip(j0, 1, ny - 3)
        else:
            i0 = np.clip(i0, 1, nx - 3)
            j0 = np.clip(j0, 1, ny - 3)
        tx = np.clip(tx, 0.0, 1.0)
        ty = np.clip(ty, 0.0, 1.0)

    i0 = i0[use]
    j0 = j0[use]
    tx = tx[use]
    ty = ty[use]
    d = d_idx[use]
    wx = _cubic_kernel_vec(tx)
    wy = _cubic_kernel_vec(ty)

    rows_l = []
    cols_l = []
    wts_l = []
    for dj in range(4):
        for di in range(4):
            ww = wx[di] * wy[dj]
            m = ww != 0.0
            if not np.any(m):
                continue
            rows_l.append(d[m])
            ii = i0[m] - 1 + di
            if periodic_lon:
                ii = np.mod(ii, period)
            cols_l.append(((j0[m] - 1 + dj) * nx + ii).astype(np.int64))
            wts_l.append(ww[m])
    if not rows_l:
        cubic = (
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.float64),
        )
    else:
        cubic = (
            np.concatenate(rows_l),
            np.concatenate(cols_l),
            np.concatenate(wts_l),
        )
    if nearest_out is None:
        return cubic
    return _concat_coo(cubic, nearest_out)


def apply_field_chunk(n_dst: int, n_fields: int, itemsize: int = 8) -> int:
    """How many RHS fields to matvec at once.

    Caps the ``(n_dst, chunk)`` temporary so a ``(time, level, y, x)`` cube
    (e.g. 140×80) does not allocate an ``(n_dst, n_fields)`` block the size of
    the full output. When the full block fits in the budget, returns
    ``n_fields`` (single-shot / A2 path). Override with
    ``AETHER_APPLY_FIELD_CHUNK``.
    """
    import os

    raw = os.environ.get("AETHER_APPLY_FIELD_CHUNK", "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    # ~512 MiB budget for the matvec temporary (n_dst, chunk)
    target = 512 * 1024 * 1024
    n_dst_i = max(int(n_dst), 1)
    n_fields_i = max(int(n_fields), 1)
    item = max(int(itemsize), 1)
    if n_dst_i * n_fields_i * item <= target:
        return n_fields_i
    chunk = max(32, target // (n_dst_i * item))
    return int(max(1, min(chunk, 512, n_fields_i)))


def resolve_apply_dtype(field: np.ndarray, explicit: Optional[np.dtype] = None) -> np.dtype:
    """Pick result dtype: explicit → ``AETHER_APPLY_DTYPE`` → match float32 input → f64.

    Controls the dtype of the returned array only. SpMV always accumulates in
    float64 (#44).
    """
    import os

    if explicit is not None:
        dt = np.dtype(explicit)
        if dt not in (np.float32, np.float64):
            raise ValueError(f"apply dtype must be float32 or float64; got {dt}")
        return dt
    env = os.environ.get("AETHER_APPLY_DTYPE", "").strip().lower()
    if env in {"float32", "f32", "32"}:
        return np.dtype(np.float32)
    if env in {"float64", "f64", "64"}:
        return np.dtype(np.float64)
    if np.dtype(field.dtype) == np.float32:
        return np.dtype(np.float32)
    return np.dtype(np.float64)


def apply_weights_vectorized(
    flat: np.ndarray,
    row: np.ndarray,
    col: np.ndarray,
    weight: np.ndarray,
    n_dst: int,
    extrap_value: float = np.nan,
    *,
    csr=None,
    touched=None,
    dtype=None,
    field_chunk: Optional[int] = None,
) -> np.ndarray:
    """Apply COO weights with SciPy CSR (BLAS/SIMD under the hood).

    ``flat`` shape ``(n_fields, n_src)`` → ``(n_fields, n_dst)``.

    Pass a cached ``csr`` / ``touched`` for reuse. Large ``n_fields`` (time ×
    level cubes) are applied in chunks so the matvec temporary stays bounded
    (see :func:`apply_field_chunk`). SpMV always uses float64 CSR weights and
    float64 accumulation (#44); ``dtype`` selects only the returned array dtype.
    """
    from scipy.sparse import coo_matrix

    dt = np.dtype(dtype) if dtype is not None else np.dtype(np.float64)
    if dt not in (np.float32, np.float64):
        raise ValueError(f"apply dtype must be float32 or float64; got {dt}")

    # Accumulate in float64 so demoted f32 weights cannot break partition-of-unity.
    flat = np.ascontiguousarray(flat, dtype=np.float64)
    if flat.ndim == 1:
        flat = flat.reshape(1, -1)
    n_fields, n_src = flat.shape
    row = np.asarray(row, dtype=np.int64)
    col = np.asarray(col, dtype=np.int64)
    weight = np.asarray(weight, dtype=np.float64)

    if row.size == 0:
        return np.full((n_fields, n_dst), extrap_value, dtype=dt)

    if csr is None:
        mat = coo_matrix((weight, (row, col)), shape=(n_dst, n_src)).tocsr()
    else:
        mat = csr
        if np.dtype(mat.dtype) != np.float64:
            mat = mat.astype(np.float64)

    if touched is None:
        touched = np.zeros(n_dst, dtype=np.bool_)
        touched[row] = True
    need_mask = not bool(np.all(touched))
    fill = float(extrap_value)

    chunk = (
        int(field_chunk)
        if field_chunk is not None
        else apply_field_chunk(n_dst, n_fields, np.dtype(np.float64).itemsize)
    )
    chunk = max(1, min(chunk, n_fields))

    if n_fields <= chunk:
        # Single shot: keep F-view (A2) — no full C-copy.
        tmp = mat @ flat.T
        if need_mask:
            tmp = np.array(tmp, copy=True, order="C")
            tmp[~touched, :] = fill
        out = tmp.T
    else:
        # Chunked: bound peak temp; assemble C-contiguous (n_fields, n_dst).
        out = np.empty((n_fields, n_dst), dtype=np.float64)
        for i0 in range(0, n_fields, chunk):
            i1 = min(n_fields, i0 + chunk)
            tmp = mat @ flat[i0:i1].T
            if need_mask:
                tmp = np.array(tmp, copy=True, order="C")
                tmp[~touched, :] = fill
            out[i0:i1, :] = tmp.T

    if dt != np.float64:
        return np.asarray(out, dtype=dt)
    return out


def reshape_apply_out(
    out_flat: np.ndarray,
    leading: tuple,
    out_shape: Optional[Tuple[int, ...]] = None,
) -> np.ndarray:
    """Reshape ``(n_fields, n_dst)`` → ``leading + spatial`` without a C-copy.

    SciPy ``(mat @ flat.T).T`` is typically F-ordered. Forcing C-order before
    reshape doubles multi-field apply time; instead view as
    ``(*spatial, n_fields)`` and ``moveaxis`` to put fields first.
    """
    n_fields, n_dst = out_flat.shape
    if n_fields == 0:
        spatial: Tuple[int, ...] = (n_dst,) if out_shape is None else tuple(out_shape)
        return out_flat.reshape(leading + spatial)
    spatial = (n_dst,) if out_shape is None else tuple(out_shape)
    if int(np.prod(spatial, dtype=np.int64)) != n_dst:
        raise ValueError(f"out_shape product {np.prod(spatial)} != n_dst {n_dst}")
    if out_flat.flags["C_CONTIGUOUS"]:
        return out_flat.reshape(leading + spatial)

    base = out_flat.T
    if not base.flags["C_CONTIGUOUS"]:
        base = np.ascontiguousarray(base)
    shaped = base.reshape(spatial + (n_fields,))
    if not leading:
        return shaped[..., 0]
    moved = np.moveaxis(shaped, -1, 0)
    if len(leading) == 1:
        return moved
    return moved.reshape(leading + spatial)
