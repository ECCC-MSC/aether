"""PGSM / Spooki FilterDigital — separable stencil filter (``stenfilt``).

Faithful port of spookipy ``f_stenfilt.f90`` / PGSM ``filtre`` (stenfilt.F90):

- Odd-length weights, renormalized per truncated half-width (Fortran ``real``).
- Each repetition: **X pass** (all rows, interior columns) then **Y pass**
  (all columns, interior rows).
- Near-edge half-width ``h = min(i, n-1-i, L//2)``; weights for that ``h`` are
  the centre ``2h+1`` taps of the full list, divided by their sum.
- Index 0 and ``n-1`` along the filtered axis are never written in that pass.
- Length-1 weights: Fortran facteur table is empty, so interiors become 0
  and the four corners keep the input (FilterDigital catalog ``test_5``).

No ``Grid`` — index-space only. Mojo default when kernels load
(``AETHER_STENFILT_BACKEND=auto|mojo|numpy``).
"""

from __future__ import annotations

import os
from typing import Sequence

import numpy as np


def _backend() -> str:
    raw = os.environ.get("AETHER_STENFILT_BACKEND", "auto").strip().lower()
    if raw in {"auto", "mojo", "numpy"}:
        return raw
    return "auto"


def _validate_weights(weights: Sequence[float]) -> np.ndarray:
    w = np.asarray(list(weights), dtype=np.float32).reshape(-1)
    if w.size < 1 or w.size % 2 == 0:
        raise ValueError(
            f"stenfilt weights must be odd-length and non-empty; got length {w.size}"
        )
    if not np.isfinite(w).all():
        raise ValueError("stenfilt weights must be finite")
    return w


def facteur_table(weights: Sequence[float]) -> np.ndarray:
    """Renormalized truncated stencils, shape ``(half+1, 2*half+1)`` float32.

    Row ``h`` (``h>=1``) holds centred weights for half-width ``h``.
    Row ``0`` stays 0 (Fortran ``L=1`` empty table → interior 0).
    """
    w = _validate_weights(weights)
    half = int(w.size // 2)
    table = np.zeros((half + 1, 2 * half + 1), dtype=np.float32)
    for h in range(1, half + 1):
        sl = w[half - h : half + h + 1]
        s = np.float32(sl.sum())
        if s == np.float32(0.0):
            raise ValueError(f"stenfilt truncated weights at half-width {h} sum to 0")
        table[h, half - h : half + h + 1] = sl / s
    return table


def _filter_axis_inplace(
    slab: np.ndarray,
    table: np.ndarray,
    half: int,
    *,
    axis: int,
) -> None:
    """One PGSM 1-D pass along ``axis`` (0=Y, 1=X) on a 2-D ``(ny, nx)`` slab."""
    ny, nx = int(slab.shape[0]), int(slab.shape[1])
    n = ny if axis == 0 else nx
    if n < 3:
        return
    tmp = np.empty(n, dtype=np.float32)
    if axis == 1:
        for j in range(ny):
            row = slab[j]
            for i in range(1, nx - 1):
                h = i if i < nx - 1 - i else nx - 1 - i
                if h > half:
                    h = half
                acc = np.float32(0.0)
                for k in range(-h, h + 1):
                    acc += row[i + k] * table[h, half + k]
                tmp[i] = acc
            row[1 : nx - 1] = tmp[1 : nx - 1]
        return
    for i in range(nx):
        col = slab[:, i]
        for j in range(1, ny - 1):
            h = j if j < ny - 1 - j else ny - 1 - j
            if h > half:
                h = half
            acc = np.float32(0.0)
            for k in range(-h, h + 1):
                acc += col[j + k] * table[h, half + k]
            tmp[j] = acc
        col[1 : ny - 1] = tmp[1 : ny - 1]


def _stenfilt_numpy(
    slabs: np.ndarray,
    table: np.ndarray,
    half: int,
    repetitions: int,
) -> np.ndarray:
    """In-place on ``slabs`` ``(n_leading, ny, nx)`` float32."""
    for s in range(slabs.shape[0]):
        slab = slabs[s]
        for _ in range(repetitions):
            _filter_axis_inplace(slab, table, half, axis=1)
            _filter_axis_inplace(slab, table, half, axis=0)
    return slabs


def _stenfilt_mojo(
    slabs: np.ndarray,
    table: np.ndarray,
    half: int,
    repetitions: int,
) -> np.ndarray:
    from aether import _mojo

    work = np.empty(slabs.shape, dtype=np.float32, order="C")
    work[...] = slabs
    fac = np.ascontiguousarray(table, dtype=np.float32).reshape(-1)
    n_leading, ny, nx = (int(work.shape[0]), int(work.shape[1]), int(work.shape[2]))
    _mojo.stenfilt(
        work.reshape(-1),
        fac,
        (n_leading, ny, nx, int(half), int(repetitions)),
    )
    return work


def stenfilt(
    field: np.ndarray,
    weights: Sequence[float],
    *,
    repetitions: int = 1,
) -> np.ndarray:
    """PGSM/Spooki stenfilt — separable weighted mean, X then Y, N passes.

    Parameters
    ----------
    field
        Array with spatial dims last: ``(..., ny, nx)``. float32 or float64.
    weights
        Odd-length stencil (Spooki ``--filter``). Length 1 zeros interiors
        (Fortran empty facteur); corners keep the input.
    repetitions
        Number of full X-then-Y passes (Spooki ``--repetitions``), ≥ 1.

    Returns
    -------
    ndarray
        Same shape as ``field``. float32 in → float32 out; otherwise float64.
        Along each 1-D pass, indices ``0`` and ``n-1`` stay put for that pass
        (Fortran ``I=2..NI-1`` / ``J=2..NJ-1``).
    """
    try:
        npass = int(repetitions)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"repetitions must be an integer ≥ 1; got {repetitions!r}") from exc
    if npass < 1:
        raise ValueError(f"repetitions must be ≥ 1; got {npass}")

    arr = np.asarray(field)
    if arr.ndim < 2:
        raise ValueError(f"stenfilt expects ndim ≥ 2; got shape {arr.shape}")
    ny, nx = int(arr.shape[-2]), int(arr.shape[-1])
    if ny < 1 or nx < 1:
        raise ValueError(f"stenfilt spatial dims must be ≥ 1; got ({ny}, {nx})")

    w = _validate_weights(weights)
    half = int(w.size // 2)
    table = facteur_table(w)

    n_leading = int(np.prod(arr.shape[:-2], dtype=np.int64)) if arr.ndim > 2 else 1
    slabs = np.empty((n_leading, ny, nx), dtype=np.float32, order="C")
    slabs[...] = np.ascontiguousarray(arr).reshape(n_leading, ny, nx)

    choice = _backend()
    if choice in {"mojo", "auto"}:
        try:
            from aether import _mojo

            if _mojo.available() and getattr(_mojo, "stenfilt", None) is not None:
                out = _stenfilt_mojo(slabs, table, half, npass)
            elif choice == "mojo":
                raise RuntimeError("Mojo stenfilt unavailable")
            else:
                out = _stenfilt_numpy(slabs, table, half, npass)
        except Exception:
            if choice == "mojo":
                raise
            out = _stenfilt_numpy(slabs, table, half, npass)
    else:
        out = _stenfilt_numpy(slabs, table, half, npass)

    result = np.ascontiguousarray(out.reshape(arr.shape))
    if arr.dtype == np.float32:
        return result
    if np.issubdtype(arr.dtype, np.floating):
        return np.ascontiguousarray(result, dtype=arr.dtype)
    return np.ascontiguousarray(result, dtype=np.float64)
