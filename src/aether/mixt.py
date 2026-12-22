"""Resolution-adaptive mixt / mixtbc blend (d.cstintrp ``intrp_itfc_mixtlc``).

Build aggregation and stencil weights, then per destination keep aggregation
iff donor count ``>= nwgtb + 1`` (5 for mixt / bilinear, 13 for mixtbc /
bicubic); otherwise use the stencil row.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from aether.constants import MIXT_THRESHOLD

# Fortran ``nwgtb`` then ``nmixt = nwgtb + 1`` (mixt bilin nwgtb=4; mixtbc bicub=12).
MIXTBC_THRESHOLD = 13


def mixt_threshold(method: str) -> int:
    """Return the aggregation donor-count threshold for ``mixt`` / ``mixtbc``."""
    key = str(method).strip().lower()
    if key == "mixtbc":
        return MIXTBC_THRESHOLD
    if key == "mixt":
        return MIXT_THRESHOLD
    raise ValueError(f"unknown mixt method: {method!r}")


def blend_aggregation_stencil(
    aggr_row: np.ndarray,
    aggr_col: np.ndarray,
    aggr_w: np.ndarray,
    sten_row: np.ndarray,
    sten_col: np.ndarray,
    sten_w: np.ndarray,
    *,
    n_dst: int,
    threshold: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge aggregation and stencil COO by per-dest donor count.

    Destinations with ``nnz_aggr >= threshold`` keep aggregation entries;
    otherwise they take stencil entries. Empty both → no entries.
    """
    threshold = int(threshold)
    n_dst = int(n_dst)
    aggr_row = np.asarray(aggr_row, dtype=np.int64)
    aggr_col = np.asarray(aggr_col, dtype=np.int64)
    aggr_w = np.asarray(aggr_w, dtype=np.float64)
    sten_row = np.asarray(sten_row, dtype=np.int64)
    sten_col = np.asarray(sten_col, dtype=np.int64)
    sten_w = np.asarray(sten_w, dtype=np.float64)

    counts = (
        np.bincount(aggr_row, minlength=n_dst)
        if aggr_row.size
        else np.zeros(n_dst, dtype=np.int64)
    )
    use_aggr = counts >= threshold

    parts_r: list[np.ndarray] = []
    parts_c: list[np.ndarray] = []
    parts_w: list[np.ndarray] = []

    if aggr_row.size:
        keep = use_aggr[aggr_row]
        if np.any(keep):
            parts_r.append(aggr_row[keep])
            parts_c.append(aggr_col[keep])
            parts_w.append(aggr_w[keep])

    if sten_row.size:
        keep = ~use_aggr[sten_row]
        if np.any(keep):
            parts_r.append(sten_row[keep])
            parts_c.append(sten_col[keep])
            parts_w.append(sten_w[keep])

    if not parts_r:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.float64),
        )
    return (
        np.concatenate(parts_r),
        np.concatenate(parts_c),
        np.concatenate(parts_w),
    )
