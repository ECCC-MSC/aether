"""Index-box ocean aggregation (d.cstintrp ``caggrt`` / ``nwgt`` / ``naggrmax``).

Reverse-locate each wet source onto the nearest destination index, then
contribute that source to every dest in the Chebyshev square of radius
``R = max(nwgt - 1, 0)`` (Fortran ``nadis``). Equal weights, row-normalize;
cap donors per dest at ``naggrmax``.

Distinct from spherical area-overlap ``conservative``.
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import numpy as np

from aether.constants import MOJO_STENCIL_MIN_DST, NAGGRMAX_DEFAULT
from aether.grid import Grid
from aether.ocean_bdy import OceanBdy, ocean_neighbor
from aether.vectorized import fortran_nint

logger = logging.getLogger(__name__)

# Set by :func:`build_aggregation_coo` to the backend that produced the COO.
last_backend: str = "numpy_aggregation"


def chebyshev_radius(nwgt: int) -> int:
    """Fortran ``nadis = max(nwgt-1, 0)`` — ``nwgt`` 0 and 1 both give ``R=0``."""
    return max(int(nwgt) - 1, 0)


def _nbdy_code(nbdy: str) -> int:
    key = str(nbdy).strip().upper()
    if key == "T":
        return 1
    if key == "F":
        return 2
    if key == "N":
        return 3
    return 0


def _use_mojo_aggregation(n_dst: int) -> bool:
    """Whether to build aggregation COO in Mojo (``AETHER_BUILD_BACKEND``)."""
    choice = os.environ.get("AETHER_BUILD_BACKEND", "auto").strip().lower()
    if choice == "numpy":
        return False

    from aether import _mojo

    if not _mojo.available():
        return False
    mod = _mojo._load()
    if mod is None or not hasattr(mod, "build_aggregation_coo"):
        return False
    if choice == "mojo":
        return True
    return int(n_dst) >= MOJO_STENCIL_MIN_DST


def _build_aggregation_coo_numpy(
    fx: np.ndarray,
    fy: np.ndarray,
    *,
    nx_s: int,
    ny_s: int,
    nx_d: int,
    ny_d: int,
    R: int,
    naggrmax: int,
    wet: Optional[np.ndarray],
    dst_bdy: Optional[OceanBdy],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """NumPy/Python reference: per-dest lists + sets."""
    n_dst = ny_d * nx_d
    use_bdy = dst_bdy is not None and dst_bdy.active
    donors: list[list[int]] = [[] for _ in range(n_dst)]
    seen: list[set[int]] = [set() for _ in range(n_dst)]

    for js in range(ny_s):
        for is_ in range(nx_s):
            if wet is not None and not wet[js, is_]:
                continue
            xd = float(fx[js, is_])
            yd = float(fy[js, is_])
            if not (np.isfinite(xd) and np.isfinite(yd)):
                continue
            icl = int(fortran_nint(xd))
            jcl = int(fortran_nint(yd))
            if icl < 0 or icl >= nx_d or jcl < 0 or jcl >= ny_d:
                continue

            src_flat = js * nx_s + is_
            for dj in range(-R, R + 1):
                for di in range(-R, R + 1):
                    if use_bdy:
                        id_, jd = ocean_neighbor(
                            icl, jcl, di, dj, nx_d, ny_d, dst_bdy
                        )
                    else:
                        id_ = icl + di
                        jd = jcl + dj
                        if id_ < 0 or id_ >= nx_d or jd < 0 or jd >= ny_d:
                            continue
                    dst_flat = jd * nx_d + id_
                    bucket = donors[dst_flat]
                    if len(bucket) >= naggrmax:
                        continue
                    if src_flat in seen[dst_flat]:
                        continue
                    seen[dst_flat].add(src_flat)
                    bucket.append(src_flat)

    rows: list[int] = []
    cols: list[int] = []
    wts: list[float] = []
    for dst_flat, bucket in enumerate(donors):
        n = len(bucket)
        if n == 0:
            continue
        w = 1.0 / float(n)
        for c in bucket:
            rows.append(dst_flat)
            cols.append(c)
            wts.append(w)

    return (
        np.asarray(rows, dtype=np.int64),
        np.asarray(cols, dtype=np.int64),
        np.asarray(wts, dtype=np.float64),
    )


def build_aggregation_coo(
    src: Grid,
    dst: Grid,
    *,
    nwgt: int = 0,
    naggrmax: int = NAGGRMAX_DEFAULT,
    src_valid: Optional[np.ndarray] = None,
    dst_bdy: Optional[OceanBdy] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build equal-weight aggregation COO ``(row, col, weight)``.

    Parameters
    ----------
    nwgt
        Aggregation half-width parameter (Fortran). Radius is
        ``max(nwgt - 1, 0)``.
    naggrmax
        Max donors retained per destination (truncate then renorm).
    src_valid
        Optional wet mask shaped ``(ny, nx)`` or flat ``n_src`` (True = wet).
    dst_bdy
        Optional destination ocean topology for Chebyshev walks.
    """
    global last_backend

    R = chebyshev_radius(nwgt)
    naggrmax = max(1, int(naggrmax))
    ny_s, nx_s = int(src.ny), int(src.nx)
    ny_d, nx_d = int(dst.ny), int(dst.nx)
    n_dst = ny_d * nx_d

    wet: Optional[np.ndarray] = None
    if src_valid is not None:
        wet = np.asarray(src_valid, dtype=np.bool_).reshape(ny_s, nx_s)

    fx, fy = dst.ll_to_xy(src.lon, src.lat)
    fx = np.asarray(fx, dtype=np.float64).reshape(ny_s, nx_s)
    fy = np.asarray(fy, dtype=np.float64).reshape(ny_s, nx_s)

    if _use_mojo_aggregation(n_dst):
        from aether import _mojo

        try:
            use_bdy = dst_bdy is not None and dst_bdy.active
            if use_bdy:
                webdy = int(bool(dst_bdy.webdy))
                werepeat = int(dst_bdy.werepeat)
                nrepeat = int(dst_bdy.nrepeat)
                nbdy = _nbdy_code(dst_bdy.nbdy)
            else:
                webdy = werepeat = nrepeat = nbdy = 0
            meta = (
                nx_d,
                ny_d,
                nx_s,
                ny_s,
                R,
                naggrmax,
                webdy,
                werepeat,
                nrepeat,
                nbdy,
            )
            wet_u8 = None if wet is None else wet.astype(np.uint8, copy=False)
            rows, cols, wts = _mojo.build_aggregation(fx, fy, wet_u8, meta)
            last_backend = "mojo_aggregation"
            return rows, cols, wts
        except Exception:
            logger.debug("Mojo aggregation build failed; using NumPy", exc_info=True)

    last_backend = "numpy_aggregation"
    return _build_aggregation_coo_numpy(
        fx,
        fy,
        nx_s=nx_s,
        ny_s=ny_s,
        nx_d=nx_d,
        ny_d=ny_d,
        R=R,
        naggrmax=naggrmax,
        wet=wet,
        dst_bdy=dst_bdy,
    )
