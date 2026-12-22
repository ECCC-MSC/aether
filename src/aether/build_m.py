"""M-TIN (unstructured triangle) weight builders."""

from __future__ import annotations

from typing import Optional

import numpy as np

from aether.bary import bary_get
from aether.errors import ExtrapAbort, MethodError
from aether.grid import Grid
from aether.methods import Extrap, Method
from aether.rpn_grids import wrap_longitude
from aether.weights import Weights

_M_STENCIL_OK = frozenset(
    {
        Method.NEAREST,
        Method.LINEAR,
        Method.BILINEAR,
        Method.CUBIC,
        Method.SUBNEAREST,
        Method.SUBLINEAR,
    }
)


def _node_to_tris(idx: np.ndarray, n_nodes: int) -> list:
    """Map node → list of triangle indices that include it."""
    lists: list = [[] for _ in range(n_nodes)]
    for t, (a, b, c) in enumerate(idx):
        lists[int(a)].append(t)
        lists[int(b)].append(t)
        lists[int(c)].append(t)
    return lists


def build_m_weights(
    src: Grid,
    dst: Grid,
    method: Method,
    *,
    extrap: Extrap,
    extrap_value: float,
    **_ignored,
) -> Weights:
    """TIN nearest / linear via KD seed + georef-style barycentric weights."""
    from scipy.spatial import cKDTree

    from aether.grids._common import kd_workers

    if method not in _M_STENCIL_OK:
        raise MethodError(
            f"M-grid (TIN) does not support method {method.value!r} "
            "(use nearest, linear, or cubic)",
            method=method.value,
            grtyp="M",
        )
    idx = src.attrs.get("idx")
    if idx is None:
        raise MethodError(
            "M-grid missing attrs['idx'] connectivity (n_tri, 3)",
            method=method.value,
            grtyp="M",
        )
    tri = np.asarray(idx, dtype=np.int64)
    if tri.ndim != 2 or tri.shape[1] != 3:
        raise MethodError(
            f"M-grid idx must be (n_tri, 3); got {tri.shape}",
            method=method.value,
            grtyp="M",
        )

    node_lon = wrap_longitude(np.asarray(src.lon, dtype=np.float64)).ravel()
    node_lat = np.asarray(src.lat, dtype=np.float64).ravel()
    n_nodes = int(node_lon.size)
    n_src = int(src.size)
    if n_src != n_nodes:
        raise MethodError(
            f"M-grid size {n_src} != n_nodes {n_nodes}",
            method=method.value,
            grtyp="M",
        )
    n_dst = int(dst.size)
    q_lon = wrap_longitude(np.asarray(dst.lon, dtype=np.float64)).ravel()
    q_lat = np.asarray(dst.lat, dtype=np.float64).ravel()
    if q_lon.size != n_dst:
        raise MethodError("dst lon/lat size mismatch", method=method.value)

    node_tris = _node_to_tris(tri, n_nodes)
    pts = np.column_stack([node_lon, node_lat])
    tree = cKDTree(pts)
    # Seed with a few nearest nodes so we still find the triangle near edges.
    k = min(8, n_nodes)
    nw = kd_workers()
    _, nn = tree.query(np.column_stack([q_lon, q_lat]), k=k, workers=nw)
    if k == 1:
        nn = nn.reshape(-1, 1)

    nearest_mode = method in {Method.NEAREST, Method.SUBNEAREST}
    # CUBIC on M matches georef GeoRef_InterpGridM (barycentric linear).
    linear_mode = method in {
        Method.LINEAR,
        Method.BILINEAR,
        Method.SUBLINEAR,
        Method.CUBIC,
    }
    rows: list = []
    cols: list = []
    wts: list = []
    miss = 0

    for d in range(n_dst):
        found: Optional[tuple] = None
        seen: set = set()
        for seed in np.atleast_1d(nn[d]):
            seed = int(seed)
            for t in node_tris[seed]:
                if t in seen:
                    continue
                seen.add(t)
                i0, i1, i2 = (int(tri[t, 0]), int(tri[t, 1]), int(tri[t, 2]))
                bary = bary_get(
                    float(q_lon[d]),
                    float(q_lat[d]),
                    float(node_lon[i0]),
                    float(node_lat[i0]),
                    float(node_lon[i1]),
                    float(node_lat[i1]),
                    float(node_lon[i2]),
                    float(node_lat[i2]),
                )
                if bary is not None:
                    found = (i0, i1, i2, bary)
                    break
            if found is not None:
                break

        if found is None:
            miss += 1
            continue
        i0, i1, i2, (b0, b1, b2) = found
        if nearest_mode:
            # Bary_Nearest: pick vertex with largest weight
            if b0 >= b1 and b0 >= b2:
                rows.append(d)
                cols.append(i0)
                wts.append(1.0)
            elif b1 >= b2:
                rows.append(d)
                cols.append(i1)
                wts.append(1.0)
            else:
                rows.append(d)
                cols.append(i2)
                wts.append(1.0)
        elif linear_mode:
            rows.extend((d, d, d))
            cols.extend((i0, i1, i2))
            wts.extend((b0, b1, b2))
        else:
            raise MethodError(
                f"M-grid unsupported method {method.value!r}",
                method=method.value,
                grtyp="M",
            )

    if miss and extrap == Extrap.ABORT:
        raise ExtrapAbort(
            f"M-grid: {miss} destination points outside TIN",
            method=method.value,
        )

    meta = {
        "src": src.fingerprint(),
        "dst": dst.fingerprint(),
        "extrap": extrap.value,
        "extrap_value": extrap_value,
        "backend": "m_tin_barycentric",
        "n_miss": miss,
    }
    if method is Method.CUBIC:
        meta["approx"] = "linear_bary_on_tin"

    return Weights(
        row=np.asarray(rows, dtype=np.int64),
        col=np.asarray(cols, dtype=np.int64),
        weight=np.asarray(wts, dtype=np.float64),
        n_src=n_src,
        n_dst=n_dst,
        method=method.value,
        meta=meta,
    )


# Private name retained for method_registry / build facade re-exports.
_build_m_weights = build_m_weights
