"""Isolines via marching squares in native (i, j); geography from Grid.xy_to_ll."""

from __future__ import annotations

import logging
import os
from collections import defaultdict
from typing import Optional

import numpy as np
import xarray as xr

from aether._field2d import field_yx, finite_mask, grid_from_field, horizontal_dims
from aether.errors import GridError

logger = logging.getLogger(__name__)

_SW, _SE, _NE, _NW = 1, 2, 4, 8
# edges: 0 bottom, 1 right, 2 top, 3 left
_CASE_EDGES: dict[int, tuple[tuple[int, int], ...]] = {
    1: ((3, 0),),
    2: ((0, 1),),
    3: ((3, 1),),
    4: ((1, 2),),
    6: ((0, 2),),
    7: ((3, 2),),
    8: ((3, 2),),
    9: ((0, 2),),
    11: ((1, 2),),
    12: ((3, 1),),
    13: ((0, 1),),
    14: ((3, 0),),
}


def _empty() -> xr.Dataset:
    z64 = np.zeros(0, dtype=np.float64)
    return xr.Dataset(
        {
            "level": ("n_lines", z64.copy()),
            "closed": ("n_lines", np.zeros(0, dtype=np.uint8)),
            "offsets": ("n_off", np.zeros(1, dtype=np.int32)),
            "lon": ("n_vert", z64.copy()),
            "lat": ("n_vert", z64.copy()),
            "i": ("n_vert", z64.copy()),
            "j": ("n_vert", z64.copy()),
        }
    )


def _interp_t(va: np.ndarray, vb: np.ndarray, lev: float) -> np.ndarray:
    den = vb - va
    t = np.empty(va.shape, dtype=np.float64)
    tiny = np.abs(den) < 1e-20
    t[tiny] = 0.5
    t[~tiny] = (lev - va[~tiny]) / den[~tiny]
    return np.clip(t, 0.0, 1.0)


def _edge_points(
    edge: int,
    tbot: np.ndarray,
    trgt: np.ndarray,
    ttop: np.ndarray,
    tlft: np.ndarray,
    i0: np.ndarray,
    j0: np.ndarray,
    di_east: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Fractional (i, j) on one quad edge. ``di_east`` is 1 or (for wrap) ``nx-(nx-1)=1`` still 1;
    wrap uses ``i_east = i0 + di_east`` with ``i0 = nx-1`` and ``di_east = 1`` so i goes to nx.
    """
    i1 = i0 + di_east
    if edge == 0:
        return i0 + tbot * di_east, j0
    if edge == 1:
        return i1, j0 + trgt
    if edge == 2:
        return i0 + ttop * di_east, j0 + 1.0
    return i0, j0 + tlft


def _quad_segments(
    v00: np.ndarray,
    v10: np.ndarray,
    v11: np.ndarray,
    v01: np.ndarray,
    valid: np.ndarray,
    lev: float,
    i0: np.ndarray,
    j0: np.ndarray,
    di_east: float,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    bits = np.zeros(v00.shape, dtype=np.uint8)
    bits |= np.where(valid & (v00 >= lev), _SW, 0).astype(np.uint8)
    bits |= np.where(valid & (v10 >= lev), _SE, 0).astype(np.uint8)
    bits |= np.where(valid & (v11 >= lev), _NE, 0).astype(np.uint8)
    bits |= np.where(valid & (v01 >= lev), _NW, 0).astype(np.uint8)
    tbot = _interp_t(v00, v10, lev)
    trgt = _interp_t(v10, v11, lev)
    ttop = _interp_t(v01, v11, lev)
    tlft = _interp_t(v00, v01, lev)
    mean = 0.25 * (v00 + v10 + v11 + v01)
    segs: list[tuple[tuple[float, float], tuple[float, float]]] = []

    def add(mask: np.ndarray, e0: int, e1: int) -> None:
        if not np.any(mask):
            return
        xa, ya = _edge_points(e0, tbot, trgt, ttop, tlft, i0, j0, di_east)
        xb, yb = _edge_points(e1, tbot, trgt, ttop, tlft, i0, j0, di_east)
        for xa1, ya1, xb1, yb1 in zip(xa[mask], ya[mask], xb[mask], yb[mask]):
            segs.append(((float(xa1), float(ya1)), (float(xb1), float(yb1))))

    for case, pairs in _CASE_EDGES.items():
        m = valid & (bits == case)
        for e0, e1 in pairs:
            add(m, e0, e1)

    m5 = valid & (bits == 5)
    if np.any(m5):
        hi = m5 & (mean >= lev)
        lo = m5 & (mean < lev)
        add(hi, 3, 0)
        add(hi, 1, 2)
        add(lo, 0, 1)
        add(lo, 3, 2)
    m10 = valid & (bits == 10)
    if np.any(m10):
        hi = m10 & (mean >= lev)
        lo = m10 & (mean < lev)
        add(hi, 0, 1)
        add(hi, 3, 2)
        add(lo, 3, 0)
        add(lo, 1, 2)
    return segs


def isolines_segments_numpy(
    z: np.ndarray,
    levels: np.ndarray,
    periodic: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Packed marching-squares segments ``(i0, j0, i1, j1, level_idx)``."""
    ny, nx = z.shape
    lev = np.asarray(levels, dtype=np.float64).reshape(-1)
    empty_f = np.zeros(0, dtype=np.float64)
    empty_i = np.zeros(0, dtype=np.int32)
    if ny < 2 or nx < 2 or lev.size < 1:
        return empty_f, empty_f, empty_f, empty_f, empty_i
    ok = np.isfinite(z)
    i0g, j0g = np.meshgrid(
        np.arange(nx - 1, dtype=np.float64),
        np.arange(ny - 1, dtype=np.float64),
        indexing="xy",
    )
    v00 = z[:-1, :-1]
    v10 = z[:-1, 1:]
    v11 = z[1:, 1:]
    v01 = z[1:, :-1]
    valid = ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, 1:] & ok[1:, :-1]
    wrap_ready = bool(periodic) and nx >= 2
    if wrap_ready:
        w00 = z[:-1, -1]
        w10 = z[:-1, 0]
        w11 = z[1:, 0]
        w01 = z[1:, -1]
        wvalid = ok[:-1, -1] & ok[:-1, 0] & ok[1:, 0] & ok[1:, -1]
        wi0 = np.full(ny - 1, float(nx - 1))
        wj0 = np.arange(ny - 1, dtype=np.float64)
    i0s: list[float] = []
    j0s: list[float] = []
    i1s: list[float] = []
    j1s: list[float] = []
    lis: list[int] = []
    for ilev, lev_v in enumerate(lev.tolist()):
        segs = _quad_segments(v00, v10, v11, v01, valid, float(lev_v), i0g, j0g, 1.0)
        if wrap_ready:
            segs.extend(
                _quad_segments(
                    w00, w10, w11, w01, wvalid, float(lev_v), wi0, wj0, 1.0
                )
            )
        for a, b in segs:
            i0s.append(float(a[0]))
            j0s.append(float(a[1]))
            i1s.append(float(b[0]))
            j1s.append(float(b[1]))
            lis.append(int(ilev))
    if not i0s:
        return empty_f, empty_f, empty_f, empty_f, empty_i
    return (
        np.asarray(i0s, dtype=np.float64),
        np.asarray(j0s, dtype=np.float64),
        np.asarray(i1s, dtype=np.float64),
        np.asarray(j1s, dtype=np.float64),
        np.asarray(lis, dtype=np.int32),
    )


def _isoline_backend() -> str:
    choice = os.environ.get("AETHER_ISOLINE_BACKEND", "mojo").strip().lower()
    if choice in {"numpy", "mojo"}:
        return choice
    if choice in {"", "auto"}:
        return "mojo"
    logger.debug("Unknown AETHER_ISOLINE_BACKEND=%r; using NumPy", choice)
    return "numpy"


def _isolines_segments_batch(
    z: np.ndarray, levels: np.ndarray, periodic: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    want = _isoline_backend()
    if want == "mojo":
        try:
            from aether import _mojo

            mod = _mojo._load() if _mojo.available() else None
            if mod is not None and hasattr(mod, "isolines_segments"):
                return _mojo.isolines_segments(z, levels, bool(periodic))
            logger.debug("AETHER_ISOLINE_BACKEND=mojo but kernel unavailable; NumPy")
        except Exception as exc:  # noqa: BLE001 — fall back to NumPy
            logger.debug("Mojo isolines_segments failed (%s); using NumPy", exc)
    return isolines_segments_numpy(z, levels, periodic)


def _packed_to_segs(
    i0: np.ndarray,
    j0: np.ndarray,
    i1: np.ndarray,
    j1: np.ndarray,
    li: np.ndarray,
    ilev: int,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    m = li == ilev
    if not np.any(m):
        return []
    return [
        ((float(a), float(b)), (float(c), float(d)))
        for a, b, c, d in zip(i0[m], j0[m], i1[m], j1[m])
    ]


def _key(p: tuple[float, float], nx: int, periodic: bool) -> tuple[int, int]:
    i, j = p
    if periodic:
        i = i % nx
    return (int(round(i * 1e6)), int(round(j * 1e6)))


def _walk_adj(
    adj: dict[tuple[int, int], list[tuple[int, int]]],
    xy: dict[tuple[int, int], tuple[float, float]],
) -> list[tuple[np.ndarray, np.ndarray, bool]]:
    def pop_nb(k: tuple[int, int]) -> tuple[int, int] | None:
        nbs = adj[k]
        while nbs:
            p = nbs.pop()
            try:
                adj[p].remove(k)
            except ValueError:
                continue
            return p
        return None

    starts = [k for k, nbs in adj.items() if nbs]
    degree = {k: len(nbs) for k, nbs in adj.items()}
    open_starts = [k for k in starts if degree.get(k, 0) % 2 == 1]
    order = open_starts + [k for k in starts if k not in open_starts]
    seen_start: set[tuple[int, int]] = set()
    lines: list[tuple[np.ndarray, np.ndarray, bool]] = []
    for start in order:
        if not adj[start]:
            continue
        if start in seen_start and degree.get(start, 0) % 2 == 1:
            continue
        path = [start]
        seen_start.add(start)
        cur = start
        while True:
            nxt = pop_nb(cur)
            if nxt is None:
                break
            path.append(nxt)
            cur = nxt
            if cur == start and len(path) > 2:
                break
        if len(path) < 2:
            continue
        closed = path[0] == path[-1] and len(path) > 2
        pts = np.array([xy[k] for k in path], dtype=np.float64)
        lines.append((pts[:, 0], pts[:, 1], closed))
    return lines


def _link(
    segments: list[tuple[tuple[float, float], tuple[float, float]]],
    nx: int,
    periodic: bool,
) -> list[tuple[np.ndarray, np.ndarray, bool]]:
    adj: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    xy: dict[tuple[int, int], tuple[float, float]] = {}
    for a, b in segments:
        ka, kb = _key(a, nx, periodic), _key(b, nx, periodic)
        if ka == kb:
            continue
        adj[ka].append(kb)
        adj[kb].append(ka)
        xy[ka] = a
        xy[kb] = b
    return _walk_adj(adj, xy)


def _pack_ij_keys(ki: np.ndarray, kj: np.ndarray) -> np.ndarray:
    """Pack quantized (i, j) into int64 (32 + 32 bits)."""
    return (ki.astype(np.int64) << 32) | (kj.astype(np.int64) & np.int64(0xFFFFFFFF))


def _link_packed(
    i0: np.ndarray,
    j0: np.ndarray,
    i1: np.ndarray,
    j1: np.ndarray,
    nx: int,
    periodic: bool,
) -> list[tuple[np.ndarray, np.ndarray, bool]]:
    """Degree-2 chain walk on integer vertex ids (GDAL-style, no tuple dict)."""
    i0 = np.asarray(i0, dtype=np.float64).reshape(-1)
    j0 = np.asarray(j0, dtype=np.float64).reshape(-1)
    i1 = np.asarray(i1, dtype=np.float64).reshape(-1)
    j1 = np.asarray(j1, dtype=np.float64).reshape(-1)
    nseg = int(i0.size)
    if nseg == 0:
        return []
    ia = np.mod(i0, nx) if periodic else i0
    ib = np.mod(i1, nx) if periodic else i1
    ka = np.round(ia * 1e6).astype(np.int64)
    kb = np.round(j0 * 1e6).astype(np.int64)
    kc = np.round(ib * 1e6).astype(np.int64)
    kd = np.round(j1 * 1e6).astype(np.int64)
    keep = ~((ka == kc) & (kb == kd))
    if not np.any(keep):
        return []
    if not np.all(keep):
        i0, j0, i1, j1 = i0[keep], j0[keep], i1[keep], j1[keep]
        ka, kb, kc, kd = ka[keep], kb[keep], kc[keep], kd[keep]
    nseg = int(ka.size)
    keys = np.empty(nseg * 2, dtype=np.int64)
    keys[:nseg] = _pack_ij_keys(ka, kb)
    keys[nseg:] = _pack_ij_keys(kc, kd)
    _uniq, inv = np.unique(keys, return_inverse=True)
    u0 = inv[:nseg].astype(np.int32, copy=False)
    u1 = inv[nseg:].astype(np.int32, copy=False)
    nvert = int(_uniq.size)
    xi = np.empty(nvert, dtype=np.float64)
    yj = np.empty(nvert, dtype=np.float64)
    xi[u0] = i0
    yj[u0] = j0
    xi[u1] = i1
    yj[u1] = j1
    a0 = np.full(nvert, -1, dtype=np.int32)
    a1 = np.full(nvert, -1, dtype=np.int32)
    extra: dict[int, list[int]] = {}
    deg = np.zeros(nvert, dtype=np.int32)

    def add_nb(u: int, v: int) -> None:
        if a0[u] < 0:
            a0[u] = v
        elif a1[u] < 0:
            a1[u] = v
        else:
            extra.setdefault(u, []).append(v)
        deg[u] += 1

    for t in range(nseg):
        ua = int(u0[t])
        ub = int(u1[t])
        if ua == ub:
            continue
        add_nb(ua, ub)
        add_nb(ub, ua)

    def unlink(v: int, u: int) -> None:
        if int(a0[v]) == u:
            a0[v] = a1[v]
            a1[v] = -1
            return
        if int(a1[v]) == u:
            a1[v] = -1
            return
        xs = extra.get(v)
        if xs:
            try:
                xs.remove(u)
            except ValueError:
                return

    def pop_nb(u: int) -> int | None:
        if a0[u] >= 0:
            v = int(a0[u])
            a0[u] = a1[u]
            a1[u] = -1
            unlink(v, u)
            return v
        xs = extra.get(u)
        if xs:
            v = xs.pop()
            unlink(v, u)
            return v
        return None

    def has_nb(u: int) -> bool:
        return a0[u] >= 0 or bool(extra.get(u))

    odd = np.nonzero((deg > 0) & (deg % 2 == 1))[0]
    even = np.nonzero((deg > 0) & (deg % 2 == 0))[0]
    order = np.concatenate([odd, even]) if odd.size or even.size else np.zeros(0, dtype=np.int64)
    seen_odd: set[int] = set()
    lines: list[tuple[np.ndarray, np.ndarray, bool]] = []
    for start in order.tolist():
        su = int(start)
        if not has_nb(su):
            continue
        odd_start = int(deg[su]) % 2 == 1
        if odd_start and su in seen_odd:
            continue
        path = [su]
        if odd_start:
            seen_odd.add(su)
        cur = su
        while True:
            nxt = pop_nb(cur)
            if nxt is None:
                break
            path.append(nxt)
            cur = nxt
            if cur == su and len(path) > 2:
                break
        if len(path) < 2:
            continue
        closed = path[0] == path[-1] and len(path) > 2
        pv = np.asarray(path, dtype=np.int64)
        lines.append((xi[pv], yj[pv], closed))
    return lines


def _perp_dist(pts: np.ndarray, a: int, b: int) -> tuple[int, float]:
    ab = pts[b] - pts[a]
    lab = float(np.hypot(ab[0], ab[1]))
    if lab < 1e-15 or b - a <= 1:
        return a, 0.0
    w = pts[a + 1 : b] - pts[a]
    cross = np.abs(w[:, 0] * ab[1] - w[:, 1] * ab[0]) / lab
    k = int(np.argmax(cross))
    return a + 1 + k, float(cross[k])


def _dp_keep(pts: np.ndarray, eps: float) -> np.ndarray:
    n = pts.shape[0]
    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        mid, d = _perp_dist(pts, a, b)
        if d > eps:
            keep[mid] = True
            stack.append((a, mid))
            stack.append((mid, b))
    return keep


def _simplify(
    i: np.ndarray, j: np.ndarray, *, closed: bool, eps: float
) -> tuple[np.ndarray, np.ndarray]:
    if eps <= 0.0 or i.size < 3:
        return i, j
    pts = np.column_stack((i, j))
    keep = _dp_keep(pts, eps)
    out = pts[keep]
    if closed:
        if out.shape[0] < 4:
            return i, j
        if not np.allclose(out[0], out[-1]):
            out = np.vstack((out, out[0]))
    elif out.shape[0] < 2:
        return i, j
    return out[:, 0], out[:, 1]


def isolines(
    da: xr.DataArray,
    levels: np.ndarray | list[float],
    *,
    x_dim: Optional[str] = None,
    y_dim: Optional[str] = None,
    lon_periodic: Optional[bool] = None,
    simplify: Optional[float] = 0.35,
) -> xr.Dataset:
    """Marching-squares isolines in native (i, j).

    Geography comes from :meth:`Grid.xy_to_ll` (no lon/lat mesh). Polylines are
    **not** split at the dateline; the map client should split ``|Δlon| > 180``.
    ``simplify`` is Douglas–Peucker tolerance in grid cells (0 or None disables).
    """
    if not isinstance(da, xr.DataArray):
        raise GridError("isolines expects a DataArray")
    x_dim, y_dim = horizontal_dims(da, x_dim, y_dim)
    z = field_yx(da, x_dim, y_dim)
    ny, nx = int(z.shape[0]), int(z.shape[1])
    if ny < 2 or nx < 2:
        raise GridError("isolines need at least a 2×2 field", shape=(ny, nx))
    lev = np.asarray(levels, dtype=np.float64).reshape(-1)
    if lev.size < 1:
        return _empty()
    if not np.all(np.isfinite(lev)):
        raise GridError("levels must be finite")
    if lev.size >= 2 and not np.all(np.diff(lev) > 0.0):
        raise GridError("levels must be strictly increasing")
    grid = grid_from_field(da)
    periodic = bool(grid.lon_periodic()) if lon_periodic is None else bool(lon_periodic)
    simplify_eps = -1.0 if simplify is None else float(simplify)
    zc = np.where(finite_mask(z), z, np.nan)

    line_levels: list[float] = []
    line_closed: list[int] = []
    all_i: list[np.ndarray] = []
    all_j: list[np.ndarray] = []

    i0a, j0a, i1a, j1a, li = _isolines_segments_batch(zc, lev, periodic)
    for ilev, lev_v in enumerate(lev.tolist()):
        m = li == int(ilev)
        for ii_line, jj_line, closed in _link_packed(
            i0a[m], j0a[m], i1a[m], j1a[m], nx, periodic
        ):
            ii_s, jj_s = _simplify(ii_line, jj_line, closed=closed, eps=simplify_eps)
            if periodic:
                ii_s = np.mod(ii_s, nx)
            line_levels.append(float(lev_v))
            line_closed.append(1 if closed else 0)
            all_i.append(np.asarray(ii_s, dtype=np.float64))
            all_j.append(np.asarray(jj_s, dtype=np.float64))

    n_lines = len(line_levels)
    if n_lines == 0:
        return _empty()
    offsets = np.zeros(n_lines + 1, dtype=np.int32)
    for k, arr in enumerate(all_i):
        offsets[k + 1] = offsets[k] + arr.size
    i_cat = np.concatenate(all_i)
    j_cat = np.concatenate(all_j)
    lon, lat = grid.xy_to_ll(i_cat, j_cat)
    lon = np.asarray(lon, dtype=np.float64).reshape(-1)
    lat = np.asarray(lat, dtype=np.float64).reshape(-1)
    return xr.Dataset(
        {
            "level": ("n_lines", np.asarray(line_levels, dtype=np.float64)),
            "closed": ("n_lines", np.asarray(line_closed, dtype=np.uint8)),
            "offsets": ("n_off", offsets),
            "lon": ("n_vert", lon),
            "lat": ("n_vert", lat),
            "i": ("n_vert", i_cat),
            "j": ("n_vert", j_cat),
        }
    )
