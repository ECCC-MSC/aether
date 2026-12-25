"""U — Yin-Yang (stitch via ``Regridder.from_yin_yang``; panel-aware remap)."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from aether.grids.protocol import BaseGridHandler
from aether.registry import register


@register("U")
class UHandler(BaseGridHandler):
    grtyp = "U"
    _family = "yin-yang"

    def from_rpn(self, ni: int, nj: int, **kwargs: Any):
        raise NotImplementedError("U-grid: use Regridder.from_yin_yang with subgrids")


def unwrap_lon_rows(prlon: np.ndarray) -> np.ndarray:
    """Row-wise continuous unwrap of rotated longitudes (vectorized)."""
    prlon = np.asarray(prlon, dtype=np.float64)
    if prlon.ndim != 2 or prlon.size == 0:
        return prlon.copy()
    out = np.empty_like(prlon, dtype=np.float64)
    out[0] = np.rad2deg(np.unwrap(np.deg2rad(prlon[0])))
    for j in range(1, prlon.shape[0]):
        row = np.rad2deg(np.unwrap(np.deg2rad(prlon[j])))
        row = row + 360.0 * np.round((out[j - 1, 0] - row[0]) / 360.0)
        out[j] = row
    return out


def panel_footprint_mask(
    panel_lon: np.ndarray,
    panel_lat: np.ndarray,
    dst_lon: np.ndarray,
    dst_lat: np.ndarray,
    pole: Sequence[float] | None,
) -> np.ndarray:
    """True where dest points lie inside a U panel's native footprint."""
    from aether.rpn_grids import geographic_to_rotated_egrid

    if pole is not None and len(pole) == 4:
        xlat1, xlon1, xlat2, xlon2 = (float(v) for v in pole)
        prlat, prlon = geographic_to_rotated_egrid(xlat1, xlon1, xlat2, xlon2, panel_lat, panel_lon)
        drlat, drlon = geographic_to_rotated_egrid(xlat1, xlon1, xlat2, xlon2, dst_lat, dst_lon)
        prlon = unwrap_lon_rows(prlon)
        center = 0.5 * (float(np.nanmin(prlon)) + float(np.nanmax(prlon)))
        prlon = prlon - center
        drlon = drlon - 360.0 * np.round((drlon - center) / 360.0) - center
        pad_x = 0.02 * max(float(np.nanmax(prlon) - np.nanmin(prlon)), 1.0)
        pad_y = 0.02 * max(float(np.nanmax(prlat) - np.nanmin(prlat)), 1.0)
        return (
            (drlon >= float(np.nanmin(prlon)) - pad_x)
            & (drlon <= float(np.nanmax(prlon)) + pad_x)
            & (drlat >= float(np.nanmin(prlat)) - pad_y)
            & (drlat <= float(np.nanmax(prlat)) + pad_y)
        )

    from scipy.spatial import cKDTree

    from aether.grids._common import kd_workers

    nw = kd_workers()
    src = np.column_stack([np.deg2rad(panel_lon.ravel()), np.deg2rad(panel_lat.ravel())])
    step = max(panel_lon.size // 50_000, 1)
    tree = cKDTree(src[::step])
    nn, _ = tree.query(src[:: step * 3 if step > 1 else 1], k=2, workers=nw)
    spacing = float(np.median(nn[:, 1])) if nn.ndim == 2 else float(np.median(nn))
    q = np.column_stack([np.deg2rad(dst_lon.ravel()), np.deg2rad(dst_lat.ravel())])
    dist, _ = tree.query(q, k=1, workers=nw)
    return (dist <= 2.5 * max(spacing, 1e-4)).reshape(dst_lon.shape)


def y_panel_from_u(
    lon: np.ndarray,
    lat: np.ndarray,
    base_attrs: Mapping[str, Any],
    pole: Sequence[float] | None,
):
    """Build a Y panel Grid; attach rotated axes when ``pole`` is known."""
    from aether.grid import Grid
    from aether.rpn_grids import geographic_to_rotated_egrid

    attrs = dict(base_attrs)
    x_axis = y_axis = None
    if pole is not None and len(pole) == 4:
        xlat1, xlon1, xlat2, xlon2 = (float(v) for v in pole)
        attrs["xlat1"] = xlat1
        attrs["xlon1"] = xlon1
        attrs["xlat2"] = xlat2
        attrs["xlon2"] = xlon2
        attrs["panel_pole"] = (xlat1, xlon1, xlat2, xlon2)
        rlat, rlon = geographic_to_rotated_egrid(xlat1, xlon1, xlat2, xlon2, lat, lon)
        rlon_u = unwrap_lon_rows(rlon)
        x_axis = np.nanmedian(rlon_u, axis=0)
        y_axis = np.nanmedian(np.asarray(rlat, dtype=np.float64), axis=1)
    return Grid(lon, lat, grtyp="Y", attrs=attrs, x_axis=x_axis, y_axis=y_axis)


def build_panel_masked_regridder(
    panel,
    dst,
    mask,
    method: str,
    *,
    timings: dict | None = None,
):
    """Build a ``Regridder`` from ``panel`` onto dest points where ``mask`` is True."""
    from aether import Regridder
    from aether.grid import Grid

    if not np.any(mask):
        raise ValueError("build_panel_masked_regridder requires a non-empty mask")
    sub_lon = np.asarray(dst.lon[mask], dtype=np.float64).reshape(1, -1)
    sub_lat = np.asarray(dst.lat[mask], dtype=np.float64).reshape(1, -1)
    sub_dst = Grid(sub_lon, sub_lat, grtyp="Y", attrs={"subset": True})
    t0 = time.perf_counter()
    rg = Regridder(panel, sub_dst, method=method, extrap="undef", weights_db=False)
    if timings is not None:
        timings["build"] = timings.get("build", 0.0) + time.perf_counter() - t0
    return rg


def build_u_panel_cache(src_grid, dst_grid, method: str):
    """Build a populated :class:`aether.uv.YyUvCache` for a stacked U source."""
    from aether.uv import YyUvCache, _yy_yang_owned

    yin_ny = int(src_grid.attrs["yin_ny"])
    yin_pole = src_grid.attrs.get("yin_pole")
    yang_pole = src_grid.attrs.get("yang_pole")
    yin = y_panel_from_u(
        src_grid.lon[:yin_ny, :],
        src_grid.lat[:yin_ny, :],
        src_grid.attrs,
        yin_pole,
    )
    yang = y_panel_from_u(
        src_grid.lon[yin_ny:, :],
        src_grid.lat[yin_ny:, :],
        src_grid.attrs,
        yang_pole,
    )
    mask_yin = panel_footprint_mask(yin.lon, yin.lat, dst_grid.lon, dst_grid.lat, yin_pole)
    mask_yang = panel_footprint_mask(yang.lon, yang.lat, dst_grid.lon, dst_grid.lat, yang_pole)
    rg_yin = build_panel_masked_regridder(yin, dst_grid, mask_yin, method) if np.any(mask_yin) else None
    rg_yang = build_panel_masked_regridder(yang, dst_grid, mask_yang, method) if np.any(mask_yang) else None
    yang_owned = _yy_yang_owned(yin, yang, dst_grid, dst_grid.lon, dst_grid.lat)
    cache = YyUvCache()
    cache.method = str(method)
    cache.yin = yin
    cache.yang = yang
    cache.mask_yin = mask_yin
    cache.mask_yang = mask_yang
    cache.rg_yin = rg_yin
    cache.rg_yang = rg_yang
    cache.yin_ny = yin_ny
    cache.yang_owned = yang_owned
    return cache


def footprint_restrict_regridder(rg, dst, mask):
    """Rewrite a full-dest panel remapper onto footprint ``mask`` (scatter apply).

    Ops ``uwgdir`` injects CSR over all eORCA12 rows; mixt builds footprint-only.
    Restricting nnz to ``mask`` cuts SpMV work ~2× while
    :func:`regrid_panel_to_masked_dst` scatters back to the full dest.
    """
    from aether.grid import Grid
    from aether.regridder import Regridder
    from aether.weights import Weights

    mask_a = np.asarray(mask, dtype=bool)
    if not np.any(mask_a):
        return None
    gout = rg.grid_out
    if tuple(getattr(gout, "shape", ())) != tuple(dst.shape):
        # Already a subset remapper (mixt path).
        return rg
    flat_idx = np.flatnonzero(mask_a.ravel())
    w = rg.weights
    inv = np.full(int(w.n_dst), -1, dtype=np.int64)
    inv[flat_idx] = np.arange(flat_idx.size, dtype=np.int64)
    new_row = inv[np.asarray(w.row, dtype=np.int64)]
    keep = new_row >= 0
    if not np.any(keep):
        return None
    w2 = Weights(
        row=new_row[keep],
        col=np.asarray(w.col, dtype=np.int64)[keep],
        weight=np.asarray(w.weight, dtype=np.float64)[keep],
        n_src=int(w.n_src),
        n_dst=int(flat_idx.size),
        method=str(w.method),
        meta=dict(w.meta or {}),
    )
    sub_lon = np.asarray(dst.lon, dtype=np.float64).ravel()[flat_idx].reshape(1, -1)
    sub_lat = np.asarray(dst.lat, dtype=np.float64).ravel()[flat_idx].reshape(1, -1)
    sub_dst = Grid(sub_lon, sub_lat, grtyp="Y", attrs={"subset": True, "footprint": True})
    method = rg.method.value if hasattr(rg.method, "value") else str(rg.method)
    return Regridder(rg.grid_in, sub_dst, method=method, weights=w2, extrap="undef")


def regrid_panel_to_masked_dst(
    panel,
    field,
    dst,
    mask,
    *,
    method: str,
    timings: dict | None = None,
    rg=None,
):
    """Remap ``panel`` onto dest points where ``mask`` is True; NaN elsewhere.

    Pass a prebuilt ``rg`` from :func:`build_panel_masked_regridder` (same
    ``mask``) to skip weight construction on warm applies.

    ``field`` may be ``(ny, nx)`` or stacked ``(n_fields, ny, nx)`` (e.g. UU|VV).
    """
    field = np.asarray(field, dtype=np.float64)
    leading = field.shape[:-2] if field.ndim > 2 else ()
    out = np.full(leading + tuple(dst.shape), np.nan, dtype=np.float64)
    if not np.any(mask):
        return out
    if rg is not None and tuple(getattr(rg.grid_out, "shape", ())) == tuple(dst.shape):
        t0 = time.perf_counter()
        remapped = np.asarray(rg(field), dtype=np.float64)
        if timings is not None:
            timings["apply"] = timings.get("apply", 0.0) + time.perf_counter() - t0
        return remapped
    if rg is None:
        rg = build_panel_masked_regridder(panel, dst, mask, method, timings=timings)
    t0 = time.perf_counter()
    remapped = np.asarray(rg(field), dtype=np.float64)
    if timings is not None:
        timings["apply"] = timings.get("apply", 0.0) + time.perf_counter() - t0
    flat = remapped.reshape(leading + (-1,))
    if leading:
        out[..., mask] = flat
    else:
        out[mask] = flat.reshape(-1)
    return out


def _cache_ready(cache, method: str) -> bool:
    if (
        cache is None
        or getattr(cache, "yin", None) is None
        or getattr(cache, "yang", None) is None
        or getattr(cache, "mask_yin", None) is None
        or getattr(cache, "mask_yang", None) is None
        or str(getattr(cache, "method", "")) != str(method)
    ):
        return False
    mask_yin = cache.mask_yin
    mask_yang = cache.mask_yang
    if np.any(mask_yin) and getattr(cache, "rg_yin", None) is None:
        return False
    if np.any(mask_yang) and getattr(cache, "rg_yang", None) is None:
        return False
    return True


def regrid_u_panels(
    src_grid,
    field,
    dst,
    *,
    method: str,
    timings: dict | None = None,
    cache=None,
):
    """Remap stacked U by yin/yang panels separately, then merge.

    Footprint-first: each panel only remaps dest points inside its native
    footprint. Overlap uses MaskYY yin-priority when poles + rotated axes
    support Define; otherwise closer-panel KD.

    Pass a duck-typed cache (``YyUvCache``) to reuse panel remappers — including
    cstintrp ``uwgdir`` injects whose remappers cover the full dest.
    """
    from scipy.spatial import cKDTree

    from aether.grids._common import kd_workers
    from aether.grids.yymask import maskyy_can_apply, maskyy_ownership

    t_build = time.perf_counter()
    yang_owned = None
    if _cache_ready(cache, method):
        yin = cache.yin
        yang = cache.yang
        mask_yin = cache.mask_yin
        mask_yang = cache.mask_yang
        rg_yin = cache.rg_yin
        rg_yang = cache.rg_yang
        yin_ny = int(cache.yin_ny)
        yang_owned = cache.yang_owned
        use_maskyy = maskyy_can_apply(yin)
        local_timings = {
            "build": 0.0,
            "apply": 0.0,
            "merge": "cache",
        }
    else:
        yin_ny = int(src_grid.attrs["yin_ny"])
        yin_pole = src_grid.attrs.get("yin_pole")
        yang_pole = src_grid.attrs.get("yang_pole")
        yin = y_panel_from_u(
            src_grid.lon[:yin_ny, :],
            src_grid.lat[:yin_ny, :],
            src_grid.attrs,
            yin_pole,
        )
        yang = y_panel_from_u(
            src_grid.lon[yin_ny:, :],
            src_grid.lat[yin_ny:, :],
            src_grid.attrs,
            yang_pole,
        )
        mask_yin = panel_footprint_mask(yin.lon, yin.lat, dst.lon, dst.lat, yin_pole)
        mask_yang = panel_footprint_mask(yang.lon, yang.lat, dst.lon, dst.lat, yang_pole)
        use_maskyy = maskyy_can_apply(yin)
        rg_yin = build_panel_masked_regridder(yin, dst, mask_yin, method) if np.any(mask_yin) else None
        rg_yang = build_panel_masked_regridder(yang, dst, mask_yang, method) if np.any(mask_yang) else None
        local_timings = {
            "build": time.perf_counter() - t_build,
            "apply": 0.0,
            "merge": "maskyy" if use_maskyy else "closer_kd",
        }
        if cache is not None:
            cache.method = str(method)
            cache.yin = yin
            cache.yang = yang
            cache.mask_yin = mask_yin
            cache.mask_yang = mask_yang
            cache.rg_yin = rg_yin
            cache.rg_yang = rg_yang
            cache.yin_ny = yin_ny

    out_yin = regrid_panel_to_masked_dst(
        yin,
        field[:yin_ny, :],
        dst,
        mask_yin,
        method=method,
        timings=local_timings,
        rg=rg_yin,
    )
    out_yang = regrid_panel_to_masked_dst(
        yang,
        field[yin_ny:, :],
        dst,
        mask_yang,
        method=method,
        timings=local_timings,
        rg=rg_yang,
    )

    t_apply = time.perf_counter()
    only_yin = np.isfinite(out_yin) & ~np.isfinite(out_yang)
    only_yang = np.isfinite(out_yang) & ~np.isfinite(out_yin)
    both = np.isfinite(out_yin) & np.isfinite(out_yang)
    out = np.full(out_yin.shape, np.nan, dtype=np.float64)
    out[only_yin] = out_yin[only_yin]
    out[only_yang] = out_yang[only_yang]
    if np.any(both):
        if yang_owned is None:
            if use_maskyy:
                yang_owned = maskyy_ownership(dst, yin)
            else:
                yin_pts = np.column_stack([yin.lon.ravel(), yin.lat.ravel()])
                yang_pts = np.column_stack([yang.lon.ravel(), yang.lat.ravel()])
                finite_y = np.isfinite(field[:yin_ny, :].ravel())
                finite_a = np.isfinite(field[yin_ny:, :].ravel())
                tree_y = cKDTree(yin_pts[finite_y] if finite_y.any() else yin_pts)
                tree_a = cKDTree(yang_pts[finite_a] if finite_a.any() else yang_pts)
                q = np.column_stack([dst.lon[both], dst.lat[both]])
                nw = kd_workers()
                dy, _ = tree_y.query(q, k=1, workers=nw)
                da, _ = tree_a.query(q, k=1, workers=nw)
                pick_yin = dy <= da
                vals = np.where(pick_yin, out_yin[both], out_yang[both])
                out[both] = vals
                local_timings["apply"] += time.perf_counter() - t_apply
                if timings is not None:
                    timings.update(local_timings)
                return out
            if cache is not None:
                cache.yang_owned = yang_owned
        pick_yin = ~yang_owned[both]
        vals = np.where(pick_yin, out_yin[both], out_yang[both])
        out[both] = vals
    elif yang_owned is None and cache is not None and use_maskyy:
        cache.yang_owned = maskyy_ownership(dst, yin)
    local_timings["apply"] += time.perf_counter() - t_apply
    if timings is not None:
        timings.update(local_timings)
    return out
