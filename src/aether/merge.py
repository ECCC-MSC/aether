"""Mosaic adjacent same-projection tiles into one rectangle (Spooki GridMerge)."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple, Union

import numpy as np
import xarray as xr

from aether.cut import (
    _AXIS_NOMVARS,
    _TIC_TAC,
    _VERTICAL_ONLY,
    _append_history,
    _axes_1d,
    _nomvar,
    _ps_params,
    _stamp_grid_attrs,
    spatial_dims,
)
from aether.errors import GridError
from aether.grid import Grid
from aether.rpn_grids import encode_ps_ig_params

_NS = frozenset({"N", "S"})
_AXIS_TYPES = frozenset({"L", "Z", "E", "Y", "#"})


def _rel_close(a: float, b: float, rtol: float = 1e-6) -> bool:
    return abs(float(a) - float(b)) <= rtol * max(abs(float(a)), abs(float(b)), 1.0)


def _flatten_datasets(
    datasets: Tuple[Union[xr.Dataset, Sequence[xr.Dataset]], ...]
) -> Tuple[xr.Dataset, ...]:
    if len(datasets) == 1 and isinstance(datasets[0], (list, tuple)):
        items = tuple(datasets[0])
    else:
        items = tuple(datasets)
    if len(items) < 2:
        raise GridError("merge_grids requires 2+ Datasets")
    for ds in items:
        if not isinstance(ds, xr.Dataset):
            raise TypeError(f"merge_grids expects Dataset; got {type(ds)!r}")
    return items  # type: ignore[return-value]


def _xy_axes(grid: Grid) -> Tuple[np.ndarray, np.ndarray]:
    ax, ay = _axes_1d(grid)
    if ax is not None and ay is not None and ax.size == grid.nx and ay.size == grid.ny:
        return ax, ay
    lon = np.asarray(grid.lon, dtype=np.float64)
    lat = np.asarray(grid.lat, dtype=np.float64)
    return lon[0, :].copy(), lat[:, 0].copy()


def _axis_union(axes: List[np.ndarray]) -> np.ndarray:
    vals = np.sort(
        np.concatenate([np.asarray(a, dtype=np.float64).reshape(-1) for a in axes])
    )
    if vals.size == 0:
        raise GridError("merge_grids: empty axis union")
    diffs = np.diff(vals)
    pos = diffs[diffs > 0]
    spacing = float(np.median(pos)) if pos.size else 0.0
    tol = max(1e-9, 1e-6 * abs(spacing) if spacing else 1e-9)
    keep = [float(vals[0])]
    for v in vals[1:]:
        if abs(float(v) - keep[-1]) > tol:
            keep.append(float(v))
    return np.asarray(keep, dtype=np.float64)


def _index_on_axis(parent: np.ndarray, value: float, spacing: float) -> int:
    i = int(np.argmin(np.abs(parent - float(value))))
    tol = max(1e-6, 1e-6 * abs(spacing) if spacing else 1e-6)
    if abs(float(parent[i]) - float(value)) > tol:
        raise GridError(
            f"merge_grids: cannot place tile origin {value} on parent axis"
        )
    return i


def _tile_origin_ns(
    grids: List[Grid],
) -> List[Tuple[int, int]]:
    ref = grids[0]
    rpi, rpj, rd60, rdgrw = _ps_params(ref)
    offs: List[Tuple[int, int]] = []
    for g in grids:
        if g.grtyp != ref.grtyp:
            raise GridError(
                f"merge_grids: mixed grtyp {ref.grtyp} and {g.grtyp}",
                grtyp=g.grtyp,
            )
        pi, pj, d60, dgrw = _ps_params(g)
        if not _rel_close(d60, rd60) or not _rel_close(dgrw, rdgrw):
            raise GridError(
                "merge_grids: incompatible N/S projection (d60/dgrw)",
                grtyp=g.grtyp,
            )
        i_off = int(round(rpi - pi))
        j_off = int(round(rpj - pj))
        offs.append((i_off, j_off))
    return offs


def _tile_origin_axes(
    grids: List[Grid],
) -> Tuple[List[Tuple[int, int]], np.ndarray, np.ndarray]:
    axs = []
    ays = []
    for g in grids:
        ax, ay = _xy_axes(g)
        axs.append(ax)
        ays.append(ay)
    parent_ax = _axis_union(axs)
    parent_ay = _axis_union(ays)
    dx = float(np.median(np.diff(parent_ax))) if parent_ax.size >= 2 else 1.0
    dy = float(np.median(np.diff(parent_ay))) if parent_ay.size >= 2 else 1.0
    offs: List[Tuple[int, int]] = []
    for ax, ay in zip(axs, ays):
        i_off = _index_on_axis(parent_ax, float(ax[0]), dx)
        j_off = _index_on_axis(parent_ay, float(ay[0]), dy)
        if ax.size > 1:
            expect = parent_ax[i_off : i_off + ax.size]
            if expect.size != ax.size or np.max(np.abs(expect - ax)) > max(
                1e-6, 1e-6 * abs(dx)
            ):
                raise GridError("merge_grids: tile ax does not match parent lattice")
        offs.append((i_off, j_off))
    return offs, parent_ax, parent_ay


def _occupancy(
    offs: List[Tuple[int, int]], sizes: List[Tuple[int, int]]
) -> Tuple[int, int, int, int, np.ndarray]:
    i_min = min(i for i, _ in offs)
    j_min = min(j for _, j in offs)
    i_max = max(i + ni - 1 for (i, _), (ni, _) in zip(offs, sizes))
    j_max = max(j + nj - 1 for (_, j), (_, nj) in zip(offs, sizes))
    ny = j_max - j_min + 1
    nx = i_max - i_min + 1
    occ = np.zeros((ny, nx), dtype=np.int8)
    for (i_off, j_off), (ni, nj) in zip(offs, sizes):
        sl_y = slice(j_off - j_min, j_off - j_min + nj)
        sl_x = slice(i_off - i_min, i_off - i_min + ni)
        block = occ[sl_y, sl_x]
        if np.any(block):
            raise GridError("merge_grids: tiles overlap in index space")
        occ[sl_y, sl_x] = 1
    if not bool(np.all(occ)):
        raise GridError("merge_grids: union is not a filled rectangle")
    return i_min, j_min, i_max, j_max, occ


def _output_grid(
    tiles: List[Grid],
    offs: List[Tuple[int, int]],
    i_min: int,
    j_min: int,
    nx: int,
    ny: int,
    parent_ax: np.ndarray | None,
    parent_ay: np.ndarray | None,
) -> Grid:
    g0 = tiles[0]
    gtyp = g0.grtyp
    if gtyp in _NS:
        pi, pj, d60, dgrw = _ps_params(g0)
        i_off0, j_off0 = offs[0]
        ref_pi = pi + float(i_off0)
        ref_pj = pj + float(j_off0)
        pi_out = ref_pi - float(i_min)
        pj_out = ref_pj - float(j_min)
        ig1, ig2, ig3, ig4 = encode_ps_ig_params(gtyp, pi_out, pj_out, d60, dgrw)
        return Grid.from_rpn(gtyp, nx, ny, ig1=ig1, ig2=ig2, ig3=ig3, ig4=ig4)
    if parent_ax is None or parent_ay is None:
        raise GridError("merge_grids: missing parent axes", grtyp=gtyp)
    ax = parent_ax[i_min : i_min + nx]
    ay = parent_ay[j_min : j_min + ny]
    if gtyp == "L":
        lon0 = float(ax[0])
        lat0 = float(ay[0])
        dlon = float(ax[1] - ax[0]) if ax.size >= 2 else 0.25
        dlat = float(ay[1] - ay[0]) if ay.size >= 2 else 0.25
        ig1, ig2, ig3, ig4 = (
            int(g0.attrs.get("ig1", 0)),
            int(g0.attrs.get("ig2", 0)),
            int(g0.attrs.get("ig3", 0)),
            int(g0.attrs.get("ig4", 0)),
        )
        if ig1 or ig2 or ig3 or ig4:
            from aether.rpn_grids import encode_l_ig_params

            ig1, ig2, ig3, ig4 = encode_l_ig_params(lat0, lon0, dlat, dlon)
        else:
            ig1 = ig2 = ig3 = ig4 = 0
        return Grid.from_rpn(
            "L",
            nx,
            ny,
            lon0=lon0,
            lat0=lat0,
            dlon=dlon,
            dlat=dlat,
            ig1=ig1,
            ig2=ig2,
            ig3=ig3,
            ig4=ig4,
        )
    if gtyp == "#":
        return Grid.from_rpn("#", nx, ny, ax=ax, ay=ay, ig1=0, ig2=0, ig3=0, ig4=0)
    if gtyp in {"Z", "E", "Y"}:
        ig1 = int(g0.attrs.get("ig1", 0))
        ig2 = int(g0.attrs.get("ig2", 0))
        ig3 = int(g0.attrs.get("ig3", 0))
        ig4 = int(g0.attrs.get("ig4", 0))
        if gtyp == "Y" and (g0.x_axis is None or g0.y_axis is None):
            lon, lat = np.meshgrid(ax, ay, indexing="xy")
            return Grid.from_lonlat(lon, lat, grtyp="Y", ni=nx, nj=ny)
        return Grid.from_rpn(
            gtyp, nx, ny, ax=ax, ay=ay, ig1=ig1, ig2=ig2, ig3=ig3, ig4=ig4
        )
    raise GridError(f"merge_grids does not support {gtyp}", grtyp=gtyp)


def _same_vertical(a: xr.DataArray, b: xr.DataArray) -> bool:
    if a.shape != b.shape:
        return False
    if np.issubdtype(a.dtype, np.floating) and np.issubdtype(b.dtype, np.floating):
        return bool(np.allclose(a.values, b.values, equal_nan=True))
    return bool(np.array_equal(a.values, b.values))


def _has_yinyang_marker(ds: xr.Dataset) -> bool:
    """Spooki GridMerge rejects pieces that carry the ``^>`` Yin-Yang meta product."""
    for name, da in ds.data_vars.items():
        if _nomvar(name, da).strip() == "^>":
            return True
    return False


def merge_grids(*datasets: Union[xr.Dataset, Sequence[xr.Dataset]]) -> xr.Dataset:
    """Union of GridCut tiles → one rectangle. 2+ Datasets required."""
    items = _flatten_datasets(datasets)
    grids = [Grid.from_dataset(ds) for ds in items]
    g0 = grids[0]
    for g, ds in zip(grids, items):
        if g.grtyp == "U" or _has_yinyang_marker(ds):
            raise GridError(
                "merge_grids: cannot handle Yin-Yang grids",
                grtyp="U",
            )
    for g in grids[1:]:
        if g.grtyp != g0.grtyp:
            raise GridError(
                f"merge_grids: mixed grtyp {g0.grtyp} and {g.grtyp}",
                grtyp=g.grtyp,
            )
    parent_ax = parent_ay = None
    if g0.grtyp in _NS:
        offs = _tile_origin_ns(grids)
    elif g0.grtyp in _AXIS_TYPES:
        offs, parent_ax, parent_ay = _tile_origin_axes(grids)
    else:
        raise GridError(f"merge_grids does not support {g0.grtyp}", grtyp=g0.grtyp)

    sizes = [(g.nx, g.ny) for g in grids]
    i_min, j_min, i_max, j_max, _occ = _occupancy(offs, sizes)
    nx = i_max - i_min + 1
    ny = j_max - j_min + 1
    out_grid = _output_grid(grids, offs, i_min, j_min, nx, ny, parent_ax, parent_ay)

    y_dim = x_dim = None
    for name, da in items[0].data_vars.items():
        if _nomvar(name, da) in _AXIS_NOMVARS:
            continue
        dims = spatial_dims(da)
        if len(dims) == 2:
            y_dim, x_dim = dims[0], dims[1]
            break
    if y_dim is None or x_dim is None:
        y_dim, x_dim = "y", "x"

    names = [
        n
        for n in items[0].data_vars
        if _nomvar(n, items[0][n]) not in _TIC_TAC
    ]
    for ds in items[1:]:
        other = {n for n in ds.data_vars if _nomvar(n, ds[n]) not in _TIC_TAC}
        if set(names) != other:
            raise GridError("merge_grids: data_vars mismatch across tiles")

    data_vars: Dict[str, xr.DataArray] = {}
    for name in names:
        da0 = items[0][name]
        nom = _nomvar(name, da0)
        if nom in _VERTICAL_ONLY:
            for ds in items[1:]:
                if not _same_vertical(da0, ds[name]):
                    raise GridError(f"merge_grids: {name} mismatch across tiles")
            data_vars[str(name)] = da0.copy(deep=False)
            continue
        dims = spatial_dims(da0)
        if len(dims) != 2:
            for ds in items[1:]:
                if not _same_vertical(da0, ds[name]):
                    raise GridError(f"merge_grids: {name} mismatch across tiles")
            data_vars[str(name)] = da0.copy(deep=False)
            continue
        yd, xd = dims[0], dims[1]
        leading = [d for d in da0.dims if d not in (yd, xd)]
        lead_shape = tuple(int(da0.sizes[d]) for d in leading)
        for ds in items[1:]:
            for d, s in zip(leading, lead_shape):
                if int(ds[name].sizes.get(d, -1)) != s:
                    raise GridError("merge_grids: leading dim mismatch")
        dtype = da0.dtype
        if np.issubdtype(dtype, np.floating):
            buf = np.full(lead_shape + (ny, nx), np.nan, dtype=dtype)
        else:
            buf = np.empty(lead_shape + (ny, nx), dtype=dtype)
        for ds, (i_off, j_off), (ni, nj) in zip(items, offs, sizes):
            sl_y = slice(j_off - j_min, j_off - j_min + nj)
            sl_x = slice(i_off - i_min, i_off - i_min + ni)
            tile = np.asarray(ds[name].values)
            if tile.shape[-2:] != (nj, ni) and tile.shape[-2:] == (ni, nj):
                tile = np.swapaxes(tile, -1, -2)
            buf[..., sl_y, sl_x] = tile
        out_dims = tuple(leading) + (y_dim, x_dim)
        data_vars[str(name)] = xr.DataArray(
            buf,
            dims=out_dims,
            attrs=dict(da0.attrs),
        )

    coords: Dict[str, Any] = {}
    for name, cda in items[0].coords.items():
        if str(name) in {"lon", "lat", "longitude", "latitude", "rlon", "rlat", x_dim, y_dim}:
            continue
        if isinstance(cda, xr.DataArray) and y_dim not in cda.dims and x_dim not in cda.dims:
            coords[str(name)] = cda
    coords["lon"] = ((y_dim, x_dim), out_grid.lon)
    coords["lat"] = ((y_dim, x_dim), out_grid.lat)
    ax, ay = _axes_1d(out_grid)
    if ax is not None and ax.size == out_grid.nx:
        coords[x_dim] = (x_dim, ax)
    if ay is not None and ay.size == out_grid.ny:
        coords[y_dim] = (y_dim, ay)

    out = xr.Dataset(data_vars, coords=coords)
    out.attrs = _append_history(
        {**dict(items[0].attrs), **_stamp_grid_attrs(out_grid)},
        f"aether.merge_grids n={len(items)}",
    )
    return out
