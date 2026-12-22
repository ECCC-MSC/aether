"""Index-space crop onto a new valid RPN subgrid (Spooki GridCut). Not a remap."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import xarray as xr

from aether.errors import GridError
from aether.fst_io import _AXIS_NOMVARS
from aether.grid import Grid
from aether.rpn_grids import encode_l_ig_params, encode_ps_ig_params

SpatialObj = Union[xr.Dataset, xr.DataArray, Grid]

_SPATIAL_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("y", "x"),
    ("rlat", "rlon"),
    ("lat", "lon"),
    ("yc", "xc"),
    ("nj", "ni"),
)
_UNSUPPORTED = frozenset({"O", "M", "Q", "W", "R"})
_TIC_TAC = frozenset({">>", "^^", "^>", ">>^^"})
_VERTICAL_ONLY = frozenset({"!!", "HY", "!!SF"})
_COORD_NAMES = frozenset(
    {"lon", "lat", "longitude", "latitude", "rlon", "rlat", "x", "y", ">>", "^^"}
)


def spatial_dims(da: xr.DataArray) -> List[str]:
    """Same pairs as ``Regridder._spatial_dims`` (without ``input_dims`` override)."""
    for pair in _SPATIAL_PAIRS:
        if all(p in da.dims for p in pair):
            return list(pair)
    if da.ndim < 2:
        return []
    return list(da.dims[-2:])


def _parse_window(
    start: Sequence[int], end: Sequence[int], nx: int, ny: int
) -> Tuple[int, int, int, int]:
    try:
        i0, j0 = int(start[0]), int(start[1])
        i1, j1 = int(end[0]), int(end[1])
    except (TypeError, IndexError, ValueError) as exc:
        raise GridError(
            f"start/end must be (i, j) integer pairs; got start={start!r} end={end!r}"
        ) from exc
    if i0 < 0 or j0 < 0 or i1 >= nx or j1 >= ny or i1 < i0 or j1 < j0:
        raise GridError(
            f"window start=({i0}, {j0}) end=({i1}, {j1}) outside nx={nx} ny={ny}"
        )
    return i0, j0, i1, j1


def _axes_1d(grid: Grid) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    ax = grid.x_axis
    ay = grid.y_axis
    if ax is None and "ax" in grid.attrs:
        ax = np.asarray(grid.attrs["ax"], dtype=np.float64)
    if ay is None and "ay" in grid.attrs:
        ay = np.asarray(grid.attrs["ay"], dtype=np.float64)
    if ax is not None:
        ax = np.asarray(ax, dtype=np.float64).reshape(-1)
    if ay is not None:
        ay = np.asarray(ay, dtype=np.float64).reshape(-1)
    return ax, ay


def _ig(grid: Grid) -> Tuple[int, int, int, int]:
    return (
        int(grid.attrs.get("ig1", 0)),
        int(grid.attrs.get("ig2", 0)),
        int(grid.attrs.get("ig3", 0)),
        int(grid.attrs.get("ig4", 0)),
    )


def _ps_params(grid: Grid) -> Tuple[float, float, float, float]:
    if all(k in grid.attrs for k in ("ps_pi", "ps_pj", "ps_d60", "ps_dlon")):
        return (
            float(grid.attrs["ps_pi"]),
            float(grid.attrs["ps_pj"]),
            float(grid.attrs["ps_d60"]),
            float(grid.attrs["ps_dlon"]),
        )
    from aether.rpn_grids import decode_ps_ig_params

    ig1, ig2, ig3, ig4 = _ig(grid)
    return decode_ps_ig_params(grid.grtyp, ig1, ig2, ig3, ig4)


def cut_grid(grid: Grid, start: Sequence[int], end: Sequence[int]) -> Grid:
    """Inclusive 0-based window. ``start=(i0, j0)``, ``end=(i1, j1)``."""
    gtyp = grid.grtyp
    if gtyp in _UNSUPPORTED:
        raise GridError(f"Grid.cut does not support {gtyp}", grtyp=gtyp)

    i0, j0, i1, j1 = _parse_window(start, end, grid.nx, grid.ny)
    ni = i1 - i0 + 1
    nj = j1 - j0 + 1
    full = i0 == 0 and j0 == 0 and i1 == grid.nx - 1 and j1 == grid.ny - 1
    ig1, ig2, ig3, ig4 = _ig(grid)
    ax, ay = _axes_1d(grid)

    if gtyp == "U":
        # Keep grtyp U so merge_grids can reject Yin-Yang (Spooki ^> / ERROR_MATRICES_YINYAN).
        lon = np.asarray(grid.lon, dtype=np.float64)[j0 : j1 + 1, i0 : i1 + 1]
        lat = np.asarray(grid.lat, dtype=np.float64)[j0 : j1 + 1, i0 : i1 + 1]
        attrs = dict(grid.attrs)
        yin_ny = attrs.get("yin_ny")
        if yin_ny is not None:
            yin_ny_i = int(yin_ny)
            if j0 >= yin_ny_i:
                attrs["yin_ny"] = 0
            else:
                attrs["yin_ny"] = int(min(j1, yin_ny_i - 1) - j0 + 1)
        return Grid(lon, lat, grtyp="U", attrs=attrs)

    if gtyp in {"N", "S"}:
        pi, pj, d60, dgrw = _ps_params(grid)
        pi_p = pi - float(i0)
        pj_p = pj - float(j0)
        nig1, nig2, nig3, nig4 = encode_ps_ig_params(gtyp, pi_p, pj_p, d60, dgrw)
        out = Grid.from_rpn(gtyp, ni, nj, ig1=nig1, ig2=nig2, ig3=nig3, ig4=nig4)
    elif gtyp == "#":
        if ax is None or ay is None:
            raise GridError("#-grid cut requires x_axis/y_axis", grtyp="#")
        out = Grid.from_rpn(
            "#",
            ni,
            nj,
            ax=ax[i0 : i1 + 1],
            ay=ay[j0 : j1 + 1],
            ig1=0,
            ig2=0,
            ig3=0,
            ig4=0,
        )
    elif gtyp in {"Z", "E", "Y"}:
        if gtyp == "Y" and (ax is None or ay is None or ax.size != grid.nx or ay.size != grid.ny):
            out = Grid.from_lonlat(
                grid.lon[j0 : j1 + 1, i0 : i1 + 1],
                grid.lat[j0 : j1 + 1, i0 : i1 + 1],
                grtyp="Y",
                ig1=ig1,
                ig2=ig2,
                ig3=ig3,
                ig4=ig4,
                ni=ni,
                nj=nj,
            )
        else:
            if ax is None or ay is None:
                raise GridError(
                    f"{gtyp}-grid cut requires x_axis/y_axis",
                    grtyp=gtyp,
                )
            out = Grid.from_rpn(
                gtyp,
                ni,
                nj,
                ax=ax[i0 : i1 + 1],
                ay=ay[j0 : j1 + 1],
                ig1=ig1,
                ig2=ig2,
                ig3=ig3,
                ig4=ig4,
            )
    elif gtyp == "L":
        if ax is None:
            ax = np.asarray(grid.lon[0, :], dtype=np.float64)
        if ay is None:
            ay = np.asarray(grid.lat[:, 0], dtype=np.float64)
        lon0 = float(ax[i0])
        lat0 = float(ay[j0])
        dlon = float(ax[1] - ax[0]) if ax.size >= 2 else 0.25
        dlat = float(ay[1] - ay[0]) if ay.size >= 2 else 0.25
        if ig1 or ig2 or ig3 or ig4:
            nig1, nig2, nig3, nig4 = encode_l_ig_params(lat0, lon0, dlat, dlon)
        else:
            nig1 = nig2 = nig3 = nig4 = 0
        out = Grid.from_rpn(
            "L",
            ni,
            nj,
            lon0=lon0,
            lat0=lat0,
            dlon=dlon,
            dlat=dlat,
            ig1=nig1,
            ig2=nig2,
            ig3=nig3,
            ig4=nig4,
        )
    elif gtyp in {"A", "B", "G"}:
        if full:
            out = Grid.from_rpn(gtyp, grid.nx, grid.ny, ig1=ig1, ig2=ig2, ig3=ig3, ig4=ig4)
        else:
            out = Grid.from_lonlat(
                grid.lon[j0 : j1 + 1, i0 : i1 + 1],
                grid.lat[j0 : j1 + 1, i0 : i1 + 1],
                grtyp="Y",
                ni=ni,
                nj=nj,
            )
    else:
        raise GridError(f"Grid.cut does not support {gtyp}", grtyp=gtyp)

    return out


def _append_history(attrs: Dict[str, Any], line: str) -> Dict[str, Any]:
    out = dict(attrs)
    prev = out.get("history", "")
    if prev:
        out["history"] = f"{prev}\n{line}"
    else:
        out["history"] = line
    return out


def _stamp_grid_attrs(grid: Grid) -> Dict[str, Any]:
    desc = grid.fst_descriptors()
    attrs: Dict[str, Any] = {
        "grtyp": desc["grtyp"],
        "ig1": int(desc["ig1"]),
        "ig2": int(desc["ig2"]),
        "ig3": int(desc["ig3"]),
        "ig4": int(desc["ig4"]),
        "ni": int(desc["ni"]),
        "nj": int(desc["nj"]),
    }
    for k in (
        "ps_pi",
        "ps_pj",
        "ps_d60",
        "ps_dlon",
        "xlat1",
        "xlon1",
        "xlat2",
        "xlon2",
    ):
        if k in grid.attrs:
            attrs[k] = grid.attrs[k]
    return attrs


def _grid_from_obj(obj: Union[xr.Dataset, xr.DataArray]) -> Grid:
    if isinstance(obj, xr.DataArray):
        name = obj.name if isinstance(obj.name, str) and obj.name else "__field__"
        ds = obj.to_dataset(name=name)
        ds.attrs = {**dict(obj.attrs), **dict(ds.attrs)}
        return Grid.from_dataset(ds)
    return Grid.from_dataset(obj)


def _nomvar(name: Any, da: xr.DataArray) -> str:
    raw = da.attrs.get("fst_nomvar") or da.attrs.get("nomvar") or name
    return str(raw).strip() if raw is not None else ""


def _cut_dataarray(
    da: xr.DataArray,
    *,
    y_dim: str,
    x_dim: str,
    i0: int,
    i1: int,
    j0: int,
    j1: int,
) -> xr.DataArray:
    return da.isel({x_dim: slice(i0, i1 + 1), y_dim: slice(j0, j1 + 1)})


def cut_dataarray(
    da: xr.DataArray, start: Sequence[int], end: Sequence[int]
) -> xr.DataArray:
    grid = _grid_from_obj(da)
    i0, j0, i1, j1 = _parse_window(start, end, grid.nx, grid.ny)
    new_grid = cut_grid(grid, start, end)
    dims = spatial_dims(da)
    if len(dims) != 2:
        raise GridError("need 2 spatial dims to cut a DataArray", shape=tuple(da.dims))
    y_dim, x_dim = dims[0], dims[1]
    out = _cut_dataarray(da, y_dim=y_dim, x_dim=x_dim, i0=i0, i1=i1, j0=j0, j1=j1)
    coords = dict(out.coords)
    coords["lon"] = ((y_dim, x_dim), new_grid.lon)
    coords["lat"] = ((y_dim, x_dim), new_grid.lat)
    ax, ay = _axes_1d(new_grid)
    if ax is not None and ax.size == new_grid.nx:
        coords[x_dim] = (x_dim, ax)
    if ay is not None and ay.size == new_grid.ny:
        coords[y_dim] = (y_dim, ay)
    stamped = _append_history(
        {**dict(out.attrs), **_stamp_grid_attrs(new_grid)},
        f"aether.cut start=({i0},{j0}) end=({i1},{j1})",
    )
    return out.assign_coords(coords).assign_attrs(stamped)


def cut_dataset(ds: xr.Dataset, start: Sequence[int], end: Sequence[int]) -> xr.Dataset:
    grid = Grid.from_dataset(ds)
    i0, j0, i1, j1 = _parse_window(start, end, grid.nx, grid.ny)
    new_grid = cut_grid(grid, start, end)
    y_dim = x_dim = None
    for name, da in ds.data_vars.items():
        if _nomvar(name, da) in _AXIS_NOMVARS:
            continue
        dims = spatial_dims(da)
        if len(dims) == 2:
            y_dim, x_dim = dims[0], dims[1]
            break
    if y_dim is None or x_dim is None:
        for _, da in ds.coords.items():
            if not isinstance(da, xr.DataArray):
                continue
            dims = spatial_dims(da)
            if len(dims) == 2:
                y_dim, x_dim = dims[0], dims[1]
                break
    if y_dim is None or x_dim is None:
        y_dim, x_dim = "y", "x"

    data_vars: Dict[str, xr.DataArray] = {}
    for name, da in ds.data_vars.items():
        nom = _nomvar(name, da)
        if nom in _VERTICAL_ONLY or nom in _AXIS_NOMVARS - _TIC_TAC:
            if nom in _VERTICAL_ONLY:
                data_vars[str(name)] = da.copy(deep=False)
                continue
        if nom in _TIC_TAC:
            continue
        dims = spatial_dims(da)
        if len(dims) == 2 and dims[0] in da.dims and dims[1] in da.dims:
            data_vars[str(name)] = _cut_dataarray(
                da, y_dim=dims[0], x_dim=dims[1], i0=i0, i1=i1, j0=j0, j1=j1
            )
        else:
            data_vars[str(name)] = da.copy(deep=False)

    ax, ay = _axes_1d(new_grid)
    had_tic = any(_nomvar(n, ds[n]) in _TIC_TAC for n in ds.data_vars)
    if had_tic:
        if ax is not None and ax.size == new_grid.nx:
            data_vars[">>"] = xr.DataArray(ax, dims=(x_dim,))
        if ay is not None and ay.size == new_grid.ny:
            data_vars["^^"] = xr.DataArray(ay, dims=(y_dim,))

    coords: Dict[str, Any] = {}
    for name, cda in ds.coords.items():
        if str(name) in _COORD_NAMES or str(name) in {x_dim, y_dim}:
            continue
        if isinstance(cda, xr.DataArray) and x_dim in cda.dims and y_dim in cda.dims:
            coords[str(name)] = _cut_dataarray(
                cda, y_dim=y_dim, x_dim=x_dim, i0=i0, i1=i1, j0=j0, j1=j1
            )
        elif isinstance(cda, xr.DataArray) and x_dim in cda.dims:
            coords[str(name)] = cda.isel({x_dim: slice(i0, i1 + 1)})
        elif isinstance(cda, xr.DataArray) and y_dim in cda.dims:
            coords[str(name)] = cda.isel({y_dim: slice(j0, j1 + 1)})
        else:
            coords[str(name)] = cda
    coords["lon"] = ((y_dim, x_dim), new_grid.lon)
    coords["lat"] = ((y_dim, x_dim), new_grid.lat)
    if ax is not None and ax.size == new_grid.nx:
        coords[x_dim] = (x_dim, ax)
    if ay is not None and ay.size == new_grid.ny:
        coords[y_dim] = (y_dim, ay)

    out = xr.Dataset(data_vars, coords=coords)
    out.attrs = _append_history(
        {**dict(ds.attrs), **_stamp_grid_attrs(new_grid)},
        f"aether.cut start=({i0},{j0}) end=({i1},{j1})",
    )
    return out


def cut(
    obj: SpatialObj,
    start: Sequence[int],
    end: Sequence[int],
) -> SpatialObj:
    """Inclusive 0-based window. ``start=(i0, j0)``, ``end=(i1, j1)``."""
    if isinstance(obj, Grid):
        return cut_grid(obj, start, end)
    if isinstance(obj, xr.DataArray):
        return cut_dataarray(obj, start, end)
    if isinstance(obj, xr.Dataset):
        return cut_dataset(obj, start, end)
    raise TypeError(f"cut expects Dataset, DataArray, or Grid; got {type(obj)!r}")
