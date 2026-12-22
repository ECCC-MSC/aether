"""Private ndarray / Dataset apply helpers for :class:`aether.regridder.Regridder`."""

from __future__ import annotations

import contextlib
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Union

import numpy as np
import xarray as xr

from aether._version import __version__
from aether.build import apply_weights
from aether.errors import AetherError, MethodError
from aether.masks import near_coast_spread, spread_stacked_u, src_valid_from_field
from aether.methods import Method
from aether.ocean_bdy import apply_nbdyf_rim
from aether.weights import Weights

if TYPE_CHECKING:
    from aether.regridder import Regridder


@contextlib.contextmanager
def _blas_thread_limit(n: int):
    """Cap OpenMP/BLAS threads inside a worker (avoids N×M oversubscription)."""
    n = max(1, int(n))
    try:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=n):
            yield
    except ImportError:
        yield


def _apply_panel_u(
    rg: "Regridder",
    field: np.ndarray,
    *,
    want_ma: bool,
) -> Union[np.ndarray, np.ma.MaskedArray]:
    """U-panel (Yin-Yang) remap branch for ndarray apply."""
    from aether.grids.u import regrid_u_panels
    from aether.uv import YyUvCache

    field = np.asarray(field, dtype=np.float64)
    cache = getattr(rg, "_yy_uv_cache", None)
    if cache is None:
        cache = YyUvCache()
        rg._yy_uv_cache = cache
    if field.ndim > 2:
        lead = field.shape[:-2]
        out = np.empty(lead + rg.grid_out.shape, dtype=np.float64)
        flat = field.reshape((-1,) + field.shape[-2:])
        out_flat = out.reshape((-1,) + rg.grid_out.shape)
        for i in range(flat.shape[0]):
            out_flat[i] = regrid_u_panels(
                rg.grid_in,
                flat[i],
                rg.grid_out,
                method=rg.method.value,
                cache=cache,
            )
        result = out
    else:
        result = regrid_u_panels(
            rg.grid_in,
            field,
            rg.grid_out,
            method=rg.method.value,
            cache=cache,
        )
    if rg.extrap.value == "value" and np.isfinite(rg.extrap_value):
        result = np.where(np.isfinite(result), result, rg.extrap_value)
    elif rg.extrap.value == "abort" and not np.isfinite(result).all():
        raise MethodError(
            "extrap=abort: undefined points after U panel remap",
            method=rg.method.value,
        )
    touched = np.isfinite(result)
    if result.ndim > 2:
        touched = np.all(touched.reshape((-1,) + rg.grid_out.shape), axis=0)
    n_touch = int(np.count_nonzero(touched))
    w_touch = Weights(
        row=np.flatnonzero(touched.ravel()).astype(np.int64),
        col=np.zeros(n_touch, dtype=np.int64),
        weight=np.ones(n_touch, dtype=np.float64),
        n_src=1,
        n_dst=int(rg.grid_out.size),
        method=rg.method.value,
    )
    if rg.nbdyf > 0:
        result = apply_nbdyf_rim(result, rg.nbdyf)
    result, dvalid = rg._post_land(result, w_touch, need_valid=want_ma)
    if want_ma and dvalid is not None:
        return np.ma.array(result, mask=~dvalid)
    return result


def _out_lonlat_coords(rg: "Regridder") -> Dict[str, Any]:
    """Lon/lat coords for remapped output.

    Rectilinear destinations that retain 1-D axes (``x_axis`` / ``y_axis``)
    keep those axes as 1-D coords on ``x`` / ``y`` (#36). Curvilinear or
    axis-less grids keep the historical 2-D ``(y, x)`` lon/lat fields.
    """
    from aether.grids._common import looks_rectilinear

    g = rg.grid_out
    ax, ay = g.x_axis, g.y_axis
    if (
        ax is not None
        and ay is not None
        and int(np.asarray(ax).size) == int(g.nx)
        and int(np.asarray(ay).size) == int(g.ny)
        and looks_rectilinear(g.lon, g.lat)
    ):
        return {
            "lon": ("x", np.asarray(ax, dtype=np.float64)),
            "lat": ("y", np.asarray(ay, dtype=np.float64)),
        }
    return {
        "lon": (("y", "x"), g.lon),
        "lat": (("y", "x"), g.lat),
    }


def _matches_grid_spatial(rg: "Regridder", da: xr.DataArray) -> bool:
    """True when ``da`` trailing spatial dims match ``grid_in`` (or transposed)."""
    spatial = rg._spatial_dims(da)
    if len(spatial) != 2:
        return False
    try:
        raw = da.transpose(..., *spatial)
    except (ValueError, KeyError):
        return False
    shape = raw.shape[-2:]
    gin = rg.grid_in.shape
    return shape == gin or shape == (gin[1], gin[0])


# Source FST identity that must not survive remapping onto ``grid_out`` (#41).
_SOURCE_FST_KEYS = frozenset(
    {
        "fst_meta_records",
        "fst_ig1",
        "fst_ig2",
        "fst_ig3",
        "fst_ig4",
        "fst_grtyp",
        "ig1",
        "ig2",
        "ig3",
        "ig4",
        "ni",
        "nj",
        "grtyp",
        "grid",
    }
)


def _dst_fst_stamp(rg: "Regridder") -> Dict[str, Any]:
    """Destination tip-tac / size attrs for remapped Dataset / DataArray (#41)."""
    from aether.cut import _stamp_grid_attrs

    stamped = _stamp_grid_attrs(rg.grid_out)
    out = dict(stamped)
    out["fst_grtyp"] = stamped["grtyp"]
    out["fst_ig1"] = stamped["ig1"]
    out["fst_ig2"] = stamped["ig2"]
    out["fst_ig3"] = stamped["ig3"]
    out["fst_ig4"] = stamped["ig4"]
    return out


def _adopt_dst_fst_attrs(rg: "Regridder", attrs: Dict[str, Any]) -> Dict[str, Any]:
    """Keep product attrs; replace source FST grid tags with ``grid_out`` (#41)."""
    cleaned = {k: v for k, v in attrs.items() if k not in _SOURCE_FST_KEYS}
    cleaned.update(_dst_fst_stamp(rg))
    return cleaned


def _uv_level_chunk_size(n_dst: int, n_planes: int) -> int:
    """Planes per ``apply_uv`` slab; env ``AETHER_UV_LEVEL_CHUNK`` or auto (#42)."""
    raw = os.environ.get("AETHER_UV_LEVEL_CHUNK", "").strip().lower()
    if raw not in ("", "auto"):
        return max(1, int(raw))
    # ~12 f64 dest planes in the YY rotate/merge path; keep under ~2 GiB.
    bytes_per_plane = max(1, int(n_dst)) * 8 * 12
    budget = 2 * 1024**3
    chunk = max(1, budget // bytes_per_plane)
    return int(min(8, max(1, min(int(chunk), max(1, int(n_planes))))))


def apply_uv_level_chunked(
    rg: "Regridder",
    uu: np.ndarray,
    vv: np.ndarray,
    *,
    mode: str = "auto",
    extrap_value: Optional[float] = None,
) -> tuple:
    """``apply_uv`` over leading-dim slabs to bound peak RSS (#42)."""
    uu_a = np.asarray(uu)
    vv_a = np.asarray(vv)
    if uu_a.ndim <= 2:
        return rg.apply_uv(uu_a, vv_a, mode=mode, extrap_value=extrap_value, _uv_chunked=True)
    lead = uu_a.shape[:-2]
    flat_u = uu_a.reshape((-1,) + uu_a.shape[-2:])
    flat_v = vv_a.reshape((-1,) + vv_a.shape[-2:])
    n = int(flat_u.shape[0])
    n_dst = int(np.prod(rg.grid_out.shape))
    chunk = _uv_level_chunk_size(n_dst, n)
    out_u = np.empty((n,) + rg.grid_out.shape, dtype=np.float64)
    out_v = np.empty_like(out_u)
    for i0 in range(0, n, chunk):
        i1 = min(n, i0 + chunk)
        if i1 - i0 == 1:
            ou, ov = rg.apply_uv(
                flat_u[i0],
                flat_v[i0],
                mode=mode,
                extrap_value=extrap_value,
                _uv_chunked=True,
            )
            out_u[i0] = ou
            out_v[i0] = ov
        else:
            ou, ov = rg.apply_uv(
                flat_u[i0:i1],
                flat_v[i0:i1],
                mode=mode,
                extrap_value=extrap_value,
                _uv_chunked=True,
            )
            out_u[i0:i1] = ou
            out_v[i0:i1] = ov
    return out_u.reshape(lead + rg.grid_out.shape), out_v.reshape(lead + rg.grid_out.shape)


def apply_ndarray(rg: "Regridder", data: np.ndarray) -> Union[np.ndarray, np.ma.MaskedArray]:
    """Apply remapping to a numpy array (panel-U or COO weights)."""
    field, src_valid = src_valid_from_field(data, rg.land.src_mask, src_shape=rg.grid_in.shape)
    nsprd = int(rg.land.nsprd)
    panel_u = bool(getattr(rg, "_panel_u", False))
    nearest = rg.method is Method.NEAREST
    if nsprd > 0:
        if src_valid is None:
            if panel_u:
                fin = np.isfinite(field)
                if field.ndim > 2:
                    src_valid = np.all(fin.reshape((-1,) + rg.grid_in.shape), axis=0)
                elif field.ndim == 2:
                    src_valid = fin
                else:
                    raise AetherError(
                        "nsprd>0 requires src_mask, numpy.ma, or a 2-D field",
                        method=rg.method.value,
                    )
            else:
                raise AetherError(
                    "nsprd>0 requires src_mask or numpy.ma source mask",
                    method=rg.method.value,
                )
        yin_ny = int(getattr(rg, "_yin_ny", 0) or 0)
        if panel_u and yin_ny > 0:
            field, src_valid = spread_stacked_u(
                field,
                src_valid,
                nsprd,
                yin_ny,
                nearest=nearest,
                bdy=rg.src_bdy,
            )
        elif field.ndim == 2:
            field, src_valid = near_coast_spread(
                field,
                src_valid,
                nsprd,
                nearest=nearest,
                bdy=rg.src_bdy,
            )
        elif field.ndim > 2:
            lead = field.shape[:-2]
            flat = field.reshape((-1,) + rg.grid_in.shape)
            out_flat = np.empty_like(flat)
            wet2 = None
            for i in range(flat.shape[0]):
                fi, wet2 = near_coast_spread(
                    flat[i],
                    src_valid,
                    nsprd,
                    nearest=nearest,
                    bdy=rg.src_bdy,
                )
                out_flat[i] = fi
            field = out_flat.reshape(lead + rg.grid_in.shape)
            src_valid = wet2
        else:
            raise AetherError(
                "nsprd requires at least a 2-D horizontal field",
                shape=getattr(field, "shape", None),
            )
    want_ma = np.ma.isMaskedArray(data) or rg.land.active

    if panel_u:
        if src_valid is not None:
            land = ~np.asarray(src_valid, dtype=np.bool_)
            field = np.array(field, dtype=np.float64, copy=True)
            if field.ndim == 2:
                field[land] = np.nan
            else:
                field[..., land] = np.nan
        return _apply_panel_u(rg, field, want_ma=want_ma)

    weights = rg._weights_for_src_valid(src_valid)
    result = apply_weights(
        field,
        weights,
        out_shape=rg.grid_out.shape,
        extrap_value=rg.extrap_value,
        dtype=rg.apply_dtype,
    )
    if rg.nbdyf > 0:
        result = apply_nbdyf_rim(result, rg.nbdyf)
    result, dvalid = rg._post_land(result, weights, need_valid=want_ma)
    if want_ma and dvalid is not None:
        return np.ma.array(result, mask=~dvalid)
    return result


def regrid_da(rg: "Regridder", da: xr.DataArray, *, keep_attrs: bool) -> xr.DataArray:
    spatial = rg._spatial_dims(da)
    if len(spatial) != 2:
        raise MethodError(
            f"need 2 spatial dims; got {spatial}",
            variable=str(da.name),
            shape=getattr(da, "shape", None),
        )
    raw = da.transpose(..., *spatial)
    if np.ma.isMaskedArray(raw.data):
        data: Any = raw.data
    else:
        data = raw.values
    spatial_shape = data.shape[-2:]
    if spatial_shape != rg.grid_in.shape:
        if spatial_shape == (rg.grid_in.nx, rg.grid_in.ny):
            data = (
                np.ma.swapaxes(data, -1, -2)
                if np.ma.isMaskedArray(data)
                else np.swapaxes(data, -1, -2)
            )
        else:
            raise MethodError(
                f"data spatial shape {spatial_shape} != grid_in {rg.grid_in.shape}",
                variable=str(da.name),
                shape=spatial_shape,
            )
    out = apply_ndarray(rg, data)
    leading_dims = [d for d in da.dims if d not in spatial]
    coords = {d: da.coords[d] for d in leading_dims if d in da.coords}
    coords.update(_out_lonlat_coords(rg))
    if np.ma.isMaskedArray(out):
        data_out = np.ma.filled(out, np.nan)
        out_da = xr.DataArray(
            data_out,
            dims=tuple(leading_dims) + ("y", "x"),
            coords=coords,
            name=da.name,
        )
        out_da = out_da.where(~np.ma.getmaskarray(out))
    else:
        out_da = xr.DataArray(
            out,
            dims=tuple(leading_dims) + ("y", "x"),
            coords=coords,
            name=da.name,
        )
    if keep_attrs:
        out_da.attrs.update(_adopt_dst_fst_attrs(rg, dict(da.attrs)))
    else:
        out_da.attrs.update(_dst_fst_stamp(rg))
    return out_da


def _nomvar_upper(name: str, da: xr.DataArray) -> str:
    for key in ("fst_nomvar", "nomvar"):
        if key in da.attrs and da.attrs[key] is not None:
            return str(da.attrs[key]).strip().upper()
    return str(name).strip().upper()


def _is_uu(name: str, da: xr.DataArray) -> bool:
    if name in {"UU", "uu"}:
        return True
    return _nomvar_upper(name, da) == "UU"


def _is_vv(name: str, da: xr.DataArray) -> bool:
    if name in {"VV", "vv"}:
        return True
    return _nomvar_upper(name, da) == "VV"


def _is_wd(name: str, da: xr.DataArray) -> bool:
    return _nomvar_upper(name, da) == "WD"


def _field_for_apply(rg: "Regridder", da: xr.DataArray) -> tuple[Any, List[str]]:
    """Transpose spatial dims like :func:`regrid_da`; return array + leading dims."""
    spatial = rg._spatial_dims(da)
    if len(spatial) != 2:
        raise MethodError(
            f"need 2 spatial dims; got {spatial}",
            variable=str(da.name),
            shape=getattr(da, "shape", None),
        )
    raw = da.transpose(..., *spatial)
    if np.ma.isMaskedArray(raw.data):
        data: Any = raw.data
    else:
        data = raw.values
    spatial_shape = data.shape[-2:]
    if spatial_shape != rg.grid_in.shape:
        if spatial_shape == (rg.grid_in.nx, rg.grid_in.ny):
            data = (
                np.ma.swapaxes(data, -1, -2)
                if np.ma.isMaskedArray(data)
                else np.swapaxes(data, -1, -2)
            )
        else:
            raise MethodError(
                f"data spatial shape {spatial_shape} != grid_in {rg.grid_in.shape}",
                variable=str(da.name),
                shape=spatial_shape,
            )
    leading_dims = [d for d in da.dims if d not in spatial]
    return data, leading_dims


def _da_from_uv_out(
    rg: "Regridder",
    template: xr.DataArray,
    out: np.ndarray,
    leading_dims: List[str],
    *,
    keep_attrs: bool,
) -> xr.DataArray:
    coords = {d: template.coords[d] for d in leading_dims if d in template.coords}
    coords.update(_out_lonlat_coords(rg))
    out_da = xr.DataArray(
        np.asarray(out),
        dims=tuple(leading_dims) + ("y", "x"),
        coords=coords,
        name=template.name,
    )
    if keep_attrs:
        out_da.attrs.update(_adopt_dst_fst_attrs(rg, dict(template.attrs)))
    else:
        out_da.attrs.update(_dst_fst_stamp(rg))
    return out_da


def regrid_dataset(
    rg: "Regridder",
    indata: xr.Dataset,
    *,
    keep_attrs: bool,
    variables: Optional[Sequence[str]],
    exclude: Optional[Sequence[str]] = None,
) -> xr.Dataset:
    from aether.regridder import resolve_var_workers

    skip = {"lon", "lat", "longitude", "latitude", "rlon", "rlat", "x", "y"}
    exclude_set = {str(n) for n in (exclude or ())}
    if variables is not None:
        names = [v for v in variables if v not in exclude_set]
    else:
        # Skip CF bounds / other non-grid arrays that merely have ndim >= 2 (#35).
        names = [
            v
            for v in indata.data_vars
            if v not in skip and v not in exclude_set and _matches_grid_spatial(rg, indata[v])
        ]
    names = [n for n in names if "grid_mapping_name" not in indata[n].attrs]
    # Spooki aborts WD unless NEAREST; skip scalar remap of wind direction.
    if rg.method is not Method.NEAREST:
        names = [n for n in names if not _is_wd(n, indata[n])]

    uu_name = next((n for n in names if _is_uu(n, indata[n])), None)
    vv_name = next((n for n in names if _is_vv(n, indata[n])), None)
    uv_pair = (uu_name, vv_name) if uu_name is not None and vv_name is not None else None
    order_names = list(names)
    if uv_pair is not None:
        names = [n for n in names if n not in uv_pair]

    # #43: silent empty Dataset when nothing matches grid_in (e.g. single Yin panel).
    input_candidates = [
        v
        for v in indata.data_vars
        if v not in skip and v not in exclude_set and "grid_mapping_name" not in indata[v].attrs
    ]
    if not names and uv_pair is None and input_candidates:
        gin = rg.grid_in.shape
        if getattr(rg, "_panel_u", False):
            raise MethodError(
                f"no variables match stacked U grid_in shape {gin}; "
                "apply from_yin_yang remappers to the stacked yin+yang cube "
                "(e.g. open_fst(..., subgrid='all')), not a single panel",
                method=rg.method.value,
                shape=gin,
            )
        raise MethodError(
            f"no variables match grid_in shape {gin}",
            method=rg.method.value,
            shape=gin,
        )

    # Warm CSR / touched caches once before threading (skip empty panel-U COO).
    if not getattr(rg, "_panel_u", False):
        w0 = rg._masked_weights if rg._masked_weights is not None else rg.weights
        _ = w0.touched()
        # SpMV always uses float64 CSR (#44); warm that cache only.
        _ = w0.csr(np.float64)

    out_vars: Dict[str, xr.DataArray] = {}
    failures: List[tuple[str, Exception]] = []

    if uv_pair is not None:
        u_key, v_key = uv_pair
        try:
            uu_arr, uu_lead = _field_for_apply(rg, indata[u_key])
            vv_arr, vv_lead = _field_for_apply(rg, indata[v_key])
            uu_out, vv_out = apply_uv_level_chunked(rg, uu_arr, vv_arr)
            out_vars[u_key] = _da_from_uv_out(
                rg, indata[u_key], uu_out, uu_lead, keep_attrs=keep_attrs
            )
            out_vars[v_key] = _da_from_uv_out(
                rg, indata[v_key], vv_out, vv_lead, keep_attrs=keep_attrs
            )
        except AetherError as exc:
            failures.append((f"{u_key}/{v_key}", exc))

    n_workers = resolve_var_workers(len(names), rg.var_workers)

    def _one(name: str) -> tuple[str, Optional[xr.DataArray], Optional[Exception]]:
        try:
            return name, regrid_da(rg, indata[name], keep_attrs=keep_attrs), None
        except AetherError as exc:
            return name, None, exc

    if n_workers <= 1 or len(names) <= 1:
        for name in names:
            key, da, err = _one(name)
            if err is not None:
                failures.append((key, err))
            elif da is not None:
                out_vars[key] = da
    else:
        cpus = os.cpu_count() or 4
        blas_per = max(1, cpus // n_workers)

        def _one_limited(name: str):
            with _blas_thread_limit(blas_per):
                return _one(name)

        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_one_limited, n) for n in names]
            for fut in as_completed(futs):
                key, da, err = fut.result()
                if err is not None:
                    failures.append((key, err))
                elif da is not None:
                    out_vars[key] = da

    if failures:
        detail = "; ".join(f"{n}: {e}" for n, e in failures)
        raise MethodError(
            f"failed to regrid {len(failures)} variable(s): {detail}",
            method=rg.method.value,
        )
    ordered = {n: out_vars[n] for n in order_names if n in out_vars}
    ds_out = xr.Dataset(ordered)
    ds_out = ds_out.assign_coords(**_out_lonlat_coords(rg))
    base_attrs: Dict[str, Any] = dict(indata.attrs) if keep_attrs else {}
    ds_out.attrs.update(_adopt_dst_fst_attrs(rg, base_attrs))
    ds_out.attrs["aether_method"] = rg.method.value
    ds_out.attrs["history"] = (
        ds_out.attrs.get("history", "") + f"; aether {__version__} regrid method={rg.method.value}"
    ).lstrip("; ")
    return ds_out
