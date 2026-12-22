"""Tier-1 / Tier-2 xarray vertical remapper over ZRef and Visint engines."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import xarray as xr

from aether.errors import MethodError
from aether.vertical._axis import (
    Axis,
    find_vertical_dim,
    ptop_pa_from_value,
    _ptop_from_dataset,
)
from aether.vertical._levels_ns import levels as levels_ns
from aether.vertical._normalize import (
    normalize_vertical_extrap as normalize_extrap,
    normalize_vertical_method as normalize_method,
    to_zref_extrap,
    to_zref_method,
)

_SPATIAL_PAIRS = (("y", "x"), ("rlat", "rlon"), ("lat", "lon"))
_HEIGHT_KINDS = ("height_asl", "height_agl")
# Visint lnP family (pressure / hybrid / sigma / eta vcodes).
_PRESSURE_FAMILY = ("pressure", "hybrid", "sigma", "eta")
_DAM_UNITS = frozenset(
    {"dam", "decametre", "decameters", "decametres", "decameter"}
)
_METRE_UNITS = frozenset({"m", "metre", "metres", "meter", "meters"})


def _spatial_dims(da: xr.DataArray) -> List[str]:
    for pair in _SPATIAL_PAIRS:
        if all(p in da.dims for p in pair):
            return list(pair)
    return list(da.dims[-2:])


def _coerce_dst_axis(dst: Union[Axis, Sequence[float], np.ndarray]) -> Axis:
    if isinstance(dst, Axis):
        return dst
    return levels_ns.pressure_hpa(dst)


def _coerce_src_axis(src: Union[Axis, Sequence[float], np.ndarray]) -> Axis:
    if isinstance(src, Axis):
        return src
    return levels_ns.pressure_hpa(src)


def _pair_guides(
    above: Optional[float], below: Optional[float]
) -> Tuple[float, float]:
    if above is None and below is None:
        nan = float("nan")
        return nan, nan
    if above is None:
        v = float(below)
        return v, v
    if below is None:
        v = float(above)
        return v, v
    return float(above), float(below)


def _to_metres(
    arr: np.ndarray,
    units: Optional[str],
    dest_m: np.ndarray,
) -> np.ndarray:
    """Convert GZ / height values to metres.

    Prefer ``units``: ``dam`` / ``decametre(s)`` scale ×10. If units are metres,
    leave unchanged. Missing units: RPN/Spooki GZ is dam — upper-air columns
    routinely exceed 5000 dam (~50 km), so a nanmax<5000 heuristic fails; use
    median vs dest metres (mid-troposphere dam looks far too short in metres).
    """
    out = np.ascontiguousarray(np.asarray(arr, dtype=np.float64))
    u = None if units is None else str(units).strip().lower().replace(" ", "")
    if u in _DAM_UNITS:
        return out * 10.0
    if u in _METRE_UNITS:
        return out
    dest = np.asarray(dest_m, dtype=np.float64)
    dest_max = float(np.nanmax(np.abs(dest))) if dest.size else 0.0
    if dest_max <= 0.0 or out.size < 1:
        return out
    src_med = float(np.nanmedian(np.abs(out)))
    # Mid-column GZ in dam is O(100–2000); in metres for the same levels O(1e3–2e4).
    # If the median is well below the dest metre range, treat as dam.
    if src_med > 0.0 and src_med < 0.45 * dest_max:
        return out * 10.0
    src_max = float(np.nanmax(np.abs(out)))
    if src_max < 5000.0 and dest_max > 1000.0:
        return out * 10.0
    return out


def _default_gz_units(da: Optional[xr.DataArray], units: Optional[str]) -> Optional[str]:
    """RPN GZ without units is dam (open_fst often omits ``units``)."""
    if units is not None and str(units).strip():
        return units
    if da is None:
        return "dam"
    nom = str(
        da.attrs.get("fst_nomvar") or da.attrs.get("nomvar") or da.name or ""
    ).strip().upper()
    if nom == "GZ" or nom.startswith("GZ"):
        return "dam"
    return units


def _as_da_or_array(raw: Any) -> Tuple[np.ndarray, Optional[str]]:
    if isinstance(raw, xr.DataArray):
        return np.asarray(raw.values), raw.attrs.get("units")
    return np.asarray(raw), None


def _lookup_named(
    context: Union[xr.Dataset, xr.DataArray], name: str
) -> Optional[xr.DataArray]:
    if not isinstance(context, xr.Dataset):
        return None
    if name in context:
        return context[name]
    want = str(name).strip().upper()
    for n, da in context.data_vars.items():
        nom = str(da.attrs.get("fst_nomvar") or da.attrs.get("nomvar") or n).strip()
        if nom.upper() == want or str(n).strip().upper() == want:
            return da
    return None


def _reshape_lev_yx(
    vals: np.ndarray,
    *,
    n_src: int,
    n_leading: int,
    ny: int,
    nx: int,
) -> np.ndarray:
    """Return ``(n_ij, n_src)`` from a 3-D GZ cube."""
    arr = np.ascontiguousarray(np.asarray(vals, dtype=np.float64))
    n_ij = n_leading * ny * nx
    if arr.ndim == 2 and arr.shape == (n_ij, n_src):
        return arr
    if arr.ndim == 2 and arr.shape == (ny * nx, n_src) and n_leading > 1:
        tiled = np.broadcast_to(arr, (n_leading, ny * nx, n_src))
        return np.ascontiguousarray(tiled.reshape(n_ij, n_src))
    if arr.ndim >= 3 and arr.shape[-3:] == (n_src, ny, nx):
        core = arr.reshape(-1, n_src, ny, nx)
        if core.shape[0] == 1 and n_leading > 1:
            core = np.broadcast_to(core, (n_leading, n_src, ny, nx))
        elif core.shape[0] != n_leading:
            raise MethodError(
                f"GZ leading size {core.shape[0]} incompatible with {n_leading}",
                shape=arr.shape,
            )
        return np.moveaxis(np.ascontiguousarray(core), 1, -1).reshape(n_ij, n_src)
    raise MethodError(
        f"GZ shape {arr.shape} incompatible with n_src={n_src}, ny={ny}, nx={nx}",
        shape=arr.shape,
    )


def _resolve_gz_cube(
    *,
    surface: Any,
    companions: Dict[str, Any],
    context: Union[xr.Dataset, xr.DataArray],
    n_src: int,
    n_leading: int,
    ny: int,
    nx: int,
    dest_m: np.ndarray,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Return ``(gz_m (n_ij, n_src), gz_sfc_m or None)`` in metres."""
    raw = None
    units = None
    gz_da: Optional[xr.DataArray] = None
    if companions.get("gz") is not None:
        raw, units = _as_da_or_array(companions["gz"])
        if isinstance(companions["gz"], xr.DataArray):
            gz_da = companions["gz"]
            units = companions["gz"].attrs.get("units")
    elif isinstance(surface, str) and str(surface).strip().upper() == "GZ":
        da = _lookup_named(context, "GZ")
        if da is None:
            raise MethodError("surface='GZ' but no GZ variable in Dataset")
        gz_da = da
        raw, units = np.asarray(da.values), da.attrs.get("units")
    elif surface is not None and not isinstance(surface, str):
        raw, units = _as_da_or_array(surface)
        if isinstance(surface, xr.DataArray):
            gz_da = surface
    else:
        da = _lookup_named(context, "GZ")
        if da is not None:
            gz_da = da
            raw, units = np.asarray(da.values), da.attrs.get("units")
    if raw is None:
        raise MethodError(
            "pressure/hybrid/sigma → height needs a 3-D GZ cube; "
            "pass companions={'gz': ...}, surface='GZ', or a GZ data_var"
        )
    units = _default_gz_units(gz_da, units)
    gz = _to_metres(raw, units, dest_m)
    cube = _reshape_lev_yx(
        gz, n_src=n_src, n_leading=n_leading, ny=ny, nx=nx
    )

    sfc = None
    sfc_units = units
    if companions.get("gz_sfc") is not None:
        sfc, sfc_units = _as_da_or_array(companions["gz_sfc"])
        if isinstance(companions["gz_sfc"], xr.DataArray):
            sfc_units = companions["gz_sfc"].attrs.get("units")
    n_ij = n_leading * ny * nx
    sfc_m: Optional[np.ndarray] = None
    if sfc is not None:
        sfc_m = _to_metres(sfc, sfc_units, dest_m).reshape(-1)
        if sfc_m.size == 1:
            sfc_m = np.full(n_ij, float(sfc_m[0]), dtype=np.float64)
        elif sfc_m.size == ny * nx and n_leading > 1:
            sfc_m = np.broadcast_to(sfc_m, (n_leading, ny * nx)).reshape(n_ij)
        elif sfc_m.size != n_ij:
            raise MethodError(
                f"surface GZ size {sfc_m.size} incompatible with n_ij={n_ij}",
                shape=np.asarray(sfc).shape,
            )
    return cube, sfc_m


def _p0_to_mb(p0: np.ndarray, units: Optional[str] = None) -> np.ndarray:
    arr = np.ascontiguousarray(np.asarray(p0, dtype=np.float64).reshape(-1))
    if arr.size < 1:
        raise ValueError("P0 must be non-empty")
    u = None if units is None else str(units).strip().lower().replace(" ", "")
    if u in ("pa", "pascal", "pascals"):
        return arr / 100.0
    if u in ("hpa", "mb", "mbar", "millibar", "hectopascal"):
        return arr
    # Heuristic: values >> 2000 are Pa
    if float(np.nanmedian(np.abs(arr))) > 2000.0:
        return arr / 100.0
    return arr


def _resolve_p0_mb(
    *,
    surface: Any,
    companions: Optional[Dict[str, Any]],
    context: Union[xr.Dataset, xr.DataArray],
    n_ij: int,
    ny: int,
    nx: int,
    leading_shape: Tuple[int, ...],
) -> np.ndarray:
    raw = None
    units = None
    if companions and "p0" in companions:
        raw = companions["p0"]
    elif surface is not None:
        raw = surface
    else:
        # Destination-first pressure↔hybrid/sigma: allow bare Dataset apply with P0.
        if isinstance(context, xr.Dataset):
            for key in ("P0", "p0", "Pressure_Sfc"):
                if key in context:
                    raw = context[key]
                    break
        if raw is None:
            raise MethodError(
                "pressure↔hybrid/sigma remapping needs surface pressure; "
                "pass surface='P0' or companions={'p0': ...}"
            )

    if isinstance(raw, str):
        if not isinstance(context, xr.Dataset):
            raise MethodError(
                f"surface={raw!r} requires a Dataset apply (or pass a DataArray P0)"
            )
        if raw not in context:
            raise MethodError(f"surface pressure variable {raw!r} not in Dataset")
        da = context[raw]
        units = da.attrs.get("units")
        vals = np.asarray(da.values)
    elif isinstance(raw, xr.DataArray):
        units = raw.attrs.get("units")
        vals = np.asarray(raw.values)
    else:
        vals = np.asarray(raw)

    flat = _p0_to_mb(vals, units=None if units is None else str(units))
    if flat.size == 1:
        return np.ascontiguousarray(np.broadcast_to(flat, (n_ij,)).copy())
    if flat.size == n_ij:
        return flat
    # Common: P0 is (…, y, x) without vertical
    try:
        reshaped = np.asarray(vals, dtype=np.float64)
        if reshaped.ndim >= 2 and reshaped.shape[-2:] == (ny, nx):
            leading = int(np.prod(leading_shape, dtype=np.int64)) if leading_shape else 1
            if reshaped.size == leading * ny * nx:
                return _p0_to_mb(reshaped.reshape(-1), units=None if units is None else str(units))
    except Exception:
        pass
    raise MethodError(
        f"P0 size {flat.size} incompatible with n_ij={n_ij} "
        f"(expected 1, n_ij, or leading×ny×nx)",
        shape=vals.shape,
    )


def _resolve_optional_p0_ls_mb(
    *,
    companions: Optional[Dict[str, Any]],
    context: Union[xr.Dataset, xr.DataArray],
    n_ij: int,
    ny: int,
    nx: int,
    leading_shape: Tuple[int, ...],
) -> Optional[np.ndarray]:
    """SLEVE LS surface pressure from ``companions['p0_ls']`` / ``P0LS``; else None."""
    raw = None
    if companions and companions.get("p0_ls") is not None:
        raw = companions["p0_ls"]
    elif isinstance(context, xr.Dataset):
        for key in ("P0LS", "p0_ls", "P0ls"):
            if key in context:
                raw = context[key]
                break
    if raw is None:
        return None
    return _resolve_p0_mb(
        surface=None,
        companions={"p0": raw},
        context=context,
        n_ij=n_ij,
        ny=ny,
        nx=nx,
        leading_shape=leading_shape,
    )


def _resolve_ptop_pa(
    *,
    companions: Optional[Dict[str, Any]],
    context: Union[xr.Dataset, xr.DataArray],
) -> Optional[float]:
    """ETA top pressure (Pa) from companions / Dataset ``PT`` (vgrid ``ptop_8``)."""
    if companions:
        for key in ("ptop", "pt", "PT", "ptop_pa", "ptop_hpa"):
            if companions.get(key) is None:
                continue
            raw = companions[key]
            units = None
            if isinstance(raw, xr.DataArray):
                units = raw.attrs.get("units")
                raw = raw.values
            if key == "ptop_pa":
                units = "Pa"
            elif key == "ptop_hpa":
                units = "hPa"
            got = ptop_pa_from_value(raw, units=None if units is None else str(units))
            if got is not None:
                return got
    if isinstance(context, xr.Dataset):
        return _ptop_from_dataset(context)
    if isinstance(context, xr.DataArray):
        return ptop_pa_from_value(context.attrs.get("aether_ptop_pa"), units="Pa")
    return None


def _upgrade_sigma_to_eta(axis: Axis, ptop_pa: Optional[float]) -> Axis:
    """boreal-io ``SIGMA_1001`` + Spooki ``PT`` → vgrid ETA 1002."""
    if ptop_pa is None or axis.kind != "sigma":
        return axis
    dim = axis.dim_name or "vertical"
    return Axis.eta(axis.values, ptop_pa=float(ptop_pa), dim_name=dim)


class VerticalRemapper:
    """xarray-friendly vertical remapper (Tier 1 destination-first or Tier 2 src/dst)."""

    def __init__(
        self,
        *axes: Union[Axis, Sequence[float], np.ndarray],
        method: str = "linear",
        extrap: str = "clamp",
        surface: Any = None,
        companions: Optional[Dict[str, Any]] = None,
        vertical_dim: Optional[str] = None,
        extrap_value_above: Optional[float] = None,
        extrap_value_below: Optional[float] = None,
    ) -> None:
        if len(axes) == 1:
            self._src: Optional[Axis] = None
            self._dst = _coerce_dst_axis(axes[0])
        elif len(axes) == 2:
            self._src = _coerce_src_axis(axes[0])
            self._dst = _coerce_dst_axis(axes[1])
        else:
            raise TypeError(
                "VerticalRemapper(dst, ...) or VerticalRemapper(src, dst, ...); "
                f"got {len(axes)} positional axis argument(s)"
            )
        self.method = normalize_method(method)
        self.extrap = normalize_extrap(extrap)
        self.surface = surface
        self.companions = dict(companions) if companions else {}
        self.vertical_dim = vertical_dim
        self.extrap_value_above, self.extrap_value_below = _pair_guides(
            extrap_value_above, extrap_value_below
        )
        self._cache: Dict[Tuple[Any, ...], Any] = {}

        if self._src is not None and self._src.requires_surface_pressure:
            if self._dst.kind in _PRESSURE_FAMILY:
                if self.surface is None and "p0" not in self.companions:
                    raise MethodError(
                        "hybrid/sigma source requires surface='P0' or companions={'p0': ...}"
                    )
            elif self._dst.kind not in _HEIGHT_KINDS:
                raise MethodError(
                    f"Tier-1/2 only supports hybrid/sigma → pressure-family or height "
                    f"(got dst kind={self._dst.kind!r}); use VerticalInterpolator",
                    method=f"{self._src.kind}->{self._dst.kind}",
                )

    def __call__(
        self,
        indata: Union[xr.Dataset, xr.DataArray],
        *,
        keep_attrs: bool = True,
        variables: Optional[Sequence[str]] = None,
    ) -> Union[xr.Dataset, xr.DataArray]:
        if isinstance(indata, xr.DataArray):
            return self._remap_da(indata, keep_attrs=keep_attrs, context=indata)
        if isinstance(indata, xr.Dataset):
            return self._remap_dataset(indata, keep_attrs=keep_attrs, variables=variables)
        raise TypeError(f"unsupported input type: {type(indata)}")

    def _remap_dataset(
        self,
        ds: xr.Dataset,
        *,
        keep_attrs: bool,
        variables: Optional[Sequence[str]],
    ) -> xr.Dataset:
        if variables is not None:
            names = list(variables)
        else:
            names = []
            for n, da in ds.data_vars.items():
                if "grid_mapping_name" in da.attrs:
                    continue
                try:
                    find_vertical_dim(da, self.vertical_dim)
                except MethodError:
                    continue
                names.append(n)
        if not names:
            raise MethodError("no data variables with a vertical dimension to remap")

        out_vars = {
            n: self._remap_da(ds[n], keep_attrs=keep_attrs, context=ds) for n in names
        }
        # Pass through non-vertical vars unchanged
        for n, da in ds.data_vars.items():
            if n not in out_vars:
                out_vars[n] = da
        ds_out = xr.Dataset(out_vars)
        if keep_attrs:
            ds_out.attrs.update(ds.attrs)
        hist = str(ds_out.attrs.get("history", ""))
        ds_out.attrs["history"] = (
            hist
            + f"; aether VerticalRemapper {self.method}/{self.extrap} "
            + f"{self._describe_transition()} → {list(self._dst_coord_values())}"
        ).lstrip("; ")
        return ds_out

    def _describe_transition(self) -> str:
        src = self._src.kind if self._src is not None else "?"
        return f"{src}->{self._dst.kind}"

    def _dst_coord_values(self) -> np.ndarray:
        if self._dst.kind == "pressure":
            return self._dst.pressure_hpa()
        return self._dst.values

    def _remap_da(
        self,
        da: xr.DataArray,
        *,
        keep_attrs: bool,
        context: Union[xr.Dataset, xr.DataArray],
    ) -> xr.DataArray:
        vdim = find_vertical_dim(da, self.vertical_dim)
        spatial = _spatial_dims(da)
        if len(spatial) != 2:
            raise MethodError(
                f"need 2 spatial dims; got {spatial}",
                variable=str(da.name),
            )
        leading = [d for d in da.dims if d not in (vdim, *spatial)]
        ordered = (*leading, vdim, *spatial)

        ptop_pa = _resolve_ptop_pa(companions=self.companions, context=context)
        if self._src is not None:
            src = _upgrade_sigma_to_eta(self._src, ptop_pa)
        elif isinstance(context, xr.Dataset):
            merged = da.copy(deep=False)
            for k, v in context.attrs.items():
                if k not in merged.attrs:
                    merged.attrs[k] = v
            if ptop_pa is not None:
                merged.attrs["aether_ptop_pa"] = float(ptop_pa)
            src = Axis.from_dataarray(merged, vertical_dim=vdim)
            src = _upgrade_sigma_to_eta(src, ptop_pa)
        else:
            merged = da
            if ptop_pa is not None and "aether_ptop_pa" not in da.attrs:
                merged = da.copy(deep=False)
                merged.attrs["aether_ptop_pa"] = float(ptop_pa)
            src = Axis.from_dataarray(merged, vertical_dim=vdim)
            src = _upgrade_sigma_to_eta(src, ptop_pa)
        dst = _upgrade_sigma_to_eta(self._dst, ptop_pa)

        if src.same_as(dst) and src.kind == dst.kind and src.kind in (
            "pressure",
            *_HEIGHT_KINDS,
        ):
            out = da.transpose(*ordered) if tuple(da.dims) != ordered else da
            # Ensure dest coord name matches dst.dim_name preference
            return self._stamp(out, keep_attrs=keep_attrs, src=src, dst=dst, vdim=vdim)

        if tuple(da.dims) == ordered:
            arr = da.values
        else:
            arr = da.transpose(*ordered).values
        ny, nx = int(arr.shape[-2]), int(arr.shape[-1])
        n_src = int(arr.shape[-3])
        n_leading = int(np.prod(arr.shape[: len(leading)], dtype=np.int64)) if leading else 1
        n_ij = n_leading * ny * nx
        leading_shape = tuple(int(arr.shape[i]) for i in range(len(leading)))

        if src.kind == "pressure" and dst.kind == "pressure":
            out_vals = self._pres_to_pres(
                arr,
                src=src,
                dst=dst,
                n_src=n_src,
                n_leading=n_leading,
                ny=ny,
                nx=nx,
                leading=bool(leading),
            )
        elif src.kind in _PRESSURE_FAMILY and dst.kind in _PRESSURE_FAMILY:
            # Visint lnP FindPos: any pressure/hybrid/sigma pair (Spooki IV).
            p0_mb = _resolve_p0_mb(
                surface=self.surface,
                companions=self.companions,
                context=context,
                n_ij=n_ij,
                ny=ny,
                nx=nx,
                leading_shape=leading_shape,
            )
            p0_ls_mb = _resolve_optional_p0_ls_mb(
                companions=self.companions,
                context=context,
                n_ij=n_ij,
                ny=ny,
                nx=nx,
                leading_shape=leading_shape,
            )
            out_vals = self._visint_pressure_family(
                arr,
                src=src,
                dst=dst,
                p0_mb=p0_mb,
                p0_ls_mb=p0_ls_mb,
                n_src=n_src,
                n_leading=n_leading,
                ny=ny,
                nx=nx,
                leading=bool(leading),
            )
        elif src.kind in _HEIGHT_KINDS and dst.kind == src.kind:
            out_vals = self._height_same_kind(
                arr,
                src=src,
                dst=dst,
                n_src=n_src,
                n_leading=n_leading,
                ny=ny,
                nx=nx,
                leading=bool(leading),
            )
        elif src.kind in ("pressure", "hybrid", "sigma", "eta") and dst.kind in _HEIGHT_KINDS:
            dest_m = np.ascontiguousarray(dst.values, dtype=np.float64)
            gz_m, gz_sfc = _resolve_gz_cube(
                surface=self.surface,
                companions=self.companions,
                context=context,
                n_src=n_src,
                n_leading=n_leading,
                ny=ny,
                nx=nx,
                dest_m=dest_m,
            )
            v_src = gz_m
            if dst.kind == "height_agl" and gz_sfc is not None:
                v_src = gz_m - gz_sfc[:, None]
            out_vals = self._interp_along_height(
                arr,
                v_src=v_src,
                dst=dst,
                n_src=n_src,
                n_leading=n_leading,
                ny=ny,
                nx=nx,
                leading=bool(leading),
            )
        else:
            raise MethodError(
                f"unsupported vertical transition {src.kind!r} → {dst.kind!r}; "
                f"Tier-1/2 wires pressure/hybrid/sigma↔pressure/hybrid/sigma, "
                f"height↔height (same kind), and pressure/hybrid/sigma→height. "
                f"Use VerticalInterpolator / kernels (Tier 3) for surface*",
                method=f"{src.kind}->{dst.kind}",
            )

        out_dim = dst.dim_name or vdim
        coords: Dict[str, Any] = {d: da.coords[d] for d in leading if d in da.coords}
        coords[out_dim] = (out_dim, self._dst_coord_values())
        for s in spatial:
            if s in da.coords:
                coords[s] = da.coords[s]
        for name in ("lon", "lat"):
            if name in da.coords:
                coords[name] = da.coords[name]

        out_da = xr.DataArray(
            out_vals,
            dims=tuple(leading) + (out_dim,) + tuple(spatial),
            coords=coords,
            name=da.name,
            attrs=dict(da.attrs) if keep_attrs else {},
        )
        return self._stamp(out_da, keep_attrs=keep_attrs, src=src, dst=dst, vdim=out_dim)

    def _stamp(
        self,
        da: xr.DataArray,
        *,
        keep_attrs: bool,
        src: Axis,
        dst: Axis,
        vdim: str,
    ) -> xr.DataArray:
        out = da
        if keep_attrs:
            out = out.copy() if out is da else out
            out.attrs.update(da.attrs)
        else:
            out = da.copy()
            out.attrs.clear()
        out.attrs["aether_vertical_method"] = self.method
        out.attrs["aether_vertical_extrap"] = self.extrap
        out.attrs["aether_vertical_src_kind"] = src.kind
        out.attrs["aether_vertical_dst_kind"] = dst.kind
        if vdim in out.coords and dst.kind == "pressure":
            out[vdim].attrs.setdefault("units", "hPa")
            out[vdim].attrs.setdefault("standard_name", "air_pressure")
            out[vdim].attrs.setdefault("positive", "down")
        elif vdim in out.coords and dst.kind == "hybrid":
            out[vdim].attrs.setdefault("units", "1")
            out[vdim].attrs.setdefault(
                "standard_name", "atmosphere_hybrid_sigma_pressure_coordinate"
            )
            out[vdim].attrs.setdefault("positive", "down")
            if dst.vcode is not None:
                out[vdim].attrs.setdefault("fst_vcode", int(dst.vcode))
            out[vdim].attrs.setdefault("fst_vctype", "HYBRID")
        elif vdim in out.coords and dst.kind == "sigma":
            out[vdim].attrs.setdefault("units", "1")
            out[vdim].attrs.setdefault("standard_name", "atmosphere_sigma_coordinate")
            out[vdim].attrs.setdefault("positive", "down")
            out[vdim].attrs.setdefault("fst_vctype", "SIGMA")
        elif vdim in out.coords and dst.kind == "eta":
            out[vdim].attrs.setdefault("units", "1")
            out[vdim].attrs.setdefault("standard_name", "atmosphere_sigma_coordinate")
            out[vdim].attrs.setdefault("positive", "down")
            out[vdim].attrs.setdefault("fst_vcode", 1002)
            out[vdim].attrs.setdefault("fst_vctype", "ETA")
            if dst.pref is not None:
                out[vdim].attrs.setdefault("aether_ptop_pa", float(dst.pref))
        elif vdim in out.coords and dst.kind == "height_asl":
            out[vdim].attrs.setdefault("units", "m")
            out[vdim].attrs.setdefault("standard_name", "height")
            out[vdim].attrs.setdefault("positive", "up")
        elif vdim in out.coords and dst.kind == "height_agl":
            out[vdim].attrs.setdefault("units", "m")
            out[vdim].attrs.setdefault("standard_name", "height_above_ground")
            out[vdim].attrs.setdefault("positive", "up")
        return out

    def _pres_to_pres(
        self,
        arr: np.ndarray,
        *,
        src: Axis,
        dst: Axis,
        n_src: int,
        n_leading: int,
        ny: int,
        nx: int,
        leading: bool,
    ) -> np.ndarray:
        from aether.vertical._zref import LVL_PRES, ZRefInterpolator

        src_mb = src.pressure_hpa()
        dst_mb = dst.pressure_hpa()
        n_dst = int(dst_mb.size)
        if int(src_mb.size) != n_src:
            raise MethodError(
                f"source level count {src_mb.size} != data vertical size {n_src}",
                n_src=n_src,
                n_dst=n_dst,
            )

        key = ("zref", src.fingerprint(), dst.fingerprint(), nx, n_leading * ny)
        zr = self._cache.get(key)
        if zr is None:
            zr = ZRefInterpolator()
            zr.set_option("INTERP_DEGREE", to_zref_method(self.method))
            zr.set_option("EXTRAP_DEGREE", to_zref_extrap(self.extrap))
            zr.define(
                dst_type=LVL_PRES,
                dst_levels=dst_mb,
                src_type=LVL_PRES,
                src_levels=src_mb,
                ni=nx,
                nj=ny * n_leading,
            )
            self._cache[key] = zr

        use_zyx = (
            self.method == "linear"
            and self.extrap == "clamped"
            and zr._posn is not None
            and arr.dtype in (np.float32, np.float64)
        )
        if use_zyx:
            from aether import _mojo

            if _mojo.available():
                try:
                    state_zyx = np.ascontiguousarray(arr)
                    if leading:
                        state_zyx = state_zyx.reshape(n_leading, n_src, ny, nx)
                    else:
                        state_zyx = state_zyx.reshape(n_src, ny, nx)
                    out = _mojo.interp_linear_uniform_zyx(
                        zr._v_src[0],
                        state_zyx,
                        zr._v_dst[0],
                        zr._posn[0],
                    )
                    if not leading and out.ndim == 4:
                        out = out[0]
                    return np.asarray(out, dtype=arr.dtype)
                except Exception:
                    pass

        arr_c = np.ascontiguousarray(arr)
        n_ij = n_leading * ny * nx
        state = np.moveaxis(arr_c.reshape(n_leading, n_src, ny, nx), 1, -1).reshape(
            n_ij, n_src
        )
        out_cols = zr.interp(state)
        if isinstance(out_cols, tuple):
            out_cols = out_cols[0]
        out = (
            np.asarray(out_cols, dtype=np.float64)
            .reshape(n_leading, ny, nx, n_dst)
            .transpose(0, 3, 1, 2)
        )
        if not leading:
            out = out[0]
        return _cast_like(out, arr.dtype)

    def _visint_pressure_family(
        self,
        arr: np.ndarray,
        *,
        src: Axis,
        dst: Axis,
        p0_mb: np.ndarray,
        n_src: int,
        n_leading: int,
        ny: int,
        nx: int,
        leading: bool,
        p0_ls_mb: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Visint remap for hybrid/sigma ↔ pressure (and the former hybrid→pressure path)."""
        from aether.vertical._visint import VerticalInterpolator

        src_g = src.to_vertical_grid()
        dst_g = dst.to_vertical_grid()
        n_dst = dst.n_lev
        n_ij = n_leading * ny * nx
        if p0_mb.size != n_ij:
            raise MethodError(f"P0 n_ij {p0_mb.size} != {n_ij}")

        p0_key = (float(p0_mb[0]), float(p0_mb[-1]), float(np.mean(p0_mb)), n_ij)
        p0ls_key = None
        if p0_ls_mb is not None:
            if p0_ls_mb.size != n_ij:
                raise MethodError(f"P0LS n_ij {p0_ls_mb.size} != {n_ij}")
            p0ls_key = (
                float(p0_ls_mb[0]),
                float(p0_ls_mb[-1]),
                float(np.mean(p0_ls_mb)),
                n_ij,
            )
        cache_key = (
            "visint",
            src.fingerprint(),
            dst.fingerprint(),
            n_ij,
            p0_key,
            p0ls_key,
            self.method,
            self.extrap,
        )
        vi = self._cache.get(cache_key)
        if vi is None:
            vi = VerticalInterpolator()
            vi.videfset(dst_g, src_g, p0_mb, p0_ls_mb=p0_ls_mb)
            vi.visetopt("interptype", self.method)
            vi.visetopt("extraptype", self.extrap)
            self._cache[cache_key] = vi

        arr_c = np.ascontiguousarray(arr)
        state = np.moveaxis(arr_c.reshape(n_leading, n_src, ny, nx), 1, -1).reshape(
            n_ij, n_src
        )
        # FIXED / LAPSERATE guides (Spooki --valueAbove/--valueBelow); default 0
        # in visint would zero-fill extrapolated levels (boreal-postproc IV/41).
        out_cols = vi.visint(
            state,
            extrap_guide_down=self.extrap_value_below,
            extrap_guide_up=self.extrap_value_above,
        )
        if isinstance(out_cols, tuple):
            out_cols = out_cols[0]
        out = (
            np.asarray(out_cols, dtype=np.float64)
            .reshape(n_leading, ny, nx, n_dst)
            .transpose(0, 3, 1, 2)
        )
        if not leading:
            out = out[0]
        return _cast_like(out, arr.dtype)

    # Back-compat alias for callers / older tests.
    _hybrid_to_pres = _visint_pressure_family

    def _height_same_kind(
        self,
        arr: np.ndarray,
        *,
        src: Axis,
        dst: Axis,
        n_src: int,
        n_leading: int,
        ny: int,
        nx: int,
        leading: bool,
    ) -> np.ndarray:
        dest_m = np.ascontiguousarray(dst.values, dtype=np.float64)
        src_m = _to_metres(src.values, src.units, dest_m)
        n_ij = n_leading * ny * nx
        v_src = np.broadcast_to(src_m.reshape(1, -1), (n_ij, src_m.size)).copy()
        return self._interp_along_height(
            arr,
            v_src=v_src,
            dst=dst,
            n_src=n_src,
            n_leading=n_leading,
            ny=ny,
            nx=nx,
            leading=leading,
        )

    def _interp_along_height(
        self,
        arr: np.ndarray,
        *,
        v_src: np.ndarray,
        dst: Axis,
        n_src: int,
        n_leading: int,
        ny: int,
        nx: int,
        leading: bool,
    ) -> np.ndarray:
        from aether.vertical._api import (
            find_pos,
            interp_cubic_lagrange,
            interp_linear,
            interp_nearest,
        )

        dest_m = np.ascontiguousarray(dst.values, dtype=np.float64)
        n_dst = int(dest_m.size)
        n_ij = n_leading * ny * nx
        if int(v_src.shape[0]) != n_ij or int(v_src.shape[1]) != n_src:
            raise MethodError(
                f"height coordinate shape {v_src.shape} != {(n_ij, n_src)}",
                shape=v_src.shape,
            )
        arr_c = np.ascontiguousarray(arr)
        state = np.moveaxis(arr_c.reshape(n_leading, n_src, ny, nx), 1, -1).reshape(
            n_ij, n_src
        )
        v_dst = np.broadcast_to(dest_m.reshape(1, -1), (n_ij, n_dst)).copy()
        v_src_c = np.ascontiguousarray(v_src, dtype=np.float64)
        posn = find_pos(v_src_c, v_dst)
        # Spooki LAPSRATE --valueAbove/--valueBelow are slopes per dam (native
        # GZ). Height remaps run in metres after _to_metres, so scale guides ×0.1
        # (IV/46). FIXED fills are absolute — leave unchanged.
        guide_down = self.extrap_value_below
        guide_up = self.extrap_value_above
        if self.extrap == "lapserate":
            if guide_down is not None:
                guide_down = float(guide_down) * 0.1
            if guide_up is not None:
                guide_up = float(guide_up) * 0.1
        kw = dict(
            extrap=self.extrap,
            extrap_guide_down=guide_down,
            extrap_guide_up=guide_up,
        )
        if self.method == "linear":
            out_cols = interp_linear(v_src_c, state, v_dst, posn, **kw)
        elif self.method == "nearestneighbour":
            out_cols = interp_nearest(v_src_c, state, v_dst, posn, **kw)
        elif self.method == "cubiclagrange":
            out_cols = interp_cubic_lagrange(v_src_c, state, v_dst, posn, **kw)
        else:
            raise MethodError(
                f"height remap method {self.method!r} not supported on Tier 1 "
                f"(use linear or nearest)",
                method=self.method,
            )
        out = (
            np.asarray(out_cols, dtype=np.float64)
            .reshape(n_leading, ny, nx, n_dst)
            .transpose(0, 3, 1, 2)
        )
        if not leading:
            out = out[0]
        return _cast_like(out, arr.dtype)


def _cast_like(out: np.ndarray, dtype: np.dtype) -> np.ndarray:
    if np.issubdtype(dtype, np.floating) and dtype != np.float64:
        with np.errstate(over="ignore", invalid="ignore"):
            return np.asarray(out, dtype=dtype)
    return np.asarray(out, dtype=dtype, copy=False)


def vinterp(
    indata: Union[xr.Dataset, xr.DataArray],
    to: Union[Axis, Sequence[float], np.ndarray],
    *,
    method: str = "linear",
    extrap: str = "clamp",
    surface: Any = None,
    companions: Optional[Dict[str, Any]] = None,
    vertical_dim: Optional[str] = None,
    variables: Optional[Sequence[str]] = None,
    keep_attrs: bool = True,
    extrap_value_above: Optional[float] = None,
    extrap_value_below: Optional[float] = None,
) -> Union[xr.Dataset, xr.DataArray]:
    """Interpolate ``indata`` onto destination levels (Tier-1 one-liner)."""
    vr = VerticalRemapper(
        to,
        method=method,
        extrap=extrap,
        surface=surface,
        companions=companions,
        vertical_dim=vertical_dim,
        extrap_value_above=extrap_value_above,
        extrap_value_below=extrap_value_below,
    )
    return vr(indata, keep_attrs=keep_attrs, variables=variables)


def to_pressure(
    indata: Union[xr.Dataset, xr.DataArray],
    levels: Union[Axis, Sequence[float], np.ndarray],
    *,
    method: str = "linear",
    extrap: str = "clamp",
    surface: Any = None,
    companions: Optional[Dict[str, Any]] = None,
    vertical_dim: Optional[str] = None,
    variables: Optional[Sequence[str]] = None,
    keep_attrs: bool = True,
) -> Union[xr.Dataset, xr.DataArray]:
    """Remap onto pressure levels (hPa array or ``Axis.pressure``)."""
    dst = levels if isinstance(levels, Axis) else levels_ns.pressure_hpa(levels)
    if dst.kind != "pressure":
        raise MethodError(
            f"to_pressure requires a pressure destination (got kind={dst.kind!r})"
        )
    return vinterp(
        indata,
        to=dst,
        method=method,
        extrap=extrap,
        surface=surface,
        companions=companions,
        vertical_dim=vertical_dim,
        variables=variables,
        keep_attrs=keep_attrs,
    )
