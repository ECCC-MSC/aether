"""Vertical Axis nouns for Tier-1 / Tier-2 remapping UX."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Union

import numpy as np

from aether.errors import MethodError

AxisKind = str  # pressure | hybrid | sigma | eta | height_agl | height_asl

_VERT_DIM_CANDIDATES = ("vertical", "level", "lev", "plev", "isobaricInhPa", "pressure")


def _as_f64_1d(values: Union[Sequence[float], np.ndarray]) -> np.ndarray:
    arr = np.ascontiguousarray(np.asarray(values, dtype=np.float64).reshape(-1))
    if arr.size < 1:
        raise ValueError("vertical levels must be non-empty")
    return arr


def ptop_pa_from_value(
    raw: Any,
    *,
    units: str | None = None,
) -> float | None:
    """Normalize a PT / ptop scalar to Pascals (vgrid ``ptop_8``).

    Spooki / boreal-io ``PT`` records are typically hPa (e.g. 10). Values ≥ 2000
    (or units ``Pa``) are treated as Pascals.
    """
    if raw is None:
        return None
    try:
        arr = np.asarray(raw, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if arr.size == 0 or not np.isfinite(arr).any():
        return None
    val = float(np.nanmean(arr[np.isfinite(arr)]))
    if val <= 0.0:
        return None
    u = None if units is None else str(units).strip().lower().replace(" ", "")
    if u in ("pa", "pascal", "pascals"):
        return val
    if u in ("hpa", "mb", "mbar", "millibar", "hectopascal"):
        return val * 100.0
    # Heuristic: model PT tops are O(1–100) hPa; pure-Pa tops are O(1000+).
    if val < 2000.0:
        return val * 100.0
    return val


def _ptop_from_attrs(attrs: dict) -> float | None:
    for key in ("aether_ptop_pa", "ptop_pa", "fst_ptop_pa"):
        if key in attrs and attrs[key] not in (None, ""):
            got = ptop_pa_from_value(attrs[key], units="Pa")
            if got is not None:
                return got
    for key in ("aether_ptop", "ptop", "fst_ptop", "PT"):
        if key in attrs and attrs[key] not in (None, ""):
            got = ptop_pa_from_value(attrs[key])
            if got is not None:
                return got
    return None


def _ptop_from_dataset(ds: Any) -> float | None:
    """Read Spooki ``PT`` (top pressure) from a Dataset when present."""
    import xarray as xr

    if not isinstance(ds, xr.Dataset):
        return None
    for key in ("PT", "pt", "PTop", "ptop"):
        if key not in ds:
            continue
        da = ds[key]
        units = da.attrs.get("units")
        got = ptop_pa_from_value(da.values, units=None if units is None else str(units))
        if got is not None:
            return got
    for name, da in ds.data_vars.items():
        nom = str(da.attrs.get("fst_nomvar") or da.attrs.get("nomvar") or name).strip().upper()
        if nom != "PT":
            continue
        units = da.attrs.get("units")
        got = ptop_pa_from_value(da.values, units=None if units is None else str(units))
        if got is not None:
            return got
    return _ptop_from_attrs(dict(ds.attrs))


def _units_suggest_pressure(units: str | None, values: np.ndarray) -> str | None:
    """Return 'hPa' or 'Pa' if units/values look like pressure, else None."""
    if units is not None:
        u = str(units).strip().lower().replace(" ", "")
        if u in ("hpa", "mb", "mbar", "millibar", "hectopascal"):
            return "hPa"
        if u in ("pa", "pascal", "pascals"):
            return "Pa"
    # Heuristic: typical pressure levels in hPa are ~1–1100
    if values.size and np.all(values > 0) and float(np.nanmax(values)) <= 1200.0:
        return "hPa"
    if values.size and np.all(values > 0) and float(np.nanmax(values)) > 1200.0:
        return "Pa"
    return None


@dataclass(frozen=True)
class Axis:
    """Physical vertical axis description (destination or source)."""

    kind: AxisKind
    values: np.ndarray
    units: str | None = None
    vcode: int | None = None
    a: np.ndarray | None = None
    b: np.ndarray | None = None
    c: np.ndarray | None = None
    pref: float | None = None
    ip1: np.ndarray | None = None
    hyb: np.ndarray | None = None
    dim_name: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", np.ascontiguousarray(np.asarray(self.values, dtype=np.float64).reshape(-1)))
        if self.values.size < 1:
            raise ValueError("Axis.values must be non-empty")
        for name in ("a", "b", "c", "ip1", "hyb"):
            raw = getattr(self, name)
            if raw is not None:
                object.__setattr__(
                    self,
                    name,
                    np.ascontiguousarray(np.asarray(raw, dtype=np.float64 if name != "ip1" else np.int64).reshape(-1)),
                )

    # --- constructors --------------------------------------------------------

    @classmethod
    def pressure(
        cls,
        hpa: Union[Sequence[float], np.ndarray] | None = None,
        *,
        pa: Union[Sequence[float], np.ndarray] | None = None,
        dim_name: str = "vertical",
    ) -> Axis:
        if hpa is not None and pa is not None:
            raise ValueError("pass hpa= or pa=, not both")
        if hpa is None and pa is None:
            raise ValueError("pressure Axis requires hpa= or pa=")
        if hpa is not None:
            vals = _as_f64_1d(hpa)
            if np.any(vals <= 0.0):
                raise ValueError("pressure levels must be > 0")
            return cls(kind="pressure", values=vals, units="hPa", vcode=2001, dim_name=dim_name)
        vals = _as_f64_1d(pa)  # type: ignore[arg-type]
        if np.any(vals <= 0.0):
            raise ValueError("pressure levels must be > 0")
        return cls(kind="pressure", values=vals, units="Pa", vcode=2001, dim_name=dim_name)

    @classmethod
    def sigma(
        cls,
        values: Union[Sequence[float], np.ndarray],
        *,
        dim_name: str = "vertical",
    ) -> Axis:
        vals = _as_f64_1d(values)
        # vgrid C_genab_1001 accepts 0.0 (model top, P = 0); only [0, 1] is physical.
        if np.any(vals < 0.0) or np.any(vals > 1.0 + 1e-12):
            raise ValueError("sigma levels must be in [0, 1]")
        zeros = np.zeros_like(vals)
        return cls(
            kind="sigma",
            values=vals,
            units="1",
            vcode=1001,
            a=zeros,
            b=vals.copy(),
            dim_name=dim_name,
        )

    @classmethod
    def eta(
        cls,
        values: Union[Sequence[float], np.ndarray],
        *,
        ptop_hpa: float | None = None,
        ptop_pa: float | None = None,
        dim_name: str = "vertical",
    ) -> Axis:
        """ETA (vcode 1002): ``P = ptop + (P0 − ptop)·η`` via vgrid ``C_genab_1002``.

        Tables: ``a = (1 − η)·ptop_Pa``, ``b = η`` (``inspiration/vgrid``).
        """
        vals = _as_f64_1d(values)
        if np.any(vals < 0.0) or np.any(vals > 1.0 + 1e-12):
            raise ValueError("eta levels must be in [0, 1]")
        if ptop_hpa is not None and ptop_pa is not None:
            raise ValueError("pass ptop_hpa= or ptop_pa=, not both")
        if ptop_pa is not None:
            ptop = float(ptop_pa)
        elif ptop_hpa is not None:
            ptop = float(ptop_hpa) * 100.0
        else:
            raise ValueError("eta Axis requires ptop_hpa= or ptop_pa=")
        if ptop <= 0.0:
            raise ValueError("ptop must be > 0")
        a = (1.0 - vals) * ptop
        b = vals.copy()
        return cls(
            kind="eta",
            values=vals,
            units="1",
            vcode=1002,
            a=a,
            b=b,
            pref=ptop,
            dim_name=dim_name,
        )

    @classmethod
    def height_agl(
        cls,
        m: Union[Sequence[float], np.ndarray],
        *,
        dim_name: str = "vertical",
    ) -> Axis:
        return cls(kind="height_agl", values=_as_f64_1d(m), units="m", vcode=4001, dim_name=dim_name)

    @classmethod
    def height_asl(
        cls,
        m: Union[Sequence[float], np.ndarray],
        *,
        dim_name: str = "vertical",
    ) -> Axis:
        return cls(kind="height_asl", values=_as_f64_1d(m), units="m", dim_name=dim_name)

    @classmethod
    def hybrid(
        cls,
        vcode: int,
        a: Union[Sequence[float], np.ndarray],
        b: Union[Sequence[float], np.ndarray] | None = None,
        c: Union[Sequence[float], np.ndarray] | None = None,
        *,
        pref: float | None = None,
        ip1: Union[Sequence[int], np.ndarray] | None = None,
        hyb: Union[Sequence[float], np.ndarray] | None = None,
        values: Union[Sequence[float], np.ndarray] | None = None,
        dim_name: str = "vertical",
    ) -> Axis:
        a_arr = _as_f64_1d(a)
        b_arr = None if b is None else _as_f64_1d(b)
        c_arr = None if c is None else _as_f64_1d(c)
        if values is not None:
            vals = _as_f64_1d(values)
        elif hyb is not None:
            vals = _as_f64_1d(hyb)
        else:
            vals = np.arange(a_arr.size, dtype=np.float64)
        return cls(
            kind="hybrid",
            values=vals,
            units="1",
            vcode=int(vcode),
            a=a_arr,
            b=b_arr,
            c=c_arr,
            pref=pref,
            ip1=None if ip1 is None else np.ascontiguousarray(np.asarray(ip1, dtype=np.int64).reshape(-1)),
            hyb=None if hyb is None else _as_f64_1d(hyb),
            dim_name=dim_name,
        )

    @classmethod
    def from_dataarray(
        cls,
        da: Any,
        *,
        vertical_dim: str | None = None,
    ) -> Axis:
        """Infer an Axis from a DataArray's vertical coordinate and attrs."""
        import xarray as xr

        if not isinstance(da, xr.DataArray):
            raise TypeError(f"from_dataarray expects DataArray, got {type(da)}")
        dim = vertical_dim or _find_vertical_dim(da)
        if dim is None:
            raise MethodError(
                f"could not find vertical dim in {tuple(da.dims)}; "
                f"pass vertical_dim= or rename to vertical/level/lev/plev",
                variable=str(da.name),
            )
        coord = da[dim] if dim in da.coords else xr.DataArray(np.arange(da.sizes[dim]), dims=dim)
        vals = _as_f64_1d(coord.values)
        units = coord.attrs.get("units") or da.attrs.get("units")
        std = str(coord.attrs.get("standard_name", "") or "").lower()
        vctype = str(da.attrs.get("vctype") or getattr(da, "encoding", {}).get("vctype", "") or "").lower()
        # Dataset-level attrs sometimes live on the parent; caller may pass them on da.
        for key in ("vctype", "vertical_type"):
            if not vctype and key in da.attrs:
                vctype = str(da.attrs[key]).lower()

        # Explicit hybrid tables on attrs
        if "aether_vcode" in da.attrs or "vcode" in da.attrs:
            vcode = int(da.attrs.get("aether_vcode", da.attrs.get("vcode")))
            a = da.attrs.get("aether_a") or da.attrs.get("A") or da.attrs.get("a")
            b = da.attrs.get("aether_b") or da.attrs.get("B") or da.attrs.get("b")
            if a is not None:
                return cls.hybrid(
                    vcode,
                    a,
                    b=b,
                    c=da.attrs.get("aether_c") or da.attrs.get("C") or da.attrs.get("c"),
                    pref=da.attrs.get("pref") or da.attrs.get("aether_pref"),
                    ip1=da.attrs.get("ip1") or da.attrs.get("aether_ip1"),
                    hyb=da.attrs.get("hyb") or da.attrs.get("aether_hyb"),
                    values=vals,
                    dim_name=dim,
                )

        # CF / open_fst hybrid: hyb_a/hyb_b coords + fst_vcode on the vertical coord (#37).
        # Select may privatize as ``{field}__hyb_a`` when vertical fingerprints differ.
        hyb_a = None
        hyb_b = None
        hyb_c = None

        def _hyb_on_vdim(*names: str):
            for name, coord_da in da.coords.items():
                n = str(name)
                if n in names or any(n.endswith("__" + s) for s in names):
                    if dim in getattr(coord_da, "dims", ()):
                        return coord_da.values
            return None

        def _hyb_on_vdim_with_attrs(*names: str):
            for name, coord_da in da.coords.items():
                n = str(name)
                if n in names or any(n.endswith("__" + s) for s in names):
                    if dim in getattr(coord_da, "dims", ()):
                        return coord_da.values, dict(getattr(coord_da, "attrs", {}) or {})
            return None, {}

        hyb_a, hyb_a_attrs = _hyb_on_vdim_with_attrs("hyb_a", "aether_a", "ap")
        hyb_b = _hyb_on_vdim("hyb_b", "aether_b")
        hyb_c = _hyb_on_vdim("hyb_c", "aether_c")
        # Exact short aliases only (avoid matching unrelated ``*__b`` coords).
        if hyb_b is None and "b" in da.coords and dim in da.coords["b"].dims:
            hyb_b = da.coords["b"].values
        if hyb_c is None and "c" in da.coords and dim in da.coords["c"].dims:
            hyb_c = da.coords["c"].values
        vcode_coord = (
            coord.attrs.get("fst_vcode")
            or coord.attrs.get("vcode")
            or da.attrs.get("fst_vcode")
            or da.attrs.get("aether_vcode")
            or da.attrs.get("vcode")
        )
        vctype_coord = str(coord.attrs.get("fst_vctype") or coord.attrs.get("vctype") or vctype or "").lower()
        # open_fst often attaches all-NaN hyb_a/hyb_b + formula_terms on PRESSURE_2001
        # cubes; those must not win over air_pressure / vcode 2001 (boreal-postproc IV/18).
        hyb_a_arr = None if hyb_a is None else np.asarray(hyb_a, dtype=np.float64)
        hyb_usable = hyb_a_arr is not None and bool(np.isfinite(hyb_a_arr).any())
        pressure_vctype = "pres" in vctype_coord or "pressure" in vctype_coord or std == "air_pressure"
        hybrid_vctype = (
            "hybrid" in vctype_coord
            or ("hyb" in vctype_coord and "pres" not in vctype_coord)
            or "atmosphere_hybrid" in std
        )
        vcode_i = int(vcode_coord) if vcode_coord is not None else None
        if hyb_usable and not pressure_vctype and (hybrid_vctype or (vcode_i is not None and vcode_i != 2001)):
            vcode = vcode_i if vcode_i is not None else 5002
            hyb_a_out = hyb_a_arr
            if vcode == 5001:
                hyb_a_units = str(hyb_a_attrs.get("units") or "").strip().lower()
                if hyb_a_units in ("hpa", "mb", "mbar", "millibar", "millibars"):
                    hyb_a_out = hyb_a_arr * 100.0
            return cls.hybrid(
                vcode,
                hyb_a_out,
                b=hyb_b,
                c=hyb_c,
                pref=coord.attrs.get("fst_pref") or da.attrs.get("pref") or da.attrs.get("aether_pref"),
                ip1=coord.attrs.get("fst_ip1") or da.attrs.get("ip1"),
                values=vals,
                dim_name=dim,
            )

        if "hybrid" in vctype or "hyb" in vctype or "atmosphere_hybrid" in std or "hybrid" in vctype_coord:
            raise MethodError(
                "hybrid vertical axis detected but A/B tables are missing; "
                "build Axis.hybrid(vcode, a, b=...) or attach aether_a/aether_b attrs "
                "(or CF hyb_a/hyb_b coords with fst_vcode)",
                variable=str(da.name),
            )
        # ETA (vcode 1002): kind-1 levels with ptop. boreal-io often labels these
        # SIGMA_1001; Spooki/vgrid use PT → C_genab_1002 (#37 IV/16,20,33).
        ptop = _ptop_from_attrs(dict(da.attrs))
        if ptop is None:
            ptop = _ptop_from_attrs(dict(coord.attrs))
        eta_hint = (
            "eta" in vctype
            or "eta" in vctype_coord
            or vcode_i == 1002
            or str(coord.attrs.get("fst_vctype") or "").upper().startswith("ETA")
        )
        sigma_hint = (
            "sigma" in vctype or "sigma" in vctype_coord or std in ("atmosphere_sigma_coordinate",) or vcode_i == 1001
        )
        if ptop is not None and (eta_hint or sigma_hint or (vals.size and float(np.nanmax(vals)) <= 1.0 + 1e-6)):
            if np.all(vals >= 0.0) and np.all(vals <= 1.0 + 1e-12):
                return cls.eta(vals, ptop_pa=ptop, dim_name=dim)
        if eta_hint and ptop is None:
            raise MethodError(
                "eta vertical axis detected but ptop/PT is missing; "
                "pass Axis.eta(..., ptop_hpa=...) or attach aether_ptop_pa / PT",
                variable=str(da.name),
            )
        if "sigma" in vctype or std in ("atmosphere_sigma_coordinate",):
            return cls.sigma(vals, dim_name=dim)
        if "height" in vctype or "altitude" in std or std in ("height", "height_above_mean_sea_level"):
            if "ground" in std or "surface" in std or "agl" in vctype:
                return cls.height_agl(vals, dim_name=dim)
            return cls.height_asl(vals, dim_name=dim)

        # Pressure (default for GEPS ens.pres-style cubes)
        if (
            "pres" in vctype
            or "pressure" in vctype
            or "air_pressure" in std
            or dim in ("plev", "isobaricInhPa", "pressure")
            or _units_suggest_pressure(units if units is None else str(units), vals) is not None
        ):
            u = _units_suggest_pressure(None if units is None else str(units), vals) or "hPa"
            if u == "Pa":
                return cls.pressure(pa=vals, dim_name=dim)
            return cls.pressure(hpa=vals, dim_name=dim)

        # Fallback: positive levels ≤ 1200 → pressure hPa (ops convention)
        if np.all(vals > 0) and float(np.nanmax(vals)) <= 1200.0:
            return cls.pressure(hpa=vals, dim_name=dim)

        raise MethodError(
            f"cannot infer vertical Axis kind for dim={dim!r} "
            f"(units={units!r}, standard_name={std!r}, vctype={vctype!r}); "
            f"pass an explicit Axis or levels.* destination",
            variable=str(da.name),
        )

    @classmethod
    def from_dataset(
        cls,
        ds: Any,
        *,
        var: str | None = None,
        vertical_dim: str | None = None,
    ) -> Axis:
        import xarray as xr

        if not isinstance(ds, xr.Dataset):
            raise TypeError(f"from_dataset expects Dataset, got {type(ds)}")
        if var is not None:
            da = ds[var]
        else:
            candidates = [
                n
                for n, d in ds.data_vars.items()
                if "grid_mapping_name" not in d.attrs and _find_vertical_dim(d) is not None
            ]
            if not candidates:
                raise MethodError("Dataset has no data variable with a vertical dim")
            da = ds[candidates[0]]
        # Merge dataset attrs for vctype / tables
        merged = da.copy()
        for k, v in ds.attrs.items():
            if k not in merged.attrs:
                merged.attrs[k] = v
        ptop = _ptop_from_dataset(ds)
        if ptop is not None and "aether_ptop_pa" not in merged.attrs:
            merged.attrs["aether_ptop_pa"] = float(ptop)
        return cls.from_dataarray(merged, vertical_dim=vertical_dim)

    # --- helpers -------------------------------------------------------------

    @property
    def n_lev(self) -> int:
        return int(self.values.size)

    @property
    def requires_surface_pressure(self) -> bool:
        return self.kind in ("hybrid", "sigma", "eta")

    def pressure_hpa(self) -> np.ndarray:
        if self.kind != "pressure":
            raise MethodError(f"pressure_hpa() requires kind=pressure (got {self.kind})")
        if self.units == "Pa":
            return np.ascontiguousarray(self.values / 100.0)
        return np.ascontiguousarray(self.values)

    def pressure_pa(self) -> np.ndarray:
        if self.kind != "pressure":
            raise MethodError(f"pressure_pa() requires kind=pressure (got {self.kind})")
        if self.units == "Pa":
            return np.ascontiguousarray(self.values)
        return np.ascontiguousarray(self.values * 100.0)

    def same_as(self, other: Axis) -> bool:
        if self.kind != other.kind or self.vcode != other.vcode:
            return False
        if self.kind == "pressure":
            a = self.pressure_hpa()
            b = other.pressure_hpa()
            if a.shape != b.shape:
                return False
            return bool(np.allclose(a, b, rtol=0.0, atol=0.0))
        if self.values.shape != other.values.shape or not np.array_equal(self.values, other.values):
            return False
        for name in ("a", "b", "c", "ip1", "hyb"):
            a = getattr(self, name)
            b = getattr(other, name)
            if a is None and b is None:
                continue
            if a is None or b is None or not np.array_equal(a, b):
                return False
        if self.pref is None and other.pref is None:
            return True
        if self.pref is None or other.pref is None:
            return False
        return abs(float(self.pref) - float(other.pref)) < 1e-15

    def fingerprint(self) -> tuple[Any, ...]:
        parts: list[Any] = [self.kind, self.vcode, self.units, tuple(np.asarray(self.values).tolist())]
        for name in ("a", "b", "c", "ip1", "hyb"):
            raw = getattr(self, name)
            parts.append(None if raw is None else tuple(np.asarray(raw).tolist()))
        parts.append(self.pref)
        return tuple(parts)

    def to_vertical_grid(self):
        """Build a Visint ``VerticalGrid`` when tables / pressure encoding allow."""
        from aether.vertical._visint import VerticalGrid

        if self.kind == "pressure":
            return VerticalGrid.from_ab(2001, self.pressure_pa())
        if self.kind == "sigma":
            assert self.a is not None and self.b is not None
            return VerticalGrid.from_ab(1001, self.a, self.b)
        if self.kind == "eta":
            assert self.a is not None and self.b is not None
            return VerticalGrid.from_ab(1002, self.a, self.b)
        if self.kind == "hybrid":
            if self.vcode is None or self.a is None:
                raise MethodError("hybrid Axis needs vcode and a= tables for VerticalGrid")
            if self.c is not None and self.b is not None:
                return VerticalGrid.from_abc(
                    self.vcode,
                    self.a,
                    self.b,
                    self.c,
                    pref=self.pref,
                    ip1=self.ip1,
                    hyb=self.hyb,
                )
            return VerticalGrid.from_ab(
                self.vcode,
                self.a,
                self.b,
                pref=self.pref,
                ip1=self.ip1,
                hyb=self.hyb,
            )
        raise MethodError(
            f"Axis.kind={self.kind!r} has no Visint VerticalGrid mapping in Tier-1/2; "
            f"use VerticalInterpolator / kernels (Tier 3)",
            method=self.kind,
        )


def _find_vertical_dim(da: Any) -> str | None:
    for name in _VERT_DIM_CANDIDATES:
        if name in da.dims:
            return name
    # Select multi-cube merge privatizes dims as ``{field}__vertical`` (#37 IV).
    for dim in da.dims:
        if str(dim) == "vertical" or str(dim).endswith("__vertical"):
            return str(dim)
    for dim in da.dims:
        if dim in da.coords:
            c = da.coords[dim]
            std = str(c.attrs.get("standard_name", "")).lower()
            axis = str(c.attrs.get("axis", "")).upper()
            if axis == "Z" or "pressure" in std or "hybrid" in std or std == "height":
                return str(dim)
    return None


def find_vertical_dim(da: Any, vertical_dim: str | None = None) -> str:
    if vertical_dim is not None:
        if vertical_dim not in da.dims:
            raise MethodError(
                f"vertical_dim={vertical_dim!r} not in dims {tuple(da.dims)}",
                variable=str(getattr(da, "name", None)),
            )
        return vertical_dim
    found = _find_vertical_dim(da)
    if found is None:
        raise MethodError(
            f"could not find vertical dim in {tuple(da.dims)}",
            variable=str(getattr(da, "name", None)),
        )
    return found
