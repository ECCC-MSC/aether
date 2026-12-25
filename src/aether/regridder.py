"""xESMF-like Regridder: Dataset/Grid in → Dataset out."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Union

import numpy as np
import xarray as xr

from aether._regridder_apply import apply_ndarray, regrid_da, regrid_dataset
from aether._version import __version__
from aether.build import build_weights
from aether.constants import LANDVAL_NOOP, MTRSH_DEFAULT, NAGGRMAX_DEFAULT
from aether.errors import AetherError, GridError, MethodError, WeightError
from aether.grid import Grid
from aether.masks import (
    LandOpts,
    apply_land_fill,
    dest_valid,
    normalize_land_opts,
)
from aether.methods import Extrap, Method, normalize_extrap, normalize_method
from aether.ocean_bdy import (
    OceanBdy,
    merge_bdy_kwargs,
    merge_dest_bdy_kwargs,
)
from aether.weights import Weights


def resolve_var_workers(n_vars: int, explicit: int | None = None) -> int:
    """How many Dataset variables to remap concurrently.

    ``explicit`` / ``AETHER_APPLY_VAR_WORKERS`` win; otherwise auto when
    ``n_vars >= 2`` (capped so BLAS still has cores).
    """
    if explicit is not None:
        return max(1, int(explicit))
    raw = os.environ.get("AETHER_APPLY_VAR_WORKERS", "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    if n_vars < 2:
        return 1
    cpus = os.cpu_count() or 4
    # Leave headroom for per-worker BLAS; cap at 4 by default.
    return int(min(n_vars, 4, max(1, cpus // 2)))


def _resolve_store(weights_db: Union[str, Path, bool, Any, None]):
    """Resolve ``weights_db`` arg into an active ``WeightsStore`` or None."""
    if weights_db is False:
        return None
    from aether.store.resolver import WeightsStore, default_store

    if isinstance(weights_db, WeightsStore):
        return weights_db if weights_db.active else None
    if weights_db is None or (isinstance(weights_db, str) and weights_db == "auto"):
        store = default_store()
    else:
        store = WeightsStore.from_config(db_override=weights_db)
    return store if store.active else None


class Regridder:
    """Build or load remapping weights and apply them to xarray objects.

    Many AGG/GEOM methods are still nearest/bilinear **proxies**
    (``MethodHandler.approx`` / weights ``meta["approx"]``); see
    :mod:`aether.method_registry`.

    Environment knobs (also documented in ``docs/guide/flags.md``):

    * ``AETHER_APPLY_VAR_WORKERS`` — Dataset variable fan-out concurrency
    * ``AETHER_APPLY_BACKEND`` / ``AETHER_BUILD_BACKEND`` — ``mojo`` / ``numpy`` / ``auto``
    * ``AETHER_APPLY_DTYPE`` — ``float32`` / ``float64``
    * ``AETHER_STRICT`` — stricter Weights validation
    * ``AETHER_KD_FAR_GATE`` — curvilinear KD far-gate (default on); see ``far_gate=``
    """

    def __init__(
        self,
        ds_in: Union[xr.Dataset, xr.DataArray, Grid],
        ds_out: Union[xr.Dataset, xr.DataArray, Grid],
        method: Union[str, Method] = "bilinear",
        *,
        filename: Union[str, Path] | None = None,
        reuse_weights: bool = False,
        weights: Weights | None = None,
        extrap: Union[str, Extrap] = "undef",
        extrap_value: float = np.nan,
        input_dims: Sequence[str] | None = None,
        apply_dtype: Union[str, np.dtype] | None = None,
        var_workers: int | None = None,
        src_mask: np.ndarray | None = None,
        dst_mask: np.ndarray | None = None,
        mtrsh: float = MTRSH_DEFAULT,
        zland: bool = False,
        landval: float = LANDVAL_NOOP,
        nsprd: int = 0,
        nwgt: int = 0,
        naggrmax: int = NAGGRMAX_DEFAULT,
        celldim: int = 1,
        snbdy: str = "",
        sebdy: bool = False,
        snrep: int = 0,
        serep: int = 0,
        dnbdy: str = "",
        debdy: bool = False,
        dnrep: int = 0,
        derep: int = 0,
        nbdyf: int = 0,
        lon_name: str | None = None,
        lat_name: str | None = None,
        dst_lon_name: str | None = None,
        dst_lat_name: str | None = None,
        far_gate: bool | None = None,
        weights_db: Union[str, Path, bool, Any, None] = "auto",
    ) -> None:
        self.method = normalize_method(method)
        self.extrap = normalize_extrap(extrap)
        self.extrap_value = float(extrap_value)
        self.filename = Path(filename) if filename else None
        self.input_dims = list(input_dims) if input_dims else None
        self.apply_dtype = None if apply_dtype is None else np.dtype(apply_dtype)
        self.var_workers = var_workers
        self.nbdyf = max(0, int(nbdyf))
        self.nwgt = int(nwgt)
        self.naggrmax = max(1, int(naggrmax))
        self.celldim = int(celldim)
        self.far_gate = far_gate

        self.grid_in = (
            ds_in if isinstance(ds_in, Grid) else Grid.from_dataset(ds_in, lon_name=lon_name, lat_name=lat_name)
        )
        self.grid_out = (
            ds_out
            if isinstance(ds_out, Grid)
            else Grid.from_dataset(ds_out, lon_name=dst_lon_name, lat_name=dst_lat_name)
        )

        # Merge ocean bdy kwargs into grid attrs (inactive defaults leave attrs).
        self.grid_in.attrs = merge_bdy_kwargs(
            dict(self.grid_in.attrs),
            snbdy=snbdy,
            sebdy=sebdy,
            snrep=snrep,
            serep=serep,
        )
        self.grid_out.attrs = merge_dest_bdy_kwargs(
            dict(self.grid_out.attrs),
            dnbdy=dnbdy,
            debdy=debdy,
            dnrep=dnrep,
            derep=derep,
        )
        self.src_bdy = OceanBdy.from_attrs(self.grid_in.attrs)
        self.dst_bdy = OceanBdy.from_attrs(self.grid_out.attrs)

        self.land = normalize_land_opts(
            src_mask=src_mask,
            dst_mask=dst_mask,
            mtrsh=mtrsh,
            zland=zland,
            landval=landval,
            nsprd=nsprd,
            cubic=self.method is Method.CUBIC,
            n_src=int(self.grid_in.size),
            n_dst=int(self.grid_out.size),
            src_shape=self.grid_in.shape,
            dst_shape=self.grid_out.shape,
        )
        self._masked_weights: Weights | None = None
        self._ma_weights_cache: dict[bytes, Weights] = {}

        yin_ny = self.grid_in.attrs.get("yin_ny")
        self._panel_u = (
            weights is None
            and not reuse_weights
            and str(self.grid_in.grtyp).strip().upper() == "U"
            and yin_ny is not None
            and 0 < int(yin_ny) < int(self.grid_in.ny)
        )
        if self._panel_u:
            self._yin_ny = int(yin_ny)
            self._yy_uv_cache = None
            if self.filename is None and weights_db is not False:
                u_store = _resolve_store(weights_db)
                if u_store is not None:
                    cached_u, ukey, uspec = u_store.lookup_u_panel(
                        self.grid_in,
                        self.grid_out,
                        self.method,
                        extrap=self.extrap,
                        far_gate=self.far_gate,
                    )
                    if cached_u is not None:
                        self._yy_uv_cache = cached_u
                    elif u_store.mode == "readonly":
                        raise WeightError(
                            f"u_panel weights miss in readonly store (key={ukey})",
                            method=self.method.value,
                            path=str(u_store.db_root) if u_store.db_root is not None else None,
                        )
                    else:
                        u_store.record_miss(ukey, uspec, self.grid_in, self.grid_out)
                        if u_store.cache_dir is not None:
                            from aether.grids.u import build_u_panel_cache

                            built_u = build_u_panel_cache(self.grid_in, self.grid_out, self.method.value)
                            self._yy_uv_cache = built_u
                            u_store.save_local_u_panel(
                                ukey,
                                built_u,
                                uspec,
                                n_src=int(self.grid_in.size),
                                n_dst=int(self.grid_out.size),
                            )
            # Placeholder COO — apply uses panel footprint merge (georef YY path).
            self.weights = Weights(
                row=np.empty(0, dtype=np.int64),
                col=np.empty(0, dtype=np.int64),
                weight=np.empty(0, dtype=np.float64),
                n_src=int(self.grid_in.size),
                n_dst=int(self.grid_out.size),
                method=self.method.value,
                meta={
                    "aether_version": __version__,
                    "u_panel": True,
                    "yin_ny": self._yin_ny,
                },
            )
        elif weights is not None:
            self.weights = weights
        elif reuse_weights:
            if self.filename is None or not self.filename.is_file():
                raise WeightError(
                    "reuse_weights=True requires an existing filename parquet",
                    path=str(self.filename) if self.filename is not None else None,
                )
            self.weights = Weights.from_parquet(self.filename)
            self.weights.assert_matches(self.grid_in, self.grid_out, method=self.method.value)
        else:
            store = None
            wkey = None
            wspec = None
            use_store = self.filename is None and weights_db is not False
            if use_store and self.method in (
                Method.AVERAGE,
                Method.MIXT,
                Method.MIXTBC,
                Method.SPI_AVERAGE,
            ):
                if self.land.src_mask is not None or self.dst_bdy.active:
                    use_store = False
            if use_store:
                from aether.method_registry import get_method

                if get_method(self.method).approx is not None:
                    use_store = False
            if use_store:
                store = _resolve_store(weights_db)

            cached_w = None
            if store is not None:
                cached_w, wkey, wspec = store.lookup(
                    self.grid_in,
                    self.grid_out,
                    self.method,
                    extrap=self.extrap,
                    far_gate=self.far_gate,
                    nwgt=self.nwgt,
                    naggrmax=self.naggrmax,
                    celldim=self.celldim,
                )

            if cached_w is not None:
                self.weights = cached_w
            elif store is not None and store.mode == "readonly":
                raise WeightError(
                    f"weights miss in readonly store (key={wkey})",
                    method=self.method.value,
                    path=str(store.db_root) if store.db_root is not None else None,
                )
            else:
                aggr_kw = {}
                if self.method in (Method.AVERAGE, Method.MIXT, Method.MIXTBC):
                    aggr_kw["nwgt"] = self.nwgt
                    aggr_kw["naggrmax"] = self.naggrmax
                    if self.land.src_mask is not None:
                        aggr_kw["src_valid"] = np.asarray(self.land.src_mask, dtype=np.bool_).reshape(
                            self.grid_in.shape
                        )
                    if self.dst_bdy.active:
                        aggr_kw["dst_bdy"] = self.dst_bdy
                if self.method is Method.SPI_AVERAGE:
                    aggr_kw["celldim"] = self.celldim
                    if self.land.src_mask is not None:
                        aggr_kw["src_valid"] = np.asarray(self.land.src_mask, dtype=np.bool_).reshape(
                            self.grid_in.shape
                        )
                self.weights = build_weights(
                    self.grid_in,
                    self.grid_out,
                    self.method,
                    extrap=self.extrap,
                    extrap_value=self.extrap_value,
                    far_gate=self.far_gate,
                    **aggr_kw,
                )
                self.weights.meta["aether_version"] = __version__
                if store is not None and wkey is not None and wspec is not None:
                    store.record_miss(wkey, wspec, self.grid_in, self.grid_out)
                    store.save_local(wkey, self.weights, wspec)
                if self.filename is not None:
                    self.weights.to_parquet(self.filename)

        # Bake only when no spreading — nsprd expands the wet mask per apply.
        if self.land.src_mask is not None and not self._panel_u and int(self.land.nsprd) == 0:
            self._masked_weights = self.weights.with_src_mask(self.land.src_mask)

    @classmethod
    def from_yin_yang(
        cls,
        ds_yin: Union[xr.Dataset, Grid],
        ds_yang: Union[xr.Dataset, Grid],
        ds_out: Union[xr.Dataset, xr.DataArray, Grid],
        method: Union[str, Method] = "bilinear",
        **kwargs: Any,
    ) -> Regridder:
        """U-grid style: stitch yin+yang along j, then panel-aware remap to ds_out."""
        g_yin = ds_yin if isinstance(ds_yin, Grid) else Grid.from_dataset(ds_yin)
        g_yang = ds_yang if isinstance(ds_yang, Grid) else Grid.from_dataset(ds_yang)
        if g_yin.nx != g_yang.nx:
            raise GridError("yin/yang nx mismatch", shape=(g_yin.nx, g_yang.nx))
        lon = np.concatenate([g_yin.lon, g_yang.lon], axis=0)
        lat = np.concatenate([g_yin.lat, g_yang.lat], axis=0)
        attrs = {
            "subgrids": 2,
            "yin_ny": g_yin.ny,
        }
        # Preserve panel poles when callers attach them (ops / gallery).
        if "yin_pole" in g_yin.attrs:
            attrs["yin_pole"] = g_yin.attrs["yin_pole"]
        elif "panel_pole" in g_yin.attrs:
            attrs["yin_pole"] = g_yin.attrs["panel_pole"]
        if "yang_pole" in g_yang.attrs:
            attrs["yang_pole"] = g_yang.attrs["yang_pole"]
        elif "panel_pole" in g_yang.attrs:
            attrs["yang_pole"] = g_yang.attrs["panel_pole"]
        stacked = Grid(lon, lat, grtyp="U", attrs=attrs)
        obj = cls(stacked, ds_out, method, **kwargs)
        obj._yin_ny = g_yin.ny  # type: ignore[attr-defined]
        return obj

    def _weights_for_src_valid(self, src_valid: np.ndarray | None) -> Weights:
        """Geometry weights, optionally renormed for a source wet-mask."""
        if src_valid is None:
            return self.weights
        if getattr(self, "_panel_u", False):
            raise MethodError(
                "COO src_mask renorm is not used for U panel remaps",
                method=self.method.value,
            )
        # Baked weights only match the original ctor mask (nsprd=0).
        if self._masked_weights is not None and self.land.src_mask is not None and int(self.land.nsprd) == 0:
            ctor = np.asarray(self.land.src_mask, dtype=np.bool_).reshape(self.grid_in.shape)
            if np.array_equal(ctor, np.asarray(src_valid, dtype=np.bool_)):
                return self._masked_weights
            raise AetherError(
                "numpy.ma mask disagrees with Regridder src_mask",
                shape=self.grid_in.shape,
            )
        key = np.ascontiguousarray(src_valid, dtype=np.bool_).tobytes()
        cached = self._ma_weights_cache.get(key)
        if cached is not None:
            return cached
        w = self.weights.with_src_mask(src_valid)
        self._ma_weights_cache[key] = w
        return w

    def _post_land(
        self,
        result: np.ndarray,
        weights: Weights,
        *,
        need_valid: bool,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Apply dst_mask / mtrsh / zland; return (field, dest_valid or None)."""
        land: LandOpts = self.land
        if not need_valid and not land.active:
            return result, None
        touched = weights.touched()
        dvalid = dest_valid(
            touched,
            dst_mask=land.dst_mask,
            mtrsh=land.mtrsh,
            dst_shape=self.grid_out.shape,
        )
        if land.zland:
            result = apply_land_fill(result, dvalid, zland=True, landval=land.landval)
        elif land.dst_mask is not None:
            # No zland fill: mark land as extrap_value (NaN default)
            land_cells = ~dvalid
            result = np.array(result, copy=True)
            if result.ndim > 2:
                result[..., land_cells] = self.extrap_value
            else:
                result[land_cells] = self.extrap_value
        return result, dvalid

    def _apply_ndarray(self, data: np.ndarray) -> Union[np.ndarray, np.ma.MaskedArray]:
        """Apply remapping to a numpy array (panel-U or COO weights)."""
        return apply_ndarray(self, data)

    def __call__(
        self,
        indata: Union[xr.Dataset, xr.DataArray, np.ndarray],
        *,
        keep_attrs: bool = True,
        variables: Sequence[str] | None = None,
        exclude: Sequence[str] | None = None,
    ) -> Union[xr.Dataset, xr.DataArray, np.ndarray]:
        if isinstance(indata, xr.Dataset):
            return self._regrid_dataset(
                indata,
                keep_attrs=keep_attrs,
                variables=variables,
                exclude=exclude,
            )
        if isinstance(indata, xr.DataArray):
            return self._regrid_da(indata, keep_attrs=keep_attrs)
        if isinstance(indata, np.ndarray):
            # Includes numpy.ma.MaskedArray
            return self._apply_ndarray(indata)
        raise TypeError(f"unsupported input type: {type(indata)}")

    def _regrid_dataset(
        self,
        indata: xr.Dataset,
        *,
        keep_attrs: bool,
        variables: Sequence[str] | None,
        exclude: Sequence[str] | None = None,
    ) -> xr.Dataset:
        return regrid_dataset(
            self,
            indata,
            keep_attrs=keep_attrs,
            variables=variables,
            exclude=exclude,
        )

    def _regrid_da(self, da: xr.DataArray, *, keep_attrs: bool) -> xr.DataArray:
        return regrid_da(self, da, keep_attrs=keep_attrs)

    def _spatial_dims(self, da: xr.DataArray) -> list[str]:
        if self.input_dims:
            return list(self.input_dims)
        for pair in (("y", "x"), ("rlat", "rlon"), ("lat", "lon"), ("yc", "xc"), ("nj", "ni")):
            if all(p in da.dims for p in pair):
                return list(pair)
        if da.ndim < 2:
            return []
        return list(da.dims[-2:])

    def apply_uv(
        self,
        uu: np.ndarray,
        vv: np.ndarray,
        *,
        mode: str = "auto",
        extrap_value: float | None = None,
        _uv_chunked: bool = False,
    ) -> tuple:
        """Remap wind components (UU, VV).

        ``mode``:
          - ``"interpuv"`` — SpMV then UV2WD(src) → WD2UV(dst)
          - ``"weightindex"`` — SpMV then per-dest cosa/sina rotate
          - ``"auto"`` — weightindex if ``weights.cosa`` set, else interpuv

        U-panel (Yin-Yang) sources use georef ``InterpYYUV``-style panel merge
        (``interpuv`` / ``auto`` only; weightindex is unsupported on U).
        Non-U → U destinations run full InterpUV per dest panel then concatenate
        (georef ``yyin==0 && yyout==1``); stacked-U SpMV is wrong for UV.

        Multi-level cubes are applied in leading-dim slabs (``AETHER_UV_LEVEL_CHUNK``,
        default auto) so Yin–Yang rotate/merge peak RSS stays bounded (#42).

        Spooki / ezscint vector paths initialize the UV buffer to 0 and only
        write samples near the source footprint. For ``extrap=maximum|minimum``
        with default ``extrap_value``, ``apply_uv`` keeps edge-pair bilinear
        weights (tx/ty may leave ``[0, 1]``) but zeros dests whose source-index
        maps farther than ~0.5 outside the mesh (``#37``).
        """
        from aether._regridder_apply import apply_uv_level_chunked
        from aether.uv import ToUUvCache, YyUvCache, apply_uv_interpuv_to_u, apply_uv_interpuv_yy
        from aether.uv import apply_uv as _apply_uv

        if not _uv_chunked and np.asarray(uu).ndim > 2:
            return apply_uv_level_chunked(self, uu, vv, mode=mode, extrap_value=extrap_value)

        ev = self.extrap_value if extrap_value is None else float(extrap_value)
        if getattr(self, "_panel_u", False):
            m = str(mode).strip().lower()
            if m == "auto":
                m = "interpuv"
            if m == "weightindex":
                raise MethodError(
                    "weightindex UV is not supported for U panel remaps",
                    method="uv",
                )
            if m != "interpuv":
                raise MethodError(
                    f"unknown UV mode {mode!r} for U panels; use auto|interpuv",
                    method=str(mode),
                )
            if getattr(self, "_yy_uv_cache", None) is None:
                self._yy_uv_cache = YyUvCache()
            dst_wet = self.land.dst_mask
            if dst_wet is not None and not np.issubdtype(np.asarray(dst_wet).dtype, np.bool_):
                dst_wet = np.asarray(dst_wet, dtype=np.float64) >= float(self.land.mtrsh)
            return apply_uv_interpuv_yy(
                self.grid_in,
                self.grid_out,
                uu,
                vv,
                method=self.method.value,
                extrap_value=ev,
                cache=self._yy_uv_cache,
                nsprd=int(self.land.nsprd),
                src_mask=self.land.src_mask,
                dst_mask=dst_wet,
                nearest=self.method is Method.NEAREST,
            )
        uu_w = np.asarray(uu, dtype=np.float64)
        vv_w = np.asarray(vv, dtype=np.float64)
        nsprd = int(self.land.nsprd)
        if nsprd > 0:
            from aether.masks import near_coast_spread

            wet = self.land.src_mask
            if wet is None:
                wet = np.isfinite(uu_w) & np.isfinite(vv_w)
            else:
                wet = np.asarray(wet, dtype=bool).reshape(self.grid_in.shape)
            nearest = self.method is Method.NEAREST
            uu_w, wu = near_coast_spread(uu_w, wet, nsprd, nearest=nearest, bdy=self.src_bdy)
            vv_w, wv = near_coast_spread(vv_w, wet, nsprd, nearest=nearest, bdy=self.src_bdy)
            land = ~(wu & wv)
            uu_w = np.array(uu_w, copy=True)
            vv_w = np.array(vv_w, copy=True)
            uu_w[land] = np.nan
            vv_w[land] = np.nan
        dst_wet = self.land.dst_mask
        if dst_wet is not None and not np.issubdtype(np.asarray(dst_wet).dtype, np.bool_):
            dst_wet = np.asarray(dst_wet, dtype=np.float64) >= float(self.land.mtrsh)

        # Non-U → U: full InterpUV per dest panel (georef yyin=0, yyout=1).
        dest_u = (
            str(self.grid_out.grtyp).strip().upper() == "U"
            and self.grid_out.attrs.get("yin_ny") is not None
            and self.grid_out.attrs.get("yin_pole") is not None
            and self.grid_out.attrs.get("yang_pole") is not None
            and 0 < int(self.grid_out.attrs["yin_ny"]) < int(self.grid_out.ny)
        )
        if dest_u:
            m = str(mode).strip().lower()
            if m == "auto":
                m = "interpuv"
            if m == "weightindex":
                raise MethodError(
                    "weightindex UV is not supported for U dest remaps",
                    method="uv",
                )
            if m != "interpuv":
                raise MethodError(
                    f"unknown UV mode {mode!r} for U dest; use auto|interpuv",
                    method=str(mode),
                )
            if getattr(self, "_to_u_uv_cache", None) is None:
                self._to_u_uv_cache = ToUUvCache()
            uu_o, vv_o = apply_uv_interpuv_to_u(
                self.grid_in,
                self.grid_out,
                uu_w,
                vv_w,
                method=self.method.value,
                extrap_value=ev,
                dst_mask=dst_wet,
                cache=self._to_u_uv_cache,
                extrap=self.extrap.value if hasattr(self.extrap, "value") else str(self.extrap),
            )
        else:
            uu_o, vv_o = _apply_uv(
                self.weights,
                self.grid_in,
                self.grid_out,
                uu_w,
                vv_w,
                mode=mode,
                extrap_value=ev,
                dst_mask=dst_wet,
            )
        if self.extrap in (Extrap.MAXIMUM, Extrap.MINIMUM) and extrap_value is None:
            # Spooki/ezscint UV MAXIMUM: write only when dest maps within ~0.5
            # source-index of the mesh; farther exterior stays 0 (vector buffer).
            fx, fy = self.grid_in.ll_to_xy(self.grid_out.lon, self.grid_out.lat)
            nx, ny = int(self.grid_in.nx), int(self.grid_in.ny)
            near = (fx >= -0.5) & (fx <= float(nx) - 0.5) & (fy >= -0.5) & (fy <= float(ny) - 0.5)
            if uu_o.ndim > 2:
                near = np.broadcast_to(near, uu_o.shape)
            uu_o = np.where(near, uu_o, 0.0)
            vv_o = np.where(near, vv_o, 0.0)
        return uu_o, vv_o

    def to_netcdf(self, path: Union[str, Path]) -> Path:
        """Alias kept for xESMF familiarity — writes Parquet weights."""
        return self.weights.to_parquet(path)
