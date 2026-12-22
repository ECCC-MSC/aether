"""ECMWF reduced-Gaussian → lat/lon remapping.

Two paths:

* **Native** — build bilinear/nearest weights from Gaussian latitudes + ``pl``.
* **MIR** — load earthkit-regrid precomputed ``.npz`` and apply with Mojo CSR SpMV
  (same numerics as ``earthkit.regrid.interpolate``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import numpy as np
import xarray as xr

from aether.build import apply_weights, build_weights
from aether.errors import AetherError, GridError
from aether.grid import Grid
from aether.grids._reduced_gg import build_reduced_gg_grid, parse_reduced_gg_name
from aether.mir_matrix import (
    flip_mir_lat_to_south_north,
    load_mir_weights,
    mir_dest_grid_s_to_n,
)
from aether.weights import Weights


def _default_latlon_025() -> Grid:
    """0.25° global L with lon ∈ [0, 360), lat ∈ [-90, 90] (721×1440)."""
    return mir_dest_grid_s_to_n(dlon=0.25, dlat=0.25)


class ReducedGGRegridder:
    """Load-once reduced-GG → dest remapper (Mojo CSR apply)."""

    def __init__(
        self,
        src: Union[str, Grid] = "N320",
        dst: Optional[Grid] = None,
        *,
        method: str = "bilinear",
        extrap: str = "value",
        extrap_value: float = np.nan,
        filename: Optional[Union[str, Path]] = None,
        reuse_weights: bool = False,
        pl: Optional[Sequence[int]] = None,
        weights: Optional[Weights] = None,
        mir_shape: Optional[Tuple[int, ...]] = None,
        mir_flip_lat: bool = False,
    ) -> None:
        if isinstance(src, Grid):
            if str(src.grtyp).strip().upper() != "RG":
                raise GridError(
                    f"ReducedGGRegridder src must be grtyp RG; got {src.grtyp!r}",
                    grtyp=str(src.grtyp),
                )
            self.src = src
        else:
            self.src = build_reduced_gg_grid(str(src), pl=pl)
        self.dst = dst if dst is not None else _default_latlon_025()
        self.method = method
        self.extrap = extrap
        self.extrap_value = float(extrap_value)
        self.filename = Path(filename) if filename is not None else None
        self.mir_shape = tuple(mir_shape) if mir_shape is not None else None
        self.mir_flip_lat = bool(mir_flip_lat)

        if weights is not None:
            self.weights = weights
            if self.filename is not None and not reuse_weights:
                self.weights.to_parquet(self.filename)
        elif reuse_weights:
            if self.filename is None or not self.filename.is_file():
                raise AetherError(
                    "reuse_weights=True requires an existing weights Parquet file"
                )
            self.weights = Weights.from_parquet(self.filename)
            # Parquet round-trip of MIR weights: assume dest is already S→N L;
            # mir_flip_lat must be set by from_mir_matrix when building fresh.
            mir = self.weights.meta.get("source") == "earthkit-mir"
            if mir:
                shape = self.weights.meta.get("mir_output", {}).get("shape")
                if shape is not None:
                    self.mir_shape = tuple(int(x) for x in shape)
                self.mir_flip_lat = bool(
                    self.weights.meta.get("mir_flip_lat", True)
                )
            self.weights.assert_matches(
                self.src,
                self.dst,
                method=None if mir else self.method,
                geometry=not mir,
            )
        else:
            self.weights = build_weights(
                self.src,
                self.dst,
                method=method,
                extrap=extrap,
                extrap_value=self.extrap_value,
            )
            if self.filename is not None:
                self.weights.to_parquet(self.filename)

    @classmethod
    def from_inventory(
        cls,
        grid: str = "N320",
        *,
        dlon: float = 0.25,
        dlat: float = 0.25,
        method: str = "bilinear",
        extrap: str = "value",
        filename: Optional[Union[str, Path]] = None,
        reuse_weights: bool = False,
        pl: Optional[Sequence[int]] = None,
    ) -> "ReducedGGRegridder":
        """Native weight build for ``N320``/``O*`` → regular global lat/lon."""
        dst = mir_dest_grid_s_to_n(dlon=float(dlon), dlat=float(dlat))
        return cls(
            grid,
            dst,
            method=method,
            extrap=extrap,
            filename=filename,
            reuse_weights=reuse_weights,
            pl=pl,
        )

    @classmethod
    def from_mir_matrix(
        cls,
        matrix_source: Optional[Union[str, Path]] = None,
        *,
        in_grid: str = "N320",
        out_grid: Sequence[float] = (0.25, 0.25),
        method: str = "linear",
        filename: Optional[Union[str, Path]] = None,
        reuse_weights: bool = False,
        pl: Optional[Sequence[int]] = None,
    ) -> "ReducedGGRegridder":
        """Load earthkit MIR ``.npz`` and apply with Mojo CSR (MIR numerics)."""
        dlon, dlat = float(out_grid[0]), float(out_grid[1])
        dst = mir_dest_grid_s_to_n(dlon=dlon, dlat=dlat)
        src = build_reduced_gg_grid(str(in_grid), pl=pl)

        if reuse_weights and filename is not None and Path(filename).is_file():
            return cls(
                src,
                dst,
                method=method,
                extrap="value",
                filename=filename,
                reuse_weights=True,
                mir_flip_lat=True,
            )

        weights, mir_shape, entry = load_mir_weights(
            matrix_source,
            in_grid=in_grid,
            out_grid=out_grid,
            method=method,
        )
        weights.meta["mir_flip_lat"] = True
        if int(weights.n_src) != int(src.size):
            raise AetherError(
                f"MIR n_src={weights.n_src} != reduced-GG size {src.size} for {in_grid}"
            )
        if int(weights.n_dst) != int(dst.size):
            raise AetherError(
                f"MIR n_dst={weights.n_dst} != dest size {dst.size} "
                f"(mir_shape={mir_shape})"
            )

        return cls(
            src,
            dst,
            method=method,
            extrap="value",
            extrap_value=np.nan,
            filename=filename,
            weights=weights,
            mir_shape=mir_shape,
            mir_flip_lat=True,
        )

    def apply_field(self, values: np.ndarray) -> np.ndarray:
        """Remap a single flat field ``(n_src,)`` or stack ``(n_fields, n_src)``."""
        arr = np.asarray(values)
        flat = arr.reshape(-1, self.weights.n_src)
        padded = flat.reshape(flat.shape[0], 1, self.weights.n_src)
        out = apply_weights(
            padded,
            self.weights,
            out_shape=(self.weights.n_dst,),
            extrap_value=self.extrap_value,
        )
        out_a = np.asarray(out)
        n_fields = out_a.shape[0] if out_a.ndim == 2 else 1
        if out_a.ndim == 1:
            out_a = out_a.reshape(1, -1)

        if self.mir_shape is not None and len(self.mir_shape) == 2:
            nj, ni = int(self.mir_shape[0]), int(self.mir_shape[1])
            spatial = out_a.reshape(n_fields, nj, ni)
            if self.mir_flip_lat:
                spatial = flip_mir_lat_to_south_north(spatial)
        else:
            ny, nx = int(self.dst.ny), int(self.dst.nx)
            spatial = out_a.reshape(n_fields, ny, nx)

        if arr.ndim == 1:
            return spatial.reshape(spatial.shape[-2], spatial.shape[-1])
        return spatial.reshape(arr.shape[0], spatial.shape[-2], spatial.shape[-1])

    def __call__(
        self, ds: Union[xr.Dataset, xr.DataArray]
    ) -> Union[xr.Dataset, xr.DataArray]:
        if isinstance(ds, xr.DataArray):
            return self._remap_da(ds)
        if not isinstance(ds, xr.Dataset):
            raise TypeError(f"expected Dataset or DataArray; got {type(ds)}")
        out_vars = {}
        for name, da in ds.data_vars.items():
            out_vars[name] = self._remap_da(da)
        out = xr.Dataset(out_vars)
        out.attrs.update({k: v for k, v in ds.attrs.items() if np.isscalar(v)})
        out.attrs["grtyp"] = "L"
        out.attrs["src_grid"] = self.src.attrs.get("grid", "RG")
        if self.weights.meta.get("source") == "earthkit-mir":
            out.attrs["regrid_source"] = "earthkit-mir"
        return out

    def _remap_da(self, da: xr.DataArray) -> xr.DataArray:
        n_src = int(self.weights.n_src)
        flat = np.asarray(da.values)
        if flat.shape[-1] != n_src:
            flat2 = flat.reshape(-1)
            if flat2.size % n_src != 0:
                raise AetherError(
                    f"field size {flat.size} is not a multiple of n_src={n_src}"
                )
            flat = flat2.reshape(-1, n_src)
            leading = (flat.shape[0],)
            lead_dims = [f"dim_{i}" for i in range(len(leading))]
        else:
            leading = flat.shape[:-1]
            flat = flat.reshape(-1, n_src)
            lead_dims = [d for d in da.dims if d not in {"lat", "lon"}][: len(leading)]
            if len(lead_dims) != len(leading):
                lead_dims = [f"dim_{i}" for i in range(len(leading))]

        remapped = self.apply_field(flat)
        ny, nx = int(self.dst.ny), int(self.dst.nx)
        if not leading:
            remapped = remapped.reshape(ny, nx)
            dims: tuple = ("lat", "lon")
            coords = {
                "lat": np.asarray(self.dst.y_axis, dtype=np.float64),
                "lon": np.asarray(self.dst.x_axis, dtype=np.float64),
            }
        else:
            remapped = remapped.reshape(*leading, ny, nx)
            dims = tuple(lead_dims) + ("lat", "lon")
            coords = {**{d: da[d] for d in lead_dims if d in da.coords}}
            coords["lat"] = np.asarray(self.dst.y_axis, dtype=np.float64)
            coords["lon"] = np.asarray(self.dst.x_axis, dtype=np.float64)
        return xr.DataArray(
            remapped, dims=dims, coords=coords, name=da.name, attrs=dict(da.attrs)
        )


def interpolate_n320_to_latlon(
    ds: Union[xr.Dataset, xr.DataArray],
    *,
    matrix_source: Optional[str] = None,
    method: str = "linear",
    extrap: str = "value",
    dlon: float = 0.25,
    dlat: float = 0.25,
    filename: Optional[Union[str, Path]] = None,
    reuse_weights: bool = False,
    pl: Optional[Sequence[int]] = None,
    grid: str = "N320",
) -> Union[xr.Dataset, xr.DataArray]:
    """Remap reduced-Gaussian fields to a regular lat/lon grid.

    If ``matrix_source`` points at an earthkit-regrid inventory directory,
    uses the MIR ``.npz`` (same numerics as ``earthkit.regrid``). Otherwise
    builds native reduced-GG bilinear/nearest weights.

    Parameters
    ----------
    ds :
        Dataset/DataArray whose horizontal axis is flat length ``sum(pl)``
        (N320 → 542080). Leading dims (e.g. ``time``) are preserved.
    matrix_source :
        Path to earthkit ``earthkit-regrid/`` inventory (with ``index.json``).
        When set and valid, MIR path is used.
    method :
        ``linear`` / ``bilinear`` or ``nearest`` (MIR aliases supported).
    dlon, dlat :
        Destination spacing when using the native path (MIR path uses matrix
        metadata; typically 0.25° → ``721×1440``).
    """
    parse_reduced_gg_name(grid)

    use_mir = False
    if matrix_source is not None:
        src_path = Path(matrix_source)
        if src_path.is_dir() and (src_path / "index.json").is_file():
            use_mir = True

    if use_mir:
        assert matrix_source is not None
        rg = ReducedGGRegridder.from_mir_matrix(
            matrix_source,
            in_grid=grid,
            out_grid=(float(dlon), float(dlat)),
            method=method,
            filename=filename,
            reuse_weights=reuse_weights,
            pl=pl,
        )
    else:
        # Native path: map linear→bilinear for aether method names.
        native_method = "bilinear" if method in {"linear", "bilinear"} else method
        rg = ReducedGGRegridder.from_inventory(
            grid,
            dlon=dlon,
            dlat=dlat,
            method=native_method,
            extrap=extrap,
            filename=filename,
            reuse_weights=reuse_weights,
            pl=pl,
        )
    return rg(ds)


# Alias for API discoverability (MIR or native depending on construction).
MirMatrixRegridder = ReducedGGRegridder
