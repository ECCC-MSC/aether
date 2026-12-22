#!/usr/bin/env python3
"""GDI-shaped zarr remapping bench — aether instead of xESMF.

Mirrors the Generalized Dataset Interpolator pipeline (init target zarr,
classify scalar / categorical / UV pairs, shard-wise apply+write) but builds
and applies weights with ``aether.Regridder`` (default ``conservative``).

Designed for a **single compute node** (GDI's author ran 0.25°→1° in ~15 min
across 3 nodes; extra jobs then hit I/O saturation). This script uses a
spawned process pool (not fork — Mojo/xarray deadlocks under fork) with the
same default sizing as GDI: ``min(32, cpu_count // 4)``.

Stages printed live as ``[TIMING n]`` plus a final TIMING REPORT::

  open_source / build_dst_grid / init_target / open_target /
  build_weights / plan_work / apply_write
  apply_write detail: open_zarr / read / apply / write (CPU-s),
  by kind, shard wall min/median/max, parallel efficiency

Requires ``zarr`` and ``layerquantizer`` (ERA5 uses codec ``layerquantizer0.3``)::

    pixi add --feature dev zarr tqdm
    pixi run -e dev pip install 'git+https://github.com/csubich/layerquantizer.git'

Single-node job (match GDI CLI)::

    . r.load.dot 
    cd /path/to/aether
    pixi run -e dev python scripts/bench_gdi_aether.py \\
        --source /path/in.zarr --target /path/out.zarr \\
        --resolution 1.0 --max-procs 32

Reuse weights on a second pass::

    pixi run -e dev python scripts/bench_gdi_aether.py \\
        --source ... --target ... --resolution 1.0 --reuse-weights

Smoke without real data::

    pixi run -e dev python scripts/bench_gdi_aether.py --synthetic \\
        --resolution 2.0 --workdir /tmp/aether_gdi_bench --force-init
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import platform
import shutil
import time
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import product
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

# ---------------------------------------------------------------------------
# Timing helpers
# ---------------------------------------------------------------------------

_STAGE: Dict[str, float] = {}
_APPLY: Dict[str, float] = {
    "read": 0.0,
    "apply": 0.0,
    "write": 0.0,
    "open_zarr": 0.0,
    "wall": 0.0,  # sum of per-shard wall (CPU-seconds across workers)
    "scalar": 0.0,
    "vector": 0.0,
    "categorical": 0.0,
    "n_shards": 0.0,
}
_SHARD_WALLS: List[float] = []
_WALL0: float = 0.0


def _tic() -> float:
    return time.perf_counter()


def _mark(name: str, t0: float) -> float:
    dt = time.perf_counter() - t0
    _STAGE[name] = dt
    return dt


def _fmt_s(s: float) -> str:
    if s < 60.0:
        return f"{s:8.3f} s"
    m, sec = divmod(s, 60.0)
    if m < 60.0:
        return f"{int(m):d}m {sec:05.2f}s"
    h, m = divmod(m, 60.0)
    return f"{int(h):d}h {int(m):02d}m {sec:04.1f}s"


def _stage_done(n: int, name: str, detail: str = "") -> None:
    """Live stage line: elapsed for this stage + cumulative wall."""
    dt = _STAGE.get(name, 0.0)
    cum = time.perf_counter() - _WALL0 if _WALL0 else dt
    extra = f"  {detail}" if detail else ""
    print(
        f"[TIMING {n}] {name:16s}  stage={_fmt_s(dt)}  "
        f"cumulative={_fmt_s(cum)}{extra}",
        flush=True,
    )

# ---------------------------------------------------------------------------
# Grid / bounds (same conventions as GDI)
# ---------------------------------------------------------------------------


def impute_lat_bounds(latitude: ArrayLike) -> NDArray:
    latitude = np.asarray(latitude)
    lat_bnd = np.zeros(latitude.size + 1, dtype=latitude.dtype)
    lat_bnd[1:-1] = 0.5 * (latitude[1:] + latitude[:-1])
    lat_bnd[0] = 90 * np.sign(latitude[0])
    lat_bnd[-1] = 90 * np.sign(latitude[-1])
    return lat_bnd


def impute_lon_bounds(longitude: ArrayLike) -> NDArray:
    longitude = np.asarray(longitude)
    lon_bnd = np.zeros(longitude.size + 1, dtype=longitude.dtype)
    lon_bnd[1:-1] = 0.5 * (longitude[1:] + longitude[:-1])
    lon_bnd[0] = longitude[0] - 0.5 * (longitude[1] - longitude[0])
    lon_bnd[-1] = longitude[-1] + 0.5 * (longitude[-1] - longitude[-2])
    return lon_bnd


def build_output_axes(
    resolution: float, *, with_poles: bool = True
) -> Tuple[NDArray, NDArray]:
    nlat = int(with_poles + np.ceil(180.0 / resolution))
    dlat = 180.0 / (nlat - with_poles)
    output_lat = -90.0 + dlat * np.arange(nlat) + (0.0 if with_poles else dlat / 2.0)
    nlon = int(np.ceil(360.0 / resolution))
    dlon = 360.0 / nlon
    output_lon = 0.0 + dlon * np.arange(nlon)
    return output_lat.astype(np.float64), output_lon.astype(np.float64)


# ---------------------------------------------------------------------------
# Target zarr init (GDI-shaped skeleton)
# ---------------------------------------------------------------------------


def init_target(
    source_path: str,
    target_path: str,
    output_lat: ArrayLike,
    output_lon: ArrayLike,
    output_level: Optional[ArrayLike] = None,
) -> None:
    import dask.array as da
    import xarray as xr
    from zarr.core.chunk_key_encodings import DefaultChunkKeyEncoding

    target_pl = Path(target_path)
    temp_pl = target_pl.with_suffix(".zarr.tmp")
    if temp_pl.exists():
        shutil.rmtree(temp_pl)
    if target_pl.exists():
        raise FileExistsError(f"target already exists: {target_pl}")

    output_lat = np.asarray(output_lat)
    output_lon = np.asarray(output_lon)
    source_ds = xr.open_zarr(source_path, chunks=None, consolidated=False)

    dest_coord_ds = xr.Dataset()
    dest_coord_ds.coords["latitude"] = ("latitude", output_lat)
    dest_coord_ds.coords["longitude"] = ("longitude", output_lon)
    dest_coord_ds["latitude"].attrs = {
        "long_name": "latitude",
        "units": "degrees_north",
    }
    dest_coord_ds["longitude"].attrs = {
        "long_name": "longitude",
        "units": "degrees_east",
    }

    if output_level is not None:
        dest_coord_ds.coords["level"] = ("level", np.asarray(output_level))
    elif "level" in source_ds.coords:
        dest_coord_ds.coords["level"] = (
            "level",
            np.asarray(source_ds.coords["level"].data),
        )
    output_level_arr = (
        np.asarray(dest_coord_ds.level.data)
        if "level" in dest_coord_ds.coords
        else np.array([], dtype=np.float64)
    )
    if "level" in dest_coord_ds.coords:
        dest_coord_ds["level"].attrs = {
            "long_name": "level",
            "units": "Hectopascal(hPa)",
        }

    if "time" in source_ds.coords:
        dest_coord_ds.coords["time"] = (
            "time",
            np.asarray(source_ds.coords["time"]),
        )

    dest_coord_ds.coords["lat_b"] = ("lat_b", impute_lat_bounds(output_lat))
    dest_coord_ds.coords["lon_b"] = ("lon_b", impute_lon_bounds(output_lon))

    for v in dest_coord_ds.variables:
        dest_coord_ds[v].encoding = dict(
            chunk_key_encoding=DefaultChunkKeyEncoding(separator=".")
        )

    dest_coord_ds.to_zarr(temp_pl, compute=True, zarr_format=3, consolidated=False)

    nlat = int(output_lat.size)
    nlon = int(output_lon.size)
    nlev = int(output_level_arr.size) if output_level_arr.size else 1
    ntime = int(dest_coord_ds.sizes.get("time", 1))
    target_time_shard = int(ntime // np.ceil(ntime / 28)) if ntime else 1

    skel_ds = xr.Dataset()
    for v in source_ds.data_vars:
        output_shape: Tuple[int, ...] = ()
        output_chunk: Tuple[int, ...] = ()
        output_shard: Tuple[int, ...] = ()
        source_dims = source_ds[v].dims
        source_encoding = dict(source_ds[v].encoding)
        source_sharding = source_encoding.get("shards", None)

        for dim_idx, d in enumerate(source_dims):
            if d == "time":
                output_shape += (source_ds.sizes["time"],)
                output_chunk += (1,)
                output_shard += (
                    (source_sharding[dim_idx],)
                    if source_sharding
                    else (target_time_shard,)
                )
            elif d == "level":
                output_shape += (nlev,)
                output_chunk += (1,)
                if source_sharding and source_sharding[dim_idx] % nlev == 0:
                    output_shard += (source_sharding[dim_idx],)
                else:
                    output_shard += (nlev,)
            elif d == "latitude":
                if dim_idx != source_ds[v].ndim - 2:
                    raise ValueError(
                        f"{d} of {v} should be dim {source_ds[v].ndim - 2}, is {dim_idx}"
                    )
                output_shape += (nlat,)
                output_chunk += (nlat,)
                output_shard += (nlat,)
            elif d == "longitude":
                if dim_idx != source_ds[v].ndim - 1:
                    raise ValueError(
                        f"{d} of {v} should be dim {source_ds[v].ndim - 1}, is {dim_idx}"
                    )
                output_shape += (nlon,)
                output_chunk += (nlon,)
                output_shard += (nlon,)
            else:
                output_shape += (source_ds.sizes[d],)
                output_chunk += (1,)
                output_shard += (
                    (source_sharding[dim_idx],) if source_sharding else (1,)
                )

        output_encoding: Dict[str, Any] = {
            "chunks": output_chunk,
            "shards": output_shard,
            "chunk_key_encoding": DefaultChunkKeyEncoding(separator="."),
        }
        for key in ("compressors", "serializer"):
            if key in source_encoding:
                output_encoding[key] = source_encoding[key]

        skel_ds[v] = (
            source_dims,
            da.empty(output_shape, chunks=(-1,) * len(output_shape), dtype=source_ds[v].dtype),
        )
        skel_ds[v].encoding = output_encoding
        skel_ds[v].attrs = source_ds[v].attrs

    skel_ds.to_zarr(
        temp_pl, mode="a", zarr_format=3, consolidated=False, compute=False
    )
    shutil.move(str(temp_pl), str(target_pl))


# ---------------------------------------------------------------------------
# Remap kernels (aether apply; GDI nan / categorical / UV behaviour)
# ---------------------------------------------------------------------------


def _apply_field(
    field: NDArray, weights: Any, out_shape: Tuple[int, int], *, extrap_value: float = np.nan
) -> NDArray:
    from aether.build import apply_weights

    return apply_weights(
        field, weights, out_shape=out_shape, extrap_value=extrap_value
    )


def interp_scalar(source: NDArray, weights: Any, out_shape: Tuple[int, int]) -> NDArray:
    """Conservative-style apply with GDI nan renormalization when needed."""
    if np.any(np.isnan(source)):
        valid = (~np.isnan(source)).astype(np.float32)
        valid_t = _apply_field(valid, weights, out_shape, extrap_value=0.0)
        filled = _apply_field(
            np.nan_to_num(source, nan=0.0), weights, out_shape, extrap_value=0.0
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            out = filled / valid_t
        out = np.asarray(out, dtype=source.dtype)
        out[valid_t <= 0] = np.nan
        return out
    return np.asarray(_apply_field(source, weights, out_shape), dtype=source.dtype)


def one_hot_encode(input_array: NDArray) -> Tuple[NDArray, NDArray]:
    categories, codes = np.unique(input_array, return_inverse=True)
    encoded = np.eye(categories.size, dtype=np.float32)[codes]
    return categories, np.moveaxis(encoded, -1, 0).copy()


def interp_categorical(
    source: NDArray, weights: Any, out_shape: Tuple[int, int]
) -> NDArray:
    categories, encoded = one_hot_encode(source)
    # encoded: (NC, *leading, nlat, nlon) — apply per category plane
    planes = [
        _apply_field(encoded[i], weights, out_shape, extrap_value=0.0)
        for i in range(encoded.shape[0])
    ]
    stacked = np.stack(planes, axis=0)
    return categories[np.argmax(stacked, axis=0)].astype(source.dtype, copy=False)


def uv_to_cartesian(
    uvel: NDArray, vvel: NDArray, lat: NDArray, lon: NDArray
) -> NDArray:
    lat_rad = np.pi * lat / 180.0
    lon_rad = np.pi * lon / 180.0
    slat = np.sin(lat_rad)
    clat = np.cos(lat_rad)
    slon = np.sin(lon_rad)
    clon = np.cos(lon_rad)
    u_basis = np.stack(
        [
            0 * slat[:, None] - slon[None, :],
            0 * slat[:, None] + clon[None, :],
            0 * slat[:, None] + 0 * slon[None, :],
        ],
        axis=-1,
    )
    v_basis = np.stack(
        [
            -slat[:, None] * clon[None, :],
            -slat[:, None] * slon[None, :],
            clat[:, None] + 0 * slon[None, :],
        ],
        axis=-1,
    )
    cvel = np.zeros((3,) + uvel.shape, dtype=uvel.dtype)
    for i in range(3):
        cvel[i, ...] = u_basis[:, :, i] * uvel + v_basis[:, :, i] * vvel
    return cvel


def cartesian_to_uv(
    cvel: NDArray, lat: NDArray, lon: NDArray
) -> Tuple[NDArray, NDArray]:
    lat_rad = np.pi * lat / 180.0
    lon_rad = np.pi * lon / 180.0
    slat = np.sin(lat_rad)
    clat = np.cos(lat_rad)
    slon = np.sin(lon_rad)
    clon = np.cos(lon_rad)
    u_basis = np.stack(
        [
            0 * slat[:, None] - slon[None, :],
            0 * slat[:, None] + clon[None, :],
            0 * slat[:, None] + 0 * slon[None, :],
        ],
        axis=-1,
    )
    v_basis = np.stack(
        [
            -slat[:, None] * clon[None, :],
            -slat[:, None] * slon[None, :],
            clat[:, None] + 0 * slon[None, :],
        ],
        axis=-1,
    )
    uvel = (
        u_basis[:, :, 0] * cvel[0, ...]
        + u_basis[:, :, 1] * cvel[1, ...]
        + u_basis[:, :, 2] * cvel[2, ...]
    )
    vvel = (
        v_basis[:, :, 0] * cvel[0, ...]
        + v_basis[:, :, 1] * cvel[1, ...]
        + v_basis[:, :, 2] * cvel[2, ...]
    )
    return uvel, vvel


def interp_vector(
    source_u: NDArray,
    source_v: NDArray,
    source_lat: NDArray,
    source_lon: NDArray,
    dest_lat: NDArray,
    dest_lon: NDArray,
    weights: Any,
    out_shape: Tuple[int, int],
) -> Tuple[NDArray, NDArray]:
    source_cart = uv_to_cartesian(source_u, source_v, source_lat, source_lon)
    target_cart = np.stack(
        [
            _apply_field(source_cart[i], weights, out_shape)
            for i in range(3)
        ],
        axis=0,
    )
    return cartesian_to_uv(target_cart, dest_lat, dest_lon)


# ---------------------------------------------------------------------------
# Worker state (process pool)
# ---------------------------------------------------------------------------

_W: Dict[str, Any] = {}


def _init_worker(
    source_path: str,
    target_path: str,
    weights_path: str,
    method: str,
) -> None:
    """Per-process setup. Must run under spawn (not fork) with Mojo loaded."""
    import xarray as xr
    from aether import Regridder, grids

    # Avoid N procs × M KD/BLAS threads oversubscribing one node.
    os.environ.setdefault("AETHER_KD_WORKERS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    _ensure_lq_codec()

    source = xr.open_zarr(source_path, chunks=None, consolidated=False)
    dest = xr.open_zarr(target_path, chunks=None, consolidated=False)
    src_grid = grids.latlon(
        lon=np.asarray(source.longitude.data, dtype=np.float64),
        lat=np.asarray(source.latitude.data, dtype=np.float64),
    )
    dst_grid = grids.latlon(
        lon=np.asarray(dest.longitude.data, dtype=np.float64),
        lat=np.asarray(dest.latitude.data, dtype=np.float64),
    )
    rg = Regridder(
        src_grid,
        dst_grid,
        method=method,
        filename=weights_path,
        reuse_weights=True,
        extrap="undef",
        input_dims=("latitude", "longitude"),
    )
    _W["source_path"] = source_path
    _W["target_path"] = target_path
    _W["weights"] = rg.weights
    _W["out_shape"] = dst_grid.shape
    _W["source_lat"] = np.asarray(source.latitude.data, dtype=np.float64)
    _W["source_lon"] = np.asarray(source.longitude.data, dtype=np.float64)
    _W["dest_lat"] = np.asarray(dest.latitude.data, dtype=np.float64)
    _W["dest_lon"] = np.asarray(dest.longitude.data, dtype=np.float64)
    _ = rg.weights.csr(np.float64)
    _ = rg.weights.touched()


def _shard_slices(
    shard_base: Tuple[int, ...], shard_size: Sequence[int]
) -> Tuple[slice, ...]:
    return tuple(
        slice(int(start), int(start) + int(length))
        for start, length in zip(shard_base, shard_size)
    )


def _array_shards(arr: Any) -> NDArray:
    shards = getattr(arr, "shards", None)
    if shards is None:
        return np.asarray(arr.shape, dtype=np.int64)
    return np.asarray(shards, dtype=np.int64)


def _array_chunks(arr: Any) -> NDArray:
    chunks = getattr(arr, "chunks", None)
    if chunks is None:
        return np.asarray(arr.shape, dtype=np.int64)
    return np.asarray(chunks, dtype=np.int64)


def write_scalar(
    var: str,
    shard_base: Tuple[int, ...],
    kind: str,
) -> Dict[str, float]:
    import zarr

    wall0 = _tic()
    _ensure_lq_codec()
    times: Dict[str, float] = {
        "read": 0.0,
        "apply": 0.0,
        "write": 0.0,
        "open_zarr": 0.0,
        "wall": 0.0,
        "kind": kind,  # type: ignore[dict-item]
    }
    t_open = _tic()
    source_zarr = zarr.open(_W["source_path"], mode="r")
    target_zarr = zarr.open(_W["target_path"], mode="r+")
    times["open_zarr"] = time.perf_counter() - t_open
    sv = cast(Any, source_zarr[var])
    zv = cast(Any, target_zarr[var])

    shard_size = _array_shards(zv)
    dest_chunk_size = _array_chunks(zv).copy()
    source_chunk_size = np.concatenate([dest_chunk_size[:-2], sv.shape[-2:]]).copy()
    if shard_size.size > 2:
        dest_chunk_size[-3] = shard_size[-3]
        source_chunk_size[-3] = shard_size[-3]
    chunk_number = [int(s // c) for s, c in zip(shard_size, dest_chunk_size)]
    fill = getattr(sv, "fill_value", None)
    if fill is None:
        fill = 0 if not np.issubdtype(zv.dtype, np.floating) else np.nan
    target_array = np.full(tuple(int(x) for x in shard_size), fill_value=fill, dtype=zv.dtype)
    dest_shard_coords = _shard_slices(shard_base, shard_size)

    interp: Callable[[NDArray], NDArray]
    if kind == "categorical":
        interp = lambda a: interp_categorical(a, _W["weights"], _W["out_shape"])
    else:
        interp = lambda a: interp_scalar(a, _W["weights"], _W["out_shape"])

    nontrivial = False
    for chunk_base in product(*(range(d) for d in chunk_number)):
        source_chunk_coords = tuple(
            slice(int(start + offset), int(start + offset + length))
            for start, offset, length in zip(shard_base, chunk_base, source_chunk_size)
        )
        dest_chunk_coords = tuple(
            slice(int(offset), int(offset + length))
            for offset, length in zip(chunk_base, dest_chunk_size)
        )
        t0 = _tic()
        source_array = np.asarray(sv[source_chunk_coords])
        times["read"] += time.perf_counter() - t0
        if np.issubdtype(source_array.dtype, np.floating) and np.all(
            np.isnan(source_array)
        ):
            continue
        t1 = _tic()
        target_array[dest_chunk_coords] = interp(source_array)
        times["apply"] += time.perf_counter() - t1
        nontrivial = True
        del source_array

    if nontrivial:
        t2 = _tic()
        zv[dest_shard_coords] = target_array
        times["write"] += time.perf_counter() - t2
    times["wall"] = time.perf_counter() - wall0
    return times


def write_vector(
    u_var: str,
    v_var: str,
    shard_base: Tuple[int, ...],
) -> Dict[str, float]:
    import zarr

    wall0 = _tic()
    _ensure_lq_codec()
    times: Dict[str, float] = {
        "read": 0.0,
        "apply": 0.0,
        "write": 0.0,
        "open_zarr": 0.0,
        "wall": 0.0,
        "kind": "vector",  # type: ignore[dict-item]
    }
    t_open = _tic()
    source_zarr = zarr.open(_W["source_path"], mode="r")
    target_zarr = zarr.open(_W["target_path"], mode="r+")
    times["open_zarr"] = time.perf_counter() - t_open
    source_u = cast(Any, source_zarr[u_var])
    source_v = cast(Any, source_zarr[v_var])
    target_u = cast(Any, target_zarr[u_var])
    target_v = cast(Any, target_zarr[v_var])

    shard_size = _array_shards(target_u)
    dest_chunk_size = _array_chunks(target_u).copy()
    source_chunk_size = np.concatenate(
        [dest_chunk_size[:-2], source_u.shape[-2:]]
    ).copy()
    if shard_size.size > 2:
        dest_chunk_size[-3] = shard_size[-3]
        source_chunk_size[-3] = shard_size[-3]
    chunk_number = [int(s // c) for s, c in zip(shard_size, dest_chunk_size)]
    fill = (
        target_u.fill_value
        if getattr(target_u, "fill_value", None) is not None
        else np.nan
    )
    shape = tuple(int(x) for x in shard_size)
    buffer_u = np.full(shape, fill_value=fill, dtype=target_u.dtype)
    buffer_v = np.full(shape, fill_value=fill, dtype=target_v.dtype)
    dest_shard_coords = _shard_slices(shard_base, shard_size)

    nontrivial = False
    for chunk_base in product(*(range(d) for d in chunk_number)):
        source_chunk_coords = tuple(
            slice(int(start + offset), int(start + offset + length))
            for start, offset, length in zip(shard_base, chunk_base, source_chunk_size)
        )
        dest_chunk_coords = tuple(
            slice(int(offset), int(offset + length))
            for offset, length in zip(chunk_base, dest_chunk_size)
        )
        t0 = _tic()
        u_chunk = np.asarray(source_u[source_chunk_coords])
        if np.all(np.isnan(u_chunk)):
            continue
        v_chunk = np.asarray(source_v[source_chunk_coords])
        times["read"] += time.perf_counter() - t0
        t1 = _tic()
        ou, ov = interp_vector(
            u_chunk,
            v_chunk,
            _W["source_lat"],
            _W["source_lon"],
            _W["dest_lat"],
            _W["dest_lon"],
            _W["weights"],
            _W["out_shape"],
        )
        buffer_u[dest_chunk_coords] = ou
        buffer_v[dest_chunk_coords] = ov
        times["apply"] += time.perf_counter() - t1
        nontrivial = True
        del u_chunk, v_chunk

    if nontrivial:
        t2 = _tic()
        target_u[dest_shard_coords] = buffer_u
        target_v[dest_shard_coords] = buffer_v
        times["write"] += time.perf_counter() - t2
    times["wall"] = time.perf_counter() - wall0
    return times


def _accumulate_times(times: Dict[str, float]) -> None:
    kind = str(times["kind"])
    _APPLY["read"] += float(times["read"])
    _APPLY["apply"] += float(times["apply"])
    _APPLY["write"] += float(times["write"])
    _APPLY["open_zarr"] += float(times.get("open_zarr", 0.0))
    wall = float(times.get("wall", 0.0))
    _APPLY["wall"] += wall
    _APPLY[kind] += wall
    _APPLY["n_shards"] += 1.0
    _SHARD_WALLS.append(wall)


def _shard_line(
    times: Dict[str, float], svar: str, kind: str, sdate, done: int, total: int
) -> str:
    return (
        f"    [{done}/{total}] {svar} [{kind}] @ "
        f"{np.datetime_as_string(sdate.astype('datetime64[h]'))}  "
        f"wall={times.get('wall', 0):.2f}s  "
        f"read={times['read']:.2f}s apply={times['apply']:.2f}s "
        f"write={times['write']:.2f}s open={times.get('open_zarr', 0):.2f}s"
    )


def _run_apply_pool(
    work: List[Tuple[np.datetime64, str, Tuple[int, ...]]],
    *,
    categorical_set: set,
    vel_u_to_v: Dict[str, str],
    source_path: str,
    target_path: str,
    weights_path: str,
    method: str,
    max_procs: int,
) -> None:
    """Shard apply+write. Uses spawn — fork deadlocks with Mojo/xarray."""
    n_total = len(work)
    if max_procs <= 1:
        t_init = _tic()
        _init_worker(source_path, target_path, weights_path, method)
        _STAGE["worker_init"] = time.perf_counter() - t_init
        _stage_done(6, "worker_init", "serial path")
        t_shards = _tic()
        for i, (sdate, svar, sbase) in enumerate(work, start=1):
            if svar in categorical_set:
                times = write_scalar(svar, sbase, "categorical")
                kind = "categorical"
            elif svar in vel_u_to_v:
                times = write_vector(svar, vel_u_to_v[svar], sbase)
                kind = "vector"
            else:
                times = write_scalar(svar, sbase, "scalar")
                kind = "scalar"
            _accumulate_times(times)
            print(_shard_line(times, svar, kind, sdate, i, n_total), flush=True)
        _STAGE["apply_shards"] = time.perf_counter() - t_shards
        return

    ctx = mp.get_context("spawn")
    futures = {}
    t_pool = _tic()
    with ProcessPoolExecutor(
        max_workers=max_procs,
        mp_context=ctx,
        initializer=_init_worker,
        initargs=(source_path, target_path, weights_path, method),
    ) as pool:
        for sdate, svar, sbase in work:
            if svar in categorical_set:
                fut = pool.submit(write_scalar, svar, sbase, "categorical")
                futures[fut] = ("categorical", sdate, svar, sbase)
            elif svar in vel_u_to_v:
                fut = pool.submit(write_vector, svar, vel_u_to_v[svar], sbase)
                futures[fut] = ("vector", sdate, svar, sbase)
            else:
                fut = pool.submit(write_scalar, svar, sbase, "scalar")
                futures[fut] = ("scalar", sdate, svar, sbase)

        print(
            f"    submitted {len(futures)} shards to {max_procs} spawn workers "
            f"(AETHER_KD_WORKERS=1, OMP_NUM_THREADS=1 per child)",
            flush=True,
        )

        try:
            import tqdm.auto as tqdm

            bar = tqdm.tqdm(total=len(futures), smoothing=0, mininterval=1)
        except ImportError:
            bar = None

        waiting = set(futures)
        last_beat = time.perf_counter()
        done = 0
        first_done_at: Optional[float] = None
        while waiting:
            finished, waiting = wait(
                waiting, timeout=30.0, return_when=FIRST_COMPLETED
            )
            if not finished and waiting:
                print(
                    f"    … still running: {done}/{len(futures)} done, "
                    f"{len(waiting)} in flight "
                    f"({time.perf_counter() - last_beat:.0f}s since last complete)",
                    flush=True,
                )
                continue
            for fut in finished:
                kind, sdate, svar, _sbase = futures[fut]
                times = fut.result()
                if first_done_at is None:
                    first_done_at = time.perf_counter()
                    _STAGE["time_to_first_shard"] = first_done_at - t_pool
                    _stage_done(
                        6,
                        "time_to_first_shard",
                        "(spawn + worker init + 1st shard)",
                    )
                _accumulate_times(times)
                done += 1
                last_beat = time.perf_counter()
                line = _shard_line(times, svar, kind, sdate, done, n_total)
                if bar is not None:
                    bar.set_description(
                        f"{svar[:24]} wall={times.get('wall', 0):.1f}s",
                        refresh=False,
                    )
                    bar.update(1)
                    if done == 1 or done == n_total or done % max(1, n_total // 20) == 0:
                        print(line, flush=True)
                else:
                    print(line, flush=True)
        if bar is not None:
            bar.close()
    _STAGE["apply_shards"] = time.perf_counter() - t_pool


# ---------------------------------------------------------------------------
# Synthetic source (smoke)
# ---------------------------------------------------------------------------


def _write_synthetic_source(path: Path, *, ntime: int = 4, nlev: int = 3) -> None:
    import xarray as xr

    lat = np.linspace(-90.0, 90.0, 37)
    lon = np.linspace(0.0, 360.0, 72, endpoint=False)
    rng = np.random.default_rng(0)
    time = np.arange("2020-01-01", "2020-01-05", dtype="datetime64[D]")[:ntime]
    level = np.array([1000.0, 850.0, 500.0][:nlev], dtype=np.float64)
    shape = (ntime, nlev, lat.size, lon.size)
    ds = xr.Dataset(
        {
            "temperature": (
                ("time", "level", "latitude", "longitude"),
                rng.standard_normal(shape).astype(np.float32),
            ),
            "u_component_of_wind": (
                ("time", "level", "latitude", "longitude"),
                rng.standard_normal(shape).astype(np.float32),
            ),
            "v_component_of_wind": (
                ("time", "level", "latitude", "longitude"),
                rng.standard_normal(shape).astype(np.float32),
            ),
            "soil_type": (
                ("latitude", "longitude"),
                rng.integers(0, 5, size=(lat.size, lon.size)).astype(np.int16),
            ),
        },
        coords={
            "time": time,
            "level": level,
            "latitude": lat,
            "longitude": lon,
        },
    )
    if path.exists():
        shutil.rmtree(path)
    ds.to_zarr(path, zarr_format=3, consolidated=False)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _require_zarr() -> None:
    try:
        import zarr  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "zarr is required. Install with:\n"
            "  pixi add --feature dev zarr\n"
            "  # or: pixi run -e dev pip install 'zarr>=3'"
        ) from exc
    try:
        _ensure_lq_codec()
    except ImportError as exc:
        raise SystemExit(
            "layerquantizer is required to read ERA5 LQ-compressed zarrs.\n"
            "  pixi run -e dev pip install "
            "'git+https://github.com/csubich/layerquantizer.git'"
        ) from exc


def _ensure_lq_codec() -> None:
    """Import side-effect: register layerquantizer0.3 with zarr (workers too)."""
    import layerquantizer  # noqa: F401


def _classify_vars(target) -> Tuple[List[Tuple[str, str]], List[str], List[str]]:
    velocity_pairs: List[Tuple[str, str]] = []
    categorical_vars: List[str] = []
    scalar_vars: List[str] = []

    for v in target.data_vars:
        name = str(v)
        if "u_component" in name:
            v_name = name.replace("u_component", "v_component")
            if v_name not in target.data_vars:
                raise ValueError(f"missing v-component for {name} (expected {v_name})")
            velocity_pairs.append((name, v_name))

    vel_u = {u for u, _ in velocity_pairs}
    vel_v = {v for _, v in velocity_pairs}

    for v in target.data_vars:
        name = str(v)
        if name in vel_u or name in vel_v:
            continue
        dt = target[v].dtype
        if not np.issubdtype(dt, np.floating) and not np.issubdtype(
            dt, np.complexfloating
        ):
            categorical_vars.append(name)
            continue
        if "type" in name:
            categorical_vars.append(name)
            continue
        scalar_vars.append(name)

    return velocity_pairs, categorical_vars, scalar_vars


def _plan_work(
    target,
    start_date: Optional[np.datetime64],
    end_date: Optional[np.datetime64],
    vel_v_vars: Sequence[str],
) -> List[Tuple[np.datetime64, str, Tuple[int, ...]]]:
    work: List[Tuple[np.datetime64, str, Tuple[int, ...]]] = []
    target_times = (
        np.asarray(target.time.data)
        if "time" in target.coords
        else np.array([np.datetime64("NaT")])
    )
    if start_date is None and "time" in target.coords:
        start_date = target_times[0]
    if end_date is None and "time" in target.coords:
        end_date = target_times[-1]

    is_start = False
    if "time" in target.coords and start_date is not None and end_date is not None:
        is_start = bool(
            (target_times[0] >= start_date) and (target_times[0] <= end_date)
        )

    for v in target.data_vars:
        if str(v) in vel_v_vars:
            continue
        if "time" not in target[v].dims:
            if is_start or "time" not in target.coords:
                work.append(
                    (
                        target_times[0] if "time" in target.coords else np.datetime64(0, "h"),
                        str(v),
                        (0,) * target[v].ndim,
                    )
                )
            continue

        dest_shards = target[v].encoding.get("shards")
        if dest_shards is None:
            dest_shards = target[v].shape
        time_shard_size = int(dest_shards[0])
        time_shard_starts = target_times[::time_shard_size]
        valid_start_indices = [
            i * time_shard_size
            for i, t in enumerate(time_shard_starts)
            if start_date is not None
            and end_date is not None
            and (t >= start_date)
            and (t <= end_date)
        ]
        trailing = [
            range(0, d, s)
            for d, s in zip(target[v].shape[1:], dest_shards[1:])
        ]
        for shard_base in product(valid_start_indices, *trailing):
            work.append(
                (
                    target_times[shard_base[0]].astype("datetime64[h]"),
                    str(v),
                    tuple(int(x) for x in shard_base),
                )
            )
    work.sort(key=lambda x: (x[0], x[1], x[2]))
    return work


def _print_report(
    *,
    source_path: str,
    target_path: str,
    method: str,
    n_work: int,
    max_procs: int,
    src_shape: str,
    dst_shape: str,
    nnz: int,
) -> None:
    total = _STAGE.get("total", 0.0)
    pct_base = _STAGE.get(
        "_pct_base",
        sum(
            _STAGE.get(k, 0.0)
            for k in (
                "open_source",
                "build_dst_grid",
                "init_target",
                "open_target",
                "build_weights",
                "plan_work",
                "apply_write",
            )
        ),
    )
    if pct_base <= 0:
        pct_base = total if total > 0 else 1.0
    print()
    print("=" * 72)
    print("aether GDI-shaped remapping bench — TIMING REPORT")
    print("=" * 72)
    print(f"host          {platform.node()}")
    print(f"source        {source_path}")
    print(f"target        {target_path}")
    print(f"method        {method}")
    print(f"src grid      {src_shape}")
    print(f"dst grid      {dst_shape}")
    print(f"weights nnz   {nnz}")
    print(f"shards        {n_work}")
    print(f"max_procs     {max_procs}")
    print(
        f"AETHER_APPLY_BACKEND={os.environ.get('AETHER_APPLY_BACKEND', 'mojo')!r}  "
        f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', '')!r}"
    )
    print("-" * 72)
    print("Stage breakdown (wall clock)")
    print(f"  {'stage':22s}  {'time':>12s}  {'% wall':>8s}")
    primary = {
        "open_source",
        "build_dst_grid",
        "init_target",
        "open_target",
        "build_weights",
        "plan_work",
        "apply_write",
    }
    order = [
        "open_source",
        "build_dst_grid",
        "init_target",
        "open_target",
        "build_weights",
        "plan_work",
        "worker_init",
        "time_to_first_shard",
        "apply_shards",
        "apply_write",
    ]
    seen = set()
    for name in order:
        if name not in _STAGE or name in seen:
            continue
        seen.add(name)
        dt = _STAGE[name]
        base = pct_base if name in primary else (total if total > 0 else 1.0)
        pct = 100.0 * dt / base if base > 0 else 0.0
        note = ""
        if name == "apply_shards" and "apply_write" in _STAGE:
            note = "  (inside apply_write)"
        if name == "time_to_first_shard":
            note = "  (inside apply_write; incl. spawn/init)"
        if name == "worker_init":
            note = "  (serial path only)"
        print(f"  {name:22s}  {_fmt_s(dt):>12s}  {pct:7.1f}%{note}")
    print(f"  {'TOTAL (wall)':22s}  {_fmt_s(total):>12s}  {100.0:7.1f}%")

    if _APPLY["n_shards"] > 0:
        cpu = (
            _APPLY["read"]
            + _APPLY["apply"]
            + _APPLY["write"]
            + _APPLY["open_zarr"]
        )
        wall_sum = _APPLY["wall"]
        aw = _STAGE.get("apply_write", _STAGE.get("apply_shards", 0.0))
        print("-" * 72)
        print("apply_write detail (summed across workers — CPU-seconds)")
        print(
            f"  {'component':22s}  {'CPU-s':>12s}  {'% of CPU':>8s}  "
            f"{'% of wall':>9s}"
        )
        for key in ("open_zarr", "read", "apply", "write"):
            v = _APPLY[key]
            pct_cpu = 100.0 * v / cpu if cpu > 0 else 0.0
            pct_wall = 100.0 * v / aw if aw > 0 else 0.0
            print(
                f"  {key:22s}  {_fmt_s(v):>12s}  {pct_cpu:7.1f}%  {pct_wall:8.1f}%"
            )
        print(f"  {'sum (CPU-s)':22s}  {_fmt_s(cpu):>12s}")
        print(f"  {'sum shard walls':22s}  {_fmt_s(wall_sum):>12s}")
        print(f"  {'apply_write wall':22s}  {_fmt_s(aw):>12s}")
        if aw > 0 and wall_sum > 0:
            print(
                f"  parallel efficiency     {wall_sum / aw:7.2f}×  "
                f"(sum_shard_wall / apply_write_wall; ideal ≤ max_procs)"
            )
        print("  by kind (sum of shard walls)")
        for key in ("scalar", "vector", "categorical"):
            if _APPLY[key] > 0:
                pct = 100.0 * _APPLY[key] / wall_sum if wall_sum > 0 else 0.0
                print(
                    f"    {key:20s}  {_fmt_s(_APPLY[key]):>12s}  ({pct:5.1f}%)"
                )
        if _SHARD_WALLS:
            arr = np.asarray(_SHARD_WALLS, dtype=np.float64)
            print(
                f"  shard wall stats       "
                f"n={arr.size}  min={arr.min():.2f}s  "
                f"median={np.median(arr):.2f}s  max={arr.max():.2f}s  "
                f"mean={arr.mean():.2f}s"
            )
        print(f"  shards done            {int(_APPLY['n_shards'])}")
    print("=" * 72)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--source", type=str, default="", help="Source zarr path")
    p.add_argument("--target", type=str, default="", help="Target zarr path")
    p.add_argument("--resolution", type=float, default=1.0, help="Target grid °")
    p.add_argument(
        "--poles",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include poles on target latitude axis (default: true)",
    )
    p.add_argument("--start-date", type=str, default="", help="Inclusive start")
    p.add_argument("--end-date", type=str, default="", help="Inclusive end")
    p.add_argument(
        "--max-procs",
        type=int,
        default=-1,
        help="Process pool size (default min(32, cpu//4))",
    )
    p.add_argument(
        "--method",
        default="conservative",
        help="aether remapping method (default conservative)",
    )
    p.add_argument(
        "--weights",
        type=str,
        default="",
        help="Parquet weights path (default: <target>.weights.parquet)",
    )
    p.add_argument(
        "--reuse-weights",
        action="store_true",
        help="Reuse existing Parquet weights if present",
    )
    p.add_argument(
        "--force-init",
        action="store_true",
        help="Delete target zarr before init",
    )
    p.add_argument(
        "--max-shards",
        type=int,
        default=-1,
        help="Cap number of work shards (bench only)",
    )
    p.add_argument(
        "--synthetic",
        action="store_true",
        help="Build a tiny synthetic source under --workdir and run",
    )
    p.add_argument(
        "--workdir",
        type=str,
        default="out/gdi_aether_bench",
        help="Directory for --synthetic source/target",
    )
    return p.parse_args(list(argv) if argv is not None else None)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    _require_zarr()

    # Fresh timers each run (module-level dicts survive spawn re-imports only in parent).
    _STAGE.clear()
    _SHARD_WALLS.clear()
    for k in list(_APPLY):
        _APPLY[k] = 0.0

    import xarray as xr
    from aether import Regridder, grids
    from aether import _mojo

    global _WALL0
    _WALL0 = _tic()
    wall0 = _WALL0
    print(f"aether Mojo kernels: {_mojo.available()}", flush=True)
    print(
        "Live [TIMING n] lines print after each stage; "
        "full report at the end.",
        flush=True,
    )

    if args.synthetic:
        workdir = Path(args.workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        source_path = str(workdir / "source.zarr")
        target_path = str(workdir / "target.zarr")
        t0 = _tic()
        _write_synthetic_source(Path(source_path))
        print(f"[synth] wrote {source_path} in {time.perf_counter() - t0:.2f}s")
    else:
        if not args.source or not args.target:
            raise SystemExit("--source and --target are required (or pass --synthetic)")
        source_path = args.source
        target_path = args.target

    start_date = np.datetime64(args.start_date) if args.start_date else None
    end_date = np.datetime64(args.end_date) if args.end_date else None

    # 1. open source
    t0 = _tic()
    source = xr.open_zarr(source_path, chunks=None, consolidated=False)
    _mark("open_source", t0)
    _stage_done(
        1,
        "open_source",
        f"dims={dict(source.sizes)} nvars={len(source.data_vars)}",
    )

    # 2. destination axes / grid
    t0 = _tic()
    output_lat, output_lon = build_output_axes(args.resolution, with_poles=args.poles)
    dst_grid = grids.latlon(lon=output_lon, lat=output_lat)
    src_grid = grids.latlon(
        lon=np.asarray(source.longitude.data, dtype=np.float64),
        lat=np.asarray(source.latitude.data, dtype=np.float64),
    )
    _mark("build_dst_grid", t0)
    _stage_done(
        2,
        "build_dst_grid",
        f"src={src_grid.shape} dst={dst_grid.shape} res={args.resolution}°",
    )

    # 3. init target
    target_pl = Path(target_path)
    if args.force_init and target_pl.exists():
        shutil.rmtree(target_pl)
    t0 = _tic()
    if not target_pl.exists():
        init_target(source_path, target_path, output_lat, output_lon)
        _mark("init_target", t0)
        _stage_done(3, "init_target", f"-> {target_path}")
    else:
        _STAGE["init_target"] = 0.0
        _stage_done(3, "init_target", f"skipped (exists): {target_path}")

    t0 = _tic()
    target = xr.open_zarr(target_path, chunks=None, consolidated=False)
    _mark("open_target", t0)
    _stage_done(3, "open_target")

    # 4. build / load weights
    weights_path = Path(args.weights) if args.weights else Path(str(target_path) + ".weights.parquet")
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = _tic()
    reuse = bool(args.reuse_weights and weights_path.is_file())
    print(
        f"    … building weights method={args.method!r} "
        f"n_src={src_grid.size} n_dst={dst_grid.size} reuse={reuse} "
        f"(progress prints when done)",
        flush=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        rg = Regridder(
            src_grid,
            dst_grid,
            method=args.method,
            filename=weights_path,
            reuse_weights=reuse,
            extrap="undef",
            input_dims=("latitude", "longitude"),
        )
    _mark("build_weights", t0)
    _stage_done(
        4,
        "build_weights",
        f"nnz={rg.weights.nnz} backend={rg.weights.meta.get('backend')} "
        f"reuse={reuse} file={weights_path}",
    )

    # 5. plan work
    t0 = _tic()
    velocity_pairs, categorical_vars, _scalar_vars = _classify_vars(target)
    vel_u_to_v = dict(velocity_pairs)
    vel_v_vars = [v for _, v in velocity_pairs]
    categorical_set = set(categorical_vars)
    work = _plan_work(target, start_date, end_date, vel_v_vars)
    if args.max_shards > 0:
        work = work[: args.max_shards]
    _mark("plan_work", t0)
    _stage_done(
        5,
        "plan_work",
        f"shards={len(work)} scalar/cat/uv="
        f"{len(_scalar_vars)}/{len(categorical_vars)}/{len(velocity_pairs)}",
    )

    if args.max_procs > 0:
        max_procs = args.max_procs
    else:
        cpus = os.process_cpu_count() or os.cpu_count() or 4
        max_procs = min(32, max(1, cpus // 4))
    max_procs = max(1, min(max_procs, len(work) or 1))

    # 6. apply + write (spawn pool — fork deadlocks with Mojo)
    t0 = _tic()
    _run_apply_pool(
        work,
        categorical_set=categorical_set,
        vel_u_to_v=vel_u_to_v,
        source_path=source_path,
        target_path=target_path,
        weights_path=str(weights_path),
        method=args.method,
        max_procs=max_procs,
    )
    _mark("apply_write", t0)
    _stage_done(6, "apply_write", f"procs={max_procs}")
    if "apply_shards" in _STAGE:
        _stage_done(6, "apply_shards")

    _STAGE["total"] = time.perf_counter() - wall0
    # Exclusive stage sum for % (avoid double-counting nested apply_* markers).
    exclusive = [
        "open_source",
        "build_dst_grid",
        "init_target",
        "open_target",
        "build_weights",
        "plan_work",
        "apply_write",
    ]
    excl_sum = sum(_STAGE.get(k, 0.0) for k in exclusive)
    # Keep reported TOTAL as true wall; percentages use exclusive stages.
    _STAGE["_pct_base"] = excl_sum if excl_sum > 0 else _STAGE["total"]
    _print_report(
        source_path=source_path,
        target_path=target_path,
        method=args.method,
        n_work=len(work),
        max_procs=max_procs,
        src_shape=f"{src_grid.ny}×{src_grid.nx}",
        dst_shape=f"{dst_grid.ny}×{dst_grid.nx}",
        nnz=int(rg.weights.nnz),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
