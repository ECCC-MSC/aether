"""Mojo horizontal stencil / conservative / apply and georef wrappers."""

from __future__ import annotations

import logging

import numpy as np

from aether._mojo.loader import _load, _reload

logger = logging.getLogger(__name__)


def build_stencil(
    fx: np.ndarray,
    fy: np.ndarray,
    nx: int,
    ny: int,
    method: str,
    extrap: str,
    *,
    periodic_lon: bool = False,
    lon_period: int | None = None,
    fast: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build stencil COO in Mojo. Raises ``ExtrapAbort`` on abort.

    ``fast`` uses the span writeback kernel (preallocated numpy buffers);
    otherwise the Python-list reference kernel is used.
    ``lon_period`` is the X wrap modulus when periodic (default ``nx``;
    use ``nx-1`` for repeated-seam axes).
    """
    from aether.errors import ExtrapAbort

    mod = _load()
    if mod is None:
        raise RuntimeError("Mojo kernels unavailable")
    fx = np.ascontiguousarray(fx, dtype=np.float64)
    fy = np.ascontiguousarray(fy, dtype=np.float64)
    period = int(nx if lon_period is None else lon_period)
    if period < 1:
        period = int(nx)
    kernel = getattr(mod, "build_stencil_weights_fast", None) if fast else None
    if kernel is None:
        kernel = mod.build_stencil_weights
    result = kernel(fx, fy, int(nx), int(ny), method, extrap, bool(periodic_lon), int(period))
    if isinstance(result, dict):
        if result.get("abort"):
            raise ExtrapAbort("points outside source grid")
        return (
            np.array(result["row"], dtype=np.int64, copy=True),
            np.array(result["col"], dtype=np.int64, copy=True),
            np.array(result["weight"], dtype=np.float64, copy=True),
        )
    row, col, weight = result
    return (
        np.array(row, dtype=np.int64, copy=True),
        np.array(col, dtype=np.int64, copy=True),
        np.array(weight, dtype=np.float64, copy=True),
    )


def build_aggregation(
    fx: np.ndarray,
    fy: np.ndarray,
    wet: np.ndarray | None,
    meta: tuple,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mojo index-box aggregation COO from reverse-located source indices."""
    mod = _load()
    if mod is None or not hasattr(mod, "build_aggregation_coo"):
        raise RuntimeError("Mojo aggregation kernel unavailable")
    fx = np.ascontiguousarray(fx, dtype=np.float64).reshape(-1)
    fy = np.ascontiguousarray(fy, dtype=np.float64).reshape(-1)
    if wet is None:
        wet_u8 = np.zeros(0, dtype=np.uint8)
    else:
        wet_u8 = np.ascontiguousarray(wet, dtype=np.uint8).reshape(-1)
    result = mod.build_aggregation_coo(fx, fy, wet_u8, meta)
    if isinstance(result, dict):
        return (
            np.array(result["row"], dtype=np.int64, copy=True),
            np.array(result["col"], dtype=np.int64, copy=True),
            np.array(result["weight"], dtype=np.float64, copy=True),
        )
    row, col, weight = result
    return (
        np.array(row, dtype=np.int64, copy=True),
        np.array(col, dtype=np.int64, copy=True),
        np.array(weight, dtype=np.float64, copy=True),
    )


def build_conservative(
    src_lon_e: np.ndarray,
    src_lat_e: np.ndarray,
    dst_lon_e: np.ndarray,
    dst_lat_e: np.ndarray,
    periodic: bool,
    normalize: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mojo rectilinear conservative COO from cell-edge arrays."""
    mod = _load()
    if mod is None or not hasattr(mod, "build_conservative_weights"):
        raise RuntimeError("Mojo conservative kernel unavailable")
    result = mod.build_conservative_weights(
        np.ascontiguousarray(src_lon_e, dtype=np.float64),
        np.ascontiguousarray(src_lat_e, dtype=np.float64),
        np.ascontiguousarray(dst_lon_e, dtype=np.float64),
        np.ascontiguousarray(dst_lat_e, dtype=np.float64),
        bool(periodic),
        bool(normalize),
    )
    if isinstance(result, dict):
        return (
            np.array(result["row"], dtype=np.int64, copy=True),
            np.array(result["col"], dtype=np.int64, copy=True),
            np.array(result["weight"], dtype=np.float64, copy=True),
        )
    row, col, weight = result
    return (
        np.array(row, dtype=np.int64, copy=True),
        np.array(col, dtype=np.int64, copy=True),
        np.array(weight, dtype=np.float64, copy=True),
    )


def build_polygon_conservative(
    src_quads: np.ndarray,
    dst_quads: np.ndarray,
    src_areas: np.ndarray,
    src_bboxes: np.ndarray,
    dst_ok: np.ndarray,
    periodic: bool,
    normalize: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mojo polygon-overlap COO from precomputed quads / areas / bboxes."""
    mod = _load()
    if mod is None or not hasattr(mod, "build_polygon_conservative_weights"):
        raise RuntimeError("Mojo polygon conservative kernel unavailable")
    result = mod.build_polygon_conservative_weights(
        np.ascontiguousarray(src_quads, dtype=np.float64),
        np.ascontiguousarray(dst_quads, dtype=np.float64),
        np.ascontiguousarray(src_areas, dtype=np.float64),
        np.ascontiguousarray(src_bboxes, dtype=np.float64),
        np.ascontiguousarray(dst_ok, dtype=bool),
        bool(periodic),
        bool(normalize),
    )
    if isinstance(result, dict):
        return (
            np.array(result["row"], dtype=np.int64, copy=True),
            np.array(result["col"], dtype=np.int64, copy=True),
            np.array(result["weight"], dtype=np.float64, copy=True),
        )
    row, col, weight = result
    return (
        np.array(row, dtype=np.int64, copy=True),
        np.array(col, dtype=np.int64, copy=True),
        np.array(weight, dtype=np.float64, copy=True),
    )


def apply_weights(
    flat: np.ndarray,
    row: np.ndarray,
    col: np.ndarray,
    weight: np.ndarray,
    n_dst: int,
    extrap_value: float,
) -> np.ndarray:
    """COO apply (legacy). Prefer :func:`apply_weights_csr` for production Mojo."""
    mod = _load()
    if mod is None:
        raise RuntimeError("Mojo kernels unavailable")
    flat = np.ascontiguousarray(flat, dtype=np.float64)
    row = np.ascontiguousarray(row, dtype=np.int64)
    col = np.ascontiguousarray(col, dtype=np.int64)
    weight = np.ascontiguousarray(weight, dtype=np.float64)
    out = mod.apply_weights(flat, row, col, weight, int(n_dst), float(extrap_value))
    return np.array(out, dtype=np.float64, copy=True)


def apply_weights_csr(
    flat: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    extrap_value: float,
    *,
    field_chunk: int | None = None,
) -> np.ndarray:
    """CSR SpMV/SpMM via Mojo ``apply_weights_csr``.

    ``flat`` shape ``(n_fields, n_src)`` → ``(n_fields, n_dst)``. SpMV always
    promotes to float64 (#44); callers cast the result to the desired apply
    dtype. Large ``n_fields`` are applied in RHS chunks.
    """
    from aether.vectorized import apply_field_chunk

    mod = _load()
    if mod is None or not hasattr(mod, "apply_weights_csr"):
        mod = _reload()
    if mod is None or not hasattr(mod, "apply_weights_csr"):
        raise RuntimeError("Mojo apply_weights_csr unavailable")

    flat = np.asarray(flat)
    if flat.ndim == 1:
        flat = flat.reshape(1, -1)
    src_dt = np.dtype(data.dtype)
    if src_dt not in (np.float32, np.float64):
        raise ValueError(f"CSR data dtype must be float32 or float64; got {src_dt}")
    # Always accumulate in float64 so demoted f32 CSR cannot break partition-of-unity.
    flat = np.ascontiguousarray(flat, dtype=np.float64)
    indptr = np.ascontiguousarray(indptr, dtype=np.int64)
    indices_a = np.asarray(indices)
    if indices_a.dtype == np.int32 and indices_a.flags["C_CONTIGUOUS"]:
        indices = indices_a
    else:
        indices = np.ascontiguousarray(indices_a, dtype=np.int64)
    data = np.ascontiguousarray(data, dtype=np.float64)
    n_fields, _n_src = flat.shape
    n_dst = int(indptr.shape[0]) - 1
    fill = float(extrap_value)

    chunk = (
        int(field_chunk)
        if field_chunk is not None
        else apply_field_chunk(n_dst, n_fields, np.dtype(np.float64).itemsize)
    )
    chunk = max(1, min(chunk, n_fields)) if n_fields else 1

    if n_fields == 0:
        return np.zeros((0, n_dst), dtype=np.float64)

    if n_fields <= chunk:
        out = mod.apply_weights_csr(flat, indptr, indices, data, fill)
        return np.asarray(out, dtype=np.float64)

    out = np.empty((n_fields, n_dst), dtype=np.float64)
    for i0 in range(0, n_fields, chunk):
        i1 = min(n_fields, i0 + chunk)
        part = mod.apply_weights_csr(flat[i0:i1], indptr, indices, data, fill)
        out[i0:i1] = np.asarray(part, dtype=np.float64)
    return out


def apply_weights_gpu(
    flat: np.ndarray,
    row: np.ndarray,
    col: np.ndarray,
    weight: np.ndarray,
    n_dst: int,
    extrap_value: float,
) -> np.ndarray | None:
    """Experimental GPU path; returns None if accelerator unavailable."""
    mod = _load()
    if mod is None or not hasattr(mod, "apply_weights_gpu"):
        return None
    try:
        out = mod.apply_weights_gpu(
            np.ascontiguousarray(flat, dtype=np.float64),
            np.ascontiguousarray(row, dtype=np.int64),
            np.ascontiguousarray(col, dtype=np.int64),
            np.ascontiguousarray(weight, dtype=np.float64),
            int(n_dst),
            float(extrap_value),
        )
        if out is None:
            return None
        return np.asarray(out, dtype=np.float64)
    except Exception as exc:  # pragma: no cover
        logger.debug("GPU apply failed: %s", exc)
        return None


def o_ll_to_xy(
    lon_grid: np.ndarray,
    lat_grid: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    seeds: np.ndarray,
    *,
    bdy=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Mojo GeoRef_LL2XY_O cell map; ``seeds`` shape ``(n_query, k)`` int64.

    Optional ``bdy`` (``OceanBdy`` or attrs-compatible) enables fold/halo
    corner walks matching NumPy ``o_ll_to_xy_from_seeds(..., bdy=...)``.
    """
    mod = _load()
    if mod is None or not hasattr(mod, "o_ll_to_xy"):
        mod = _reload()
    if mod is None or not hasattr(mod, "o_ll_to_xy"):
        raise RuntimeError("Mojo o_ll_to_xy unavailable")
    lon_g = np.ascontiguousarray(lon_grid, dtype=np.float64)
    lat_g = np.ascontiguousarray(lat_grid, dtype=np.float64)
    if lon_g.ndim != 2 or lon_g.shape != lat_g.shape:
        raise ValueError("lon_grid/lat_grid must be matching 2D arrays")
    ny, nx = lon_g.shape
    lon_q = np.ascontiguousarray(np.asarray(lon, dtype=np.float64).reshape(-1))
    lat_q = np.ascontiguousarray(np.asarray(lat, dtype=np.float64).reshape(-1))
    if lon_q.shape != lat_q.shape:
        raise ValueError("lon/lat shape mismatch")
    n = int(lon_q.size)
    seeds_a = np.ascontiguousarray(np.asarray(seeds, dtype=np.int64).reshape(n, -1))
    k = int(seeds_a.shape[1])
    fx = np.full(n, np.nan, dtype=np.float64)
    fy = np.full(n, np.nan, dtype=np.float64)
    from aether.aggregation import _nbdy_code
    from aether.ocean_bdy import OceanBdy

    if bdy is None:
        ob = OceanBdy()
    elif isinstance(bdy, OceanBdy):
        ob = bdy
    else:
        ob = OceanBdy.from_attrs(bdy)
    opts = (
        int(nx),
        int(ny),
        k,
        int(bool(ob.webdy)),
        int(ob.werepeat),
        int(ob.nrepeat),
        int(_nbdy_code(ob.nbdy)),
    )
    mod.o_ll_to_xy(
        np.ascontiguousarray(lon_g.ravel()),
        np.ascontiguousarray(lat_g.ravel()),
        lon_q,
        lat_q,
        np.ascontiguousarray(seeds_a.ravel()),
        fx,
        fy,
        opts,
    )
    shape = np.asarray(lon).shape
    return fx.reshape(shape), fy.reshape(shape)


def o_xy_to_ll(
    lon_grid: np.ndarray,
    lat_grid: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Mojo GeoRef_XY2LL_O bilinear sample of 2D axes."""
    mod = _load()
    if mod is None or not hasattr(mod, "o_xy_to_ll"):
        mod = _reload()
    if mod is None or not hasattr(mod, "o_xy_to_ll"):
        raise RuntimeError("Mojo o_xy_to_ll unavailable")
    lon_g = np.ascontiguousarray(lon_grid, dtype=np.float64)
    lat_g = np.ascontiguousarray(lat_grid, dtype=np.float64)
    if lon_g.ndim != 2 or lon_g.shape != lat_g.shape:
        raise ValueError("lon_grid/lat_grid must be matching 2D arrays")
    ny, nx = lon_g.shape
    x_a = np.ascontiguousarray(np.asarray(x, dtype=np.float64).reshape(-1))
    y_a = np.ascontiguousarray(np.asarray(y, dtype=np.float64).reshape(-1))
    if x_a.shape != y_a.shape:
        raise ValueError("x/y shape mismatch")
    out_lon = np.empty(x_a.shape, dtype=np.float64)
    out_lat = np.empty(y_a.shape, dtype=np.float64)
    mod.o_xy_to_ll(
        np.ascontiguousarray(lon_g.ravel()),
        np.ascontiguousarray(lat_g.ravel()),
        x_a,
        y_a,
        out_lon,
        out_lat,
        int(nx),
        int(ny),
    )
    shape = np.asarray(x).shape
    return out_lon.reshape(shape), out_lat.reshape(shape)


def geographic_to_rotated_egrid(
    xlat1: float,
    xlon1: float,
    xlat2: float,
    xlon2: float,
    lat: np.ndarray,
    lon: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Mojo geographic → rotated E-grid (rlat, rlon)."""
    mod = _load()
    if mod is None or not hasattr(mod, "geographic_to_rotated_egrid"):
        mod = _reload()
    if mod is None or not hasattr(mod, "geographic_to_rotated_egrid"):
        raise RuntimeError("Mojo geographic_to_rotated_egrid unavailable")
    lat_a = np.ascontiguousarray(np.asarray(lat, dtype=np.float64))
    lon_a = np.ascontiguousarray(np.asarray(lon, dtype=np.float64))
    if lat_a.shape != lon_a.shape:
        raise ValueError("lat/lon shape mismatch")
    shape = lat_a.shape
    lat_f = lat_a.reshape(-1)
    lon_f = lon_a.reshape(-1)
    out_rlat = np.empty(lat_f.shape, dtype=np.float64)
    out_rlon = np.empty(lon_f.shape, dtype=np.float64)
    mod.geographic_to_rotated_egrid(
        (float(xlat1), float(xlon1), float(xlat2), float(xlon2)),
        lat_f,
        lon_f,
        out_rlat,
        out_rlon,
    )
    return out_rlat.reshape(shape), out_rlon.reshape(shape)


def rotated_egrid_to_lonlat(
    xlat1: float,
    xlon1: float,
    xlat2: float,
    xlon2: float,
    rlat: np.ndarray,
    rlon: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Mojo rotated E → geographic (lat, lon). Mesh when both inputs are 1-D."""
    mod = _load()
    if mod is None or not hasattr(mod, "rotated_egrid_to_lonlat"):
        mod = _reload()
    if mod is None or not hasattr(mod, "rotated_egrid_to_lonlat"):
        raise RuntimeError("Mojo rotated_egrid_to_lonlat unavailable")
    rlat_a = np.ascontiguousarray(np.asarray(rlat, dtype=np.float64))
    rlon_a = np.ascontiguousarray(np.asarray(rlon, dtype=np.float64))
    mesh = rlat_a.ndim == 1 and rlon_a.ndim == 1
    if mesh:
        nlat = int(rlat_a.size)
        nlon = int(rlon_a.size)
        out_lat = np.empty((nlat, nlon), dtype=np.float64)
        out_lon = np.empty((nlat, nlon), dtype=np.float64)
        mod.rotated_egrid_to_lonlat(
            (float(xlat1), float(xlon1), float(xlat2), float(xlon2), 1),
            rlat_a,
            rlon_a,
            out_lat.reshape(-1),
            out_lon.reshape(-1),
        )
        return out_lat, out_lon
    if rlat_a.shape != rlon_a.shape:
        raise ValueError("rlat/rlon shape mismatch")
    shape = rlat_a.shape
    out_lat = np.empty(rlat_a.size, dtype=np.float64)
    out_lon = np.empty(rlon_a.size, dtype=np.float64)
    mod.rotated_egrid_to_lonlat(
        (float(xlat1), float(xlon1), float(xlat2), float(xlon2), 0),
        rlat_a.reshape(-1),
        rlon_a.reshape(-1),
        out_lat,
        out_lon,
    )
    return out_lat.reshape(shape), out_lon.reshape(shape)


def ps_ll_to_xy(
    lat: np.ndarray,
    lon: np.ndarray,
    *,
    pi: float,
    pj: float,
    d60: float,
    dlon: float,
    grtyp: str = "N",
) -> tuple[np.ndarray, np.ndarray]:
    """Mojo geographic → polar-stereo 0-based fractional indices."""
    mod = _load()
    if mod is None or not hasattr(mod, "ps_ll_to_xy"):
        mod = _reload()
    if mod is None or not hasattr(mod, "ps_ll_to_xy"):
        raise RuntimeError("Mojo ps_ll_to_xy unavailable")
    lat_a = np.ascontiguousarray(np.asarray(lat, dtype=np.float64))
    lon_a = np.ascontiguousarray(np.asarray(lon, dtype=np.float64))
    if lat_a.shape != lon_a.shape:
        raise ValueError("lat/lon shape mismatch")
    shape = lat_a.shape
    g = str(grtyp).strip().upper()
    nhem = 1 if g == "N" else 2
    fx = np.empty(lat_a.size, dtype=np.float64)
    fy = np.empty(lon_a.size, dtype=np.float64)
    mod.ps_ll_to_xy(
        lat_a.reshape(-1),
        lon_a.reshape(-1),
        (float(pi), float(pj), float(d60), float(dlon), int(nhem)),
        fx,
        fy,
    )
    return fx.reshape(shape), fy.reshape(shape)


def t_ll_to_xy(
    lat: np.ndarray,
    lon: np.ndarray,
    *,
    clat: float,
    clon: float,
    d60: float,
    ni: int,
    nj: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Mojo geographic → T-grid 1-based fractional indices."""
    mod = _load()
    if mod is None or not hasattr(mod, "t_ll_to_xy"):
        mod = _reload()
    if mod is None or not hasattr(mod, "t_ll_to_xy"):
        raise RuntimeError("Mojo t_ll_to_xy unavailable")
    lat_a = np.ascontiguousarray(np.asarray(lat, dtype=np.float64))
    lon_a = np.ascontiguousarray(np.asarray(lon, dtype=np.float64))
    if lat_a.shape != lon_a.shape:
        raise ValueError("lat/lon shape mismatch")
    shape = lat_a.shape
    ox = np.empty(lat_a.size, dtype=np.float64)
    oy = np.empty(lon_a.size, dtype=np.float64)
    mod.t_ll_to_xy(
        lat_a.reshape(-1),
        lon_a.reshape(-1),
        (float(clat), float(clon), float(d60), int(ni), int(nj)),
        ox,
        oy,
    )
    return ox.reshape(shape), oy.reshape(shape)


def lambert_ll_to_xy_m(
    lat: np.ndarray,
    lon: np.ndarray,
    *,
    latin1: float,
    latin2: float,
    yaxislat: float,
    yaxislon: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Mojo geographic → Lambert metres."""
    mod = _load()
    if mod is None or not hasattr(mod, "lambert_ll_to_xy_m"):
        mod = _reload()
    if mod is None or not hasattr(mod, "lambert_ll_to_xy_m"):
        raise RuntimeError("Mojo lambert_ll_to_xy_m unavailable")
    lat_a = np.ascontiguousarray(np.asarray(lat, dtype=np.float64))
    lon_a = np.ascontiguousarray(np.asarray(lon, dtype=np.float64))
    if lat_a.shape != lon_a.shape:
        raise ValueError("lat/lon shape mismatch")
    shape = lat_a.shape
    ox = np.empty(lat_a.size, dtype=np.float64)
    oy = np.empty(lon_a.size, dtype=np.float64)
    mod.lambert_ll_to_xy_m(
        lat_a.reshape(-1),
        lon_a.reshape(-1),
        (float(latin1), float(latin2), float(yaxislat), float(yaxislon)),
        ox,
        oy,
    )
    return ox.reshape(shape), oy.reshape(shape)


def lambert_xy_m_to_ll(
    x: np.ndarray,
    y: np.ndarray,
    *,
    latin1: float,
    latin2: float,
    yaxislat: float,
    yaxislon: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Mojo Lambert metres → geographic."""
    mod = _load()
    if mod is None or not hasattr(mod, "lambert_xy_m_to_ll"):
        mod = _reload()
    if mod is None or not hasattr(mod, "lambert_xy_m_to_ll"):
        raise RuntimeError("Mojo lambert_xy_m_to_ll unavailable")
    x_a = np.ascontiguousarray(np.asarray(x, dtype=np.float64))
    y_a = np.ascontiguousarray(np.asarray(y, dtype=np.float64))
    if x_a.shape != y_a.shape:
        raise ValueError("x/y shape mismatch")
    shape = x_a.shape
    olat = np.empty(x_a.size, dtype=np.float64)
    olon = np.empty(y_a.size, dtype=np.float64)
    mod.lambert_xy_m_to_ll(
        x_a.reshape(-1),
        y_a.reshape(-1),
        (float(latin1), float(latin2), float(yaxislat), float(yaxislon)),
        olat,
        olon,
    )
    return olat.reshape(shape), olon.reshape(shape)


def spi_scatter_celldim1(
    field: np.ndarray,
    di: np.ndarray,
    dj: np.ndarray,
    buffer: np.ndarray,
    accum: np.ndarray,
    meta: tuple,
) -> None:
    """Mojo celldim-1 SPI AVERAGE scatter (in-place buffer/accum).

    ``meta`` = ``(nx, ny, nodata)``. Pre-mask ``field`` where wet=0.
    """
    mod = _load()
    if mod is None or not hasattr(mod, "spi_scatter_celldim1"):
        mod = _reload()
    if mod is None or not hasattr(mod, "spi_scatter_celldim1"):
        raise RuntimeError("Mojo spi_scatter_celldim1 unavailable")
    mod.spi_scatter_celldim1(field, di, dj, buffer, accum, meta)


def spi_scatter_celldim2(
    field: np.ndarray,
    boxes: np.ndarray,
    buffer: np.ndarray,
    accum: np.ndarray,
    meta: tuple,
) -> None:
    """Mojo celldim-2 SPI AVERAGE AABB scatter (in-place buffer/accum).

    ``boxes`` shape ``(n, 4)``; ``meta`` = ``(nx, ny, wrap_int, nodata)``.
    """
    mod = _load()
    if mod is None or not hasattr(mod, "spi_scatter_celldim2"):
        mod = _reload()
    if mod is None or not hasattr(mod, "spi_scatter_celldim2"):
        raise RuntimeError("Mojo spi_scatter_celldim2 unavailable")
    mod.spi_scatter_celldim2(field, boxes, buffer, accum, meta)


def o_uv2wd_compact(
    uu: np.ndarray,
    vv: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    di: np.ndarray,
    dj: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Mojo compact O UV2WD on 1-D samples."""
    mod = _load()
    if mod is None or not hasattr(mod, "o_uv2wd_compact"):
        mod = _reload()
    if mod is None or not hasattr(mod, "o_uv2wd_compact"):
        raise RuntimeError("Mojo o_uv2wd_compact unavailable")
    return mod.o_uv2wd_compact(uu, vv, lon, lat, di, dj)


def o_wd2uv_compact(
    spd: np.ndarray,
    direction: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    di: np.ndarray,
    dj: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Mojo compact O WD2UV on 1-D samples."""
    mod = _load()
    if mod is None or not hasattr(mod, "o_wd2uv_compact"):
        mod = _reload()
    if mod is None or not hasattr(mod, "o_wd2uv_compact"):
        raise RuntimeError("Mojo o_wd2uv_compact unavailable")
    return mod.o_wd2uv_compact(spd, direction, lon, lat, di, dj)


def extrema_flags(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """8-neighbour H/L uint8 masks, shape ``(ny, nx)``."""
    mod = _load()
    if mod is None or not hasattr(mod, "extrema_flags"):
        mod = _reload()
    if mod is None or not hasattr(mod, "extrema_flags"):
        raise RuntimeError("Mojo extrema_flags unavailable")
    z2 = np.ascontiguousarray(z, dtype=np.float64)
    if z2.ndim != 2:
        raise ValueError("extrema_flags: z must be 2-D (ny, nx)")
    ny, nx = int(z2.shape[0]), int(z2.shape[1])
    hi, lo = mod.extrema_flags(z2.reshape(-1), (ny, nx))
    return (
        np.asarray(hi, dtype=np.uint8).reshape(ny, nx),
        np.asarray(lo, dtype=np.uint8).reshape(ny, nx),
    )


def isolines_segments(
    z: np.ndarray,
    levels: np.ndarray,
    periodic: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Marching-squares segments ``(i0, j0, i1, j1, level_idx)``."""
    mod = _load()
    if mod is None or not hasattr(mod, "isolines_segments"):
        mod = _reload()
    if mod is None or not hasattr(mod, "isolines_segments"):
        raise RuntimeError("Mojo isolines_segments unavailable")
    z2 = np.ascontiguousarray(z, dtype=np.float64)
    if z2.ndim != 2:
        raise ValueError("isolines_segments: z must be 2-D (ny, nx)")
    ny, nx = int(z2.shape[0]), int(z2.shape[1])
    lev = np.ascontiguousarray(np.asarray(levels, dtype=np.float64).reshape(-1))
    i0, j0, i1, j1, li = mod.isolines_segments(z2.reshape(-1), lev, (ny, nx, bool(periodic)))
    return (
        np.asarray(i0, dtype=np.float64).reshape(-1),
        np.asarray(j0, dtype=np.float64).reshape(-1),
        np.asarray(i1, dtype=np.float64).reshape(-1),
        np.asarray(j1, dtype=np.float64).reshape(-1),
        np.asarray(li, dtype=np.int32).reshape(-1),
    )


def barbs_batch(
    u: np.ndarray,
    v: np.ndarray,
    flip: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Mojo CSR barb emit: tails + unit-staff polygon verts."""
    mod = _load()
    if mod is None or not hasattr(mod, "barbs_batch"):
        mod = _reload()
    if mod is None or not hasattr(mod, "barbs_batch"):
        raise RuntimeError("Mojo barbs_batch unavailable")
    u1 = np.ascontiguousarray(u, dtype=np.float64).reshape(-1)
    v1 = np.ascontiguousarray(v, dtype=np.float64).reshape(-1)
    n = int(u1.size)
    if int(v1.size) != n:
        raise ValueError("barbs_batch: u and v must have the same length")
    if n == 0:
        z32 = np.zeros(0, dtype=np.int32)
        z8 = np.zeros(0, dtype=np.uint8)
        return (
            z32,
            z32.copy(),
            z8,
            z8.copy(),
            np.zeros(1, dtype=np.int32),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
        )
    flip_a = np.array(
        np.broadcast_to(np.asarray(flip).reshape(-1), (n,)),
        dtype=np.uint8,
        copy=True,
    )
    n_flags, n_barbs, half, empty, offsets, x, y = mod.barbs_batch(u1, v1, flip_a)
    return (
        np.asarray(n_flags, dtype=np.int32).reshape(-1),
        np.asarray(n_barbs, dtype=np.int32).reshape(-1),
        np.asarray(half, dtype=np.uint8).reshape(-1),
        np.asarray(empty, dtype=np.uint8).reshape(-1),
        np.asarray(offsets, dtype=np.int32).reshape(-1),
        np.asarray(x, dtype=np.float64).reshape(-1),
        np.asarray(y, dtype=np.float64).reshape(-1),
    )


def extrema_disk_stats(
    z: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    cand_i: np.ndarray,
    cand_j: np.ndarray,
    high: np.ndarray,
    di_row: np.ndarray,
    dj_row: np.ndarray,
    radius_m: float,
    periodic: bool,
    earth_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Geodesic-disk uniqueness (uint8) and prominence (float64) per candidate."""
    from aether._field2d import EARTH_RADIUS_M

    mod = _load()
    if mod is None or not hasattr(mod, "extrema_disk_stats"):
        mod = _reload()
    if mod is None or not hasattr(mod, "extrema_disk_stats"):
        raise RuntimeError("Mojo extrema_disk_stats unavailable")
    z2 = np.ascontiguousarray(z, dtype=np.float64)
    if z2.ndim != 2:
        raise ValueError("extrema_disk_stats: z must be 2-D (ny, nx)")
    ny, nx = int(z2.shape[0]), int(z2.shape[1])
    lon2 = np.ascontiguousarray(lon, dtype=np.float64).reshape(ny, nx)
    lat2 = np.ascontiguousarray(lat, dtype=np.float64).reshape(ny, nx)
    em = float(EARTH_RADIUS_M if earth_m is None else earth_m)
    unique, prom = mod.extrema_disk_stats(
        z2.reshape(-1),
        lon2.reshape(-1),
        lat2.reshape(-1),
        (
            np.ascontiguousarray(cand_i, dtype=np.int32).reshape(-1),
            np.ascontiguousarray(cand_j, dtype=np.int32).reshape(-1),
            np.ascontiguousarray(high, dtype=np.uint8).reshape(-1),
        ),
        (
            np.ascontiguousarray(di_row, dtype=np.float64).reshape(-1),
            np.ascontiguousarray(dj_row, dtype=np.float64).reshape(-1),
        ),
        (ny, nx, float(radius_m), em, bool(periodic)),
    )
    return (
        np.asarray(unique, dtype=np.uint8),
        np.asarray(prom, dtype=np.float64),
    )


def e_uv2wd_compact(
    uu: np.ndarray,
    vv: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    rlon: np.ndarray,
    rlat: np.ndarray,
    rot: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Mojo compact E UV2WD with cached rlat/rlon and 3×3 rot."""
    mod = _load()
    if mod is None or not hasattr(mod, "e_uv2wd_compact"):
        mod = _reload()
    if mod is None or not hasattr(mod, "e_uv2wd_compact"):
        raise RuntimeError("Mojo e_uv2wd_compact unavailable")
    return mod.e_uv2wd_compact(uu, vv, lon, lat, rlon, rlat, rot)


def labg_uv2wd_compact(
    uu: np.ndarray,
    vv: np.ndarray,
    want_speed: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Mojo fused LABG UV2WD (hypot + meteorological direction)."""
    mod = _load()
    if mod is None or not hasattr(mod, "labg_uv2wd_compact"):
        mod = _reload()
    if mod is None or not hasattr(mod, "labg_uv2wd_compact"):
        raise RuntimeError("Mojo labg_uv2wd_compact unavailable")
    return mod.labg_uv2wd_compact(uu, vv, bool(want_speed))


def n_uv2wd_compact(
    uu: np.ndarray,
    vv: np.ndarray,
    lon: np.ndarray,
    dgrw: float,
    want_speed: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Mojo fused N UV2WD."""
    mod = _load()
    if mod is None or not hasattr(mod, "n_uv2wd_compact"):
        mod = _reload()
    if mod is None or not hasattr(mod, "n_uv2wd_compact"):
        raise RuntimeError("Mojo n_uv2wd_compact unavailable")
    return mod.n_uv2wd_compact(uu, vv, lon, float(dgrw), bool(want_speed))


def s_uv2wd_compact(
    uu: np.ndarray,
    vv: np.ndarray,
    lon: np.ndarray,
    dgrw: float,
    want_speed: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Mojo fused S UV2WD."""
    mod = _load()
    if mod is None or not hasattr(mod, "s_uv2wd_compact"):
        mod = _reload()
    if mod is None or not hasattr(mod, "s_uv2wd_compact"):
        raise RuntimeError("Mojo s_uv2wd_compact unavailable")
    return mod.s_uv2wd_compact(uu, vv, lon, float(dgrw), bool(want_speed))


def spatial_weighted_average(
    field: np.ndarray,
    out: np.ndarray,
    geo: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    gates: tuple[np.ndarray, np.ndarray, np.ndarray],
    meta: tuple,
) -> None:
    """Mojo SpatialWeightedAveraging neighbourhood mean (in-place ``out``)."""
    mod = _load()
    if mod is None or not hasattr(mod, "spatial_weighted_average"):
        mod = _reload()
    if mod is None or not hasattr(mod, "spatial_weighted_average"):
        raise RuntimeError("Mojo spatial_weighted_average unavailable")
    mod.spatial_weighted_average(field, out, geo, gates, meta)


def stenfilt(
    field: np.ndarray,
    fac: np.ndarray,
    meta: tuple,
) -> None:
    """Mojo PGSM/Spooki stenfilt (in-place on flattened ``field``)."""
    mod = _load()
    if mod is None or not hasattr(mod, "stenfilt"):
        mod = _reload()
    if mod is None or not hasattr(mod, "stenfilt"):
        raise RuntimeError("Mojo stenfilt unavailable")
    field = np.ascontiguousarray(field, dtype=np.float32)
    fac = np.ascontiguousarray(fac, dtype=np.float32)
    mod.stenfilt(field.reshape(-1), fac.reshape(-1), meta)
