"""SPI GeoScan AVERAGE + NOP (source-driven scatter mean).

Port of scalar ``GeoRef_InterpAverage`` / ``GeoScan_Get`` /
``GeoRef_InterpFinalize`` from ``inspiration/georef/src/lib/Def.c``.
Distinct from cstintrp ``average`` (Chebyshev reverse-locate) and from
spherical ``conservative``.

Hot path: batch ``xy_to_ll`` / ``ll_to_xy`` then Mojo (or NumPy) scatter.
Scalar loop kept for debugging / parity tests.
"""

from __future__ import annotations

import os
from typing import List, Optional, Tuple, Union

import numpy as np

from aether.errors import MethodError
from aether.grid import Grid


def spi_round(v: float) -> int:
    """SPI ``ROUND(V)`` = ``(int)(V + 0.5)`` (C truncate toward zero)."""
    return int(np.trunc(float(v) + 0.5))


def spi_round_arr(v: np.ndarray) -> np.ndarray:
    """Vectorized SPI ``ROUND`` → ``int64``."""
    return np.trunc(np.asarray(v, dtype=np.float64) + 0.5).astype(np.int64)


def _validate_celldim(celldim: int) -> int:
    try:
        dim = int(celldim)
    except (TypeError, ValueError) as exc:
        raise MethodError(f"invalid celldim={celldim!r}") from exc
    if dim not in (1, 2):
        raise MethodError(f"celldim must be 1 or 2; got {dim}")
    return dim


def _src_sample_xy(
    i: int, j: int, *, celldim: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Source sample indices for GeoScan (0-based aether).

    celldim 1 → cell centre ``(i, j)``.
    celldim 2 → four corners at ``i±0.5``, ``j±0.5`` (row-major GeoScan order).
    """
    if celldim == 1:
        return np.asarray([float(i)]), np.asarray([float(j)])
    xs = np.asarray(
        [i - 0.5, i + 0.5, i - 0.5, i + 0.5], dtype=np.float64
    )
    ys = np.asarray(
        [j - 0.5, j - 0.5, j + 0.5, j + 0.5], dtype=np.float64
    )
    return xs, ys


def _dest_aabb(
    di: np.ndarray,
    dj: np.ndarray,
    *,
    celldim: int,
) -> Optional[Tuple[int, int, int, int]]:
    """ROUND dest AABB from projected sample indices; None if all non-finite."""
    di = np.asarray(di, dtype=np.float64).ravel()
    dj = np.asarray(dj, dtype=np.float64).ravel()
    ok = np.isfinite(di) & np.isfinite(dj)
    if not np.any(ok):
        return None
    di = di[ok]
    dj = dj[ok]
    if celldim == 1:
        return (
            spi_round(float(di[0])),
            spi_round(float(dj[0])),
            spi_round(float(di[0])),
            spi_round(float(dj[0])),
        )
    di0 = spi_round(float(np.min(di)))
    dj0 = spi_round(float(np.min(dj)))
    di1 = spi_round(float(np.max(di)))
    dj1 = spi_round(float(np.max(dj)))
    return di0, dj0, di1, dj1


def _iter_dest_cells(
    di0: int,
    dj0: int,
    di1: int,
    dj1: int,
    *,
    nx: int,
    ny: int,
    wrap: bool,
) -> List[Tuple[int, int]]:
    """Clamp / wrap dest AABB → list of ``(i, j)`` cells (Def.c ~2178–2202)."""
    if di0 >= nx or dj0 >= ny or di1 < 0 or dj1 < 0:
        return []
    # Polar / full-span reject (yin-yang safeguard in SPI).
    if (di0 < 0 and di1 > nx) or (dj0 < 0 and dj1 > ny):
        return []

    if di0 < 0:
        di0 = 0
    if dj0 < 0:
        dj0 = 0
    if di1 > nx - 1:
        di1 = nx - 1
    if dj1 > ny - 1:
        dj1 = ny - 1

    n2 = nx >> 1
    if wrap and di0 < n2 and di1 > n2 and (di1 - di0) > n2:
        di0, di1 = di1, di0 + nx

    out: List[Tuple[int, int]] = []
    for jd in range(dj0, dj1 + 1):
        for id_ in range(di0, di1 + 1):
            ii = id_ - nx if id_ >= nx else id_
            if 0 <= ii < nx and 0 <= jd < ny:
                out.append((ii, jd))
    return out


def _nodata_mask(field: np.ndarray, nodata: float) -> np.ndarray:
    """True where ``field`` is nodata / non-finite."""
    if np.isnan(nodata):
        return ~np.isfinite(field)
    return (~np.isfinite(field)) | (field == nodata)


def _wet_u8(
    n: int,
    ny_s: int,
    nx_s: int,
    src_valid: Optional[np.ndarray],
) -> np.ndarray:
    if src_valid is None:
        return np.ones(n, dtype=np.uint8)
    return np.asarray(src_valid, dtype=np.uint8).reshape(ny_s, nx_s).ravel()


def _project_centres(src: Grid, dst: Grid) -> Tuple[np.ndarray, np.ndarray]:
    ny_s, nx_s = int(src.ny), int(src.nx)
    ii, jj = np.meshgrid(
        np.arange(nx_s, dtype=np.float64),
        np.arange(ny_s, dtype=np.float64),
        indexing="xy",
    )
    lon, lat = src.xy_to_ll(ii, jj)
    return dst.ll_to_xy(lon, lat)


def _project_corner_aabb(
    src: Grid, dst: Grid
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-source ROUND AABB ``(di0, dj0, di1, dj1)`` from four corners."""
    ny_s, nx_s = int(src.ny), int(src.nx)
    ii, jj = np.meshgrid(
        np.arange(nx_s, dtype=np.float64),
        np.arange(ny_s, dtype=np.float64),
        indexing="xy",
    )
    corners_x = (ii - 0.5, ii + 0.5, ii - 0.5, ii + 0.5)
    corners_y = (jj - 0.5, jj - 0.5, jj + 0.5, jj + 0.5)
    di_stack = []
    dj_stack = []
    for sx, sy in zip(corners_x, corners_y):
        lon, lat = src.xy_to_ll(sx, sy)
        di, dj = dst.ll_to_xy(lon, lat)
        di_stack.append(np.asarray(di, dtype=np.float64))
        dj_stack.append(np.asarray(dj, dtype=np.float64))
    di4 = np.stack(di_stack, axis=0)
    dj4 = np.stack(dj_stack, axis=0)
    ok = np.isfinite(di4) & np.isfinite(dj4)
    di4m = np.where(ok, di4, np.nan)
    dj4m = np.where(ok, dj4, np.nan)
    with np.errstate(all="ignore"):
        di_min = np.nanmin(di4m, axis=0)
        dj_min = np.nanmin(dj4m, axis=0)
        di_max = np.nanmax(di4m, axis=0)
        dj_max = np.nanmax(dj4m, axis=0)
    none_ok = ~np.any(ok, axis=0)
    di0 = np.empty(ny_s * nx_s, dtype=np.int64)
    dj0 = np.empty(ny_s * nx_s, dtype=np.int64)
    di1 = np.empty(ny_s * nx_s, dtype=np.int64)
    dj1 = np.empty(ny_s * nx_s, dtype=np.int64)
    good = ~none_ok.ravel()
    di0[good] = spi_round_arr(di_min.ravel()[good])
    dj0[good] = spi_round_arr(dj_min.ravel()[good])
    di1[good] = spi_round_arr(di_max.ravel()[good])
    dj1[good] = spi_round_arr(dj_max.ravel()[good])
    # Empty AABB → early reject in _iter_dest_cells / Mojo (di1 < 0).
    bad = none_ok.ravel()
    di0[bad] = 0
    dj0[bad] = 0
    di1[bad] = -1
    dj1[bad] = -1
    return di0, dj0, di1, dj1


def _scatter_backend() -> str:
    """``mojo`` | ``numpy`` | ``scalar`` from ``AETHER_SPI_AVERAGE_BACKEND``."""
    raw = os.environ.get("AETHER_SPI_AVERAGE_BACKEND", "auto").strip().lower()
    if raw in {"mojo", "numpy", "scalar"}:
        return raw
    return "auto"


def source_dest_pairs(
    src: Grid,
    dst: Grid,
    *,
    celldim: int = 1,
    src_valid: Optional[np.ndarray] = None,
) -> List[Tuple[int, int]]:
    """Return ``(dst_flat, src_flat)`` scatter pairs (equal count weights)."""
    celldim = _validate_celldim(celldim)
    ny_s, nx_s = int(src.ny), int(src.nx)
    ny_d, nx_d = int(dst.ny), int(dst.nx)
    wrap = bool(dst.lon_periodic())

    wet: Optional[np.ndarray] = None
    if src_valid is not None:
        wet = np.asarray(src_valid, dtype=np.bool_).reshape(ny_s, nx_s)

    pairs: List[Tuple[int, int]] = []
    for js in range(ny_s):
        for is_ in range(nx_s):
            if wet is not None and not wet[js, is_]:
                continue
            sx, sy = _src_sample_xy(is_, js, celldim=celldim)
            lon, lat = src.xy_to_ll(sx, sy)
            di, dj = dst.ll_to_xy(lon, lat)
            box = _dest_aabb(di, dj, celldim=celldim)
            if box is None:
                continue
            di0, dj0, di1, dj1 = box
            cells = _iter_dest_cells(
                di0, dj0, di1, dj1, nx=nx_d, ny=ny_d, wrap=wrap
            )
            src_flat = js * nx_s + is_
            for ii, jj in cells:
                pairs.append((jj * nx_d + ii, src_flat))
    return pairs


def build_spi_average_coo(
    src: Grid,
    dst: Grid,
    *,
    celldim: int = 1,
    src_valid: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equal-count COO for one source grid (row-normalized)."""
    pairs = source_dest_pairs(src, dst, celldim=celldim, src_valid=src_valid)
    n_dst = int(dst.size)
    counts = np.zeros(n_dst, dtype=np.int64)
    for dst_flat, _ in pairs:
        counts[dst_flat] += 1

    rows: List[int] = []
    cols: List[int] = []
    wts: List[float] = []
    for dst_flat, src_flat in pairs:
        c = counts[dst_flat]
        if c <= 0:
            continue
        rows.append(dst_flat)
        cols.append(src_flat)
        wts.append(1.0 / float(c))

    return (
        np.asarray(rows, dtype=np.int64),
        np.asarray(cols, dtype=np.int64),
        np.asarray(wts, dtype=np.float64),
    )


def _zero_nodata_at(
    buffer: np.ndarray, idx: np.ndarray, nodata: float
) -> None:
    """Set nodata slots at ``idx`` to 0 before ``add.at``."""
    if idx.size == 0:
        return
    uniq = np.unique(idx)
    cur = buffer[uniq]
    if np.isnan(nodata):
        need = ~np.isfinite(cur)
    else:
        need = (~np.isfinite(cur)) | (cur == nodata)
    if np.any(need):
        buffer[uniq[need]] = 0.0


def _scatter_accumulate_numpy(
    buffer: np.ndarray,
    accum: np.ndarray,
    src: Grid,
    field: np.ndarray,
    dst: Grid,
    *,
    celldim: int,
    nodata: float,
    src_valid: Optional[np.ndarray],
) -> None:
    """Vectorized NumPy scatter (batch project + ``np.add.at`` / AABB paint)."""
    ny_s, nx_s = int(src.ny), int(src.nx)
    ny_d, nx_d = int(dst.ny), int(dst.nx)
    wrap = bool(dst.lon_periodic())
    fld = np.asarray(field, dtype=np.float64).reshape(ny_s, nx_s).ravel()
    n = int(fld.size)
    wet = _wet_u8(n, ny_s, nx_s, src_valid).astype(bool)
    use = wet & ~_nodata_mask(fld, nodata)

    if celldim == 1:
        di, dj = _project_centres(src, dst)
        di = np.asarray(di, dtype=np.float64).ravel()
        dj = np.asarray(dj, dtype=np.float64).ravel()
        ii = spi_round_arr(di)
        jj = spi_round_arr(dj)
        ok = (
            use
            & np.isfinite(di)
            & np.isfinite(dj)
            & (ii >= 0)
            & (ii < nx_d)
            & (jj >= 0)
            & (jj < ny_d)
        )
        if not np.any(ok):
            return
        idx = (jj[ok] * nx_d + ii[ok]).astype(np.int64)
        _zero_nodata_at(buffer, idx, nodata)
        np.add.at(buffer, idx, fld[ok])
        np.add.at(accum, idx, 1)
        return

    di0, dj0, di1, dj1 = _project_corner_aabb(src, dst)
    # Paint AABB per source (small nested loop; projection already batched).
    for k in np.flatnonzero(use):
        cells = _iter_dest_cells(
            int(di0[k]),
            int(dj0[k]),
            int(di1[k]),
            int(dj1[k]),
            nx=nx_d,
            ny=ny_d,
            wrap=wrap,
        )
        if not cells:
            continue
        vx = float(fld[k])
        for ii, jj in cells:
            dst_i = jj * nx_d + ii
            cur = float(buffer[dst_i])
            if _nodata_mask(np.asarray([cur]), nodata)[0]:
                buffer[dst_i] = 0.0
            buffer[dst_i] = float(buffer[dst_i]) + vx
            accum[dst_i] = int(accum[dst_i]) + 1


def _scatter_accumulate_mojo(
    buffer: np.ndarray,
    accum: np.ndarray,
    src: Grid,
    field: np.ndarray,
    dst: Grid,
    *,
    celldim: int,
    nodata: float,
    src_valid: Optional[np.ndarray],
) -> None:
    from aether import _mojo

    ny_s, nx_s = int(src.ny), int(src.nx)
    nx_d, ny_d = int(dst.nx), int(dst.ny)
    wrap = bool(dst.lon_periodic())
    fld = np.ascontiguousarray(
        np.asarray(field, dtype=np.float64).reshape(ny_s, nx_s).ravel().copy()
    )
    wet = _wet_u8(int(fld.size), ny_s, nx_s, src_valid).astype(bool)
    # Encode wet=0 as nodata so the Mojo kernel stays arity-friendly.
    fld[~wet] = nodata
    buf = buffer.reshape(-1)
    acc = accum.reshape(-1)
    if not (buf.flags["C_CONTIGUOUS"] and buf.flags["WRITEABLE"]):
        raise MethodError("SPI Mojo scatter needs contiguous writable buffer")
    if not (acc.flags["C_CONTIGUOUS"] and acc.flags["WRITEABLE"]):
        raise MethodError("SPI Mojo scatter needs contiguous writable accum")
    if buf.dtype != np.float64:
        raise MethodError("SPI Mojo scatter buffer must be float64")
    if acc.dtype != np.int32:
        raise MethodError("SPI Mojo scatter accum must be int32")

    if celldim == 1:
        di, dj = _project_centres(src, dst)
        _mojo.spi_scatter_celldim1(
            fld,
            np.ascontiguousarray(di, dtype=np.float64).ravel(),
            np.ascontiguousarray(dj, dtype=np.float64).ravel(),
            buf,
            acc,
            (nx_d, ny_d, float(nodata)),
        )
    else:
        di0, dj0, di1, dj1 = _project_corner_aabb(src, dst)
        boxes = np.column_stack([di0, dj0, di1, dj1]).astype(np.int64, copy=False)
        _mojo.spi_scatter_celldim2(
            fld,
            np.ascontiguousarray(boxes),
            buf,
            acc,
            (nx_d, ny_d, int(wrap), float(nodata)),
        )


def scatter_accumulate_scalar(
    buffer: np.ndarray,
    accum: np.ndarray,
    src: Grid,
    field: np.ndarray,
    dst: Grid,
    *,
    celldim: int = 1,
    nodata: float = np.nan,
    src_valid: Optional[np.ndarray] = None,
) -> None:
    """Pure-Python per-pixel scatter (reference / debug)."""
    celldim = _validate_celldim(celldim)
    ny_s, nx_s = int(src.ny), int(src.nx)
    ny_d, nx_d = int(dst.ny), int(dst.nx)
    wrap = bool(dst.lon_periodic())

    fld = np.asarray(field, dtype=np.float64).reshape(ny_s, nx_s)
    buf = buffer.reshape(ny_d, nx_d)
    acc = accum.reshape(ny_d, nx_d)

    wet: Optional[np.ndarray] = None
    if src_valid is not None:
        wet = np.asarray(src_valid, dtype=np.bool_).reshape(ny_s, nx_s)

    nodata_f = float(nodata)

    def _is_nodata(v: float) -> bool:
        if np.isnan(nodata_f):
            return not np.isfinite(v)
        return (not np.isfinite(v)) or v == nodata_f

    for js in range(ny_s):
        for is_ in range(nx_s):
            if wet is not None and not wet[js, is_]:
                continue
            vx = float(fld[js, is_])
            if _is_nodata(vx):
                continue
            sx, sy = _src_sample_xy(is_, js, celldim=celldim)
            lon, lat = src.xy_to_ll(sx, sy)
            di, dj = dst.ll_to_xy(lon, lat)
            box = _dest_aabb(di, dj, celldim=celldim)
            if box is None:
                continue
            di0, dj0, di1, dj1 = box
            for ii, jj in _iter_dest_cells(
                di0, dj0, di1, dj1, nx=nx_d, ny=ny_d, wrap=wrap
            ):
                cur = float(buf[jj, ii])
                if _is_nodata(cur):
                    buf[jj, ii] = 0.0
                buf[jj, ii] = float(buf[jj, ii]) + vx
                acc[jj, ii] = int(acc[jj, ii]) + 1


def scatter_accumulate(
    buffer: np.ndarray,
    accum: np.ndarray,
    src: Grid,
    field: np.ndarray,
    dst: Grid,
    *,
    celldim: int = 1,
    nodata: float = np.nan,
    src_valid: Optional[np.ndarray] = None,
) -> None:
    """In-place SPI AVERAGE scatter (``Final=False``)."""
    celldim = _validate_celldim(celldim)
    choice = _scatter_backend()
    if choice == "scalar":
        scatter_accumulate_scalar(
            buffer,
            accum,
            src,
            field,
            dst,
            celldim=celldim,
            nodata=nodata,
            src_valid=src_valid,
        )
        return
    if choice in {"mojo", "auto"}:
        try:
            from aether import _mojo

            if _mojo.available() and getattr(
                _mojo, "spi_scatter_celldim1", None
            ) is not None:
                _scatter_accumulate_mojo(
                    buffer,
                    accum,
                    src,
                    field,
                    dst,
                    celldim=celldim,
                    nodata=nodata,
                    src_valid=src_valid,
                )
                return
            if choice == "mojo":
                raise MethodError(
                    "AETHER_SPI_AVERAGE_BACKEND=mojo but Mojo scatter unavailable"
                )
        except MethodError:
            raise
        except Exception:
            if choice == "mojo":
                raise
    _scatter_accumulate_numpy(
        buffer,
        accum,
        src,
        field,
        dst,
        celldim=celldim,
        nodata=nodata,
        src_valid=src_valid,
    )


class SpiAverageAccumulator:
    """Multi-tile SPI GeoScan AVERAGE session (Accum + NOP finalize).

    Example::

        acc = SpiAverageAccumulator(dst, celldim=2)
        for g, field in tiles:
            acc.accumulate(g, field)
        out = acc.finalize()
    """

    def __init__(
        self,
        dst: Grid,
        *,
        celldim: int = 1,
        nodata: float = np.nan,
    ) -> None:
        self.dst = dst
        self.celldim = _validate_celldim(celldim)
        self.nodata = float(nodata)
        n = int(dst.size)
        self._buffer = np.full(n, self.nodata, dtype=np.float64)
        self._accum = np.zeros(n, dtype=np.int32)
        self._finalized = False

    @property
    def buffer(self) -> np.ndarray:
        """Pre-finalize sum buffer (``IR_BUFFER``), shape ``dst.shape``."""
        return self._buffer.reshape(self.dst.shape).copy()

    @property
    def accum(self) -> np.ndarray:
        """Donor counts (``IR_ACCUM``), shape ``dst.shape``."""
        return self._accum.reshape(self.dst.shape).copy()

    def accumulate(
        self,
        src: Union[Grid, np.ndarray],
        field: Optional[np.ndarray] = None,
        *,
        src_valid: Optional[np.ndarray] = None,
    ) -> "SpiAverageAccumulator":
        """Scatter one source tile into Buffer/Accum (``Final=False``)."""
        if self._finalized:
            raise MethodError("SpiAverageAccumulator already finalized")
        if field is None:
            raise MethodError("accumulate requires field array")
        if not isinstance(src, Grid):
            raise MethodError("accumulate src must be a Grid")
        scatter_accumulate(
            self._buffer,
            self._accum,
            src,
            field,
            self.dst,
            celldim=self.celldim,
            nodata=self.nodata,
            src_valid=src_valid,
        )
        return self

    def finalize(self) -> np.ndarray:
        """``IR_NOP``: ``Buffer / Accum``; uncovered stays ``nodata``."""
        out = np.full(int(self.dst.size), self.nodata, dtype=np.float64)
        hit = self._accum > 0
        out[hit] = self._buffer[hit] / self._accum[hit].astype(np.float64)
        self._finalized = True
        return out.reshape(self.dst.shape)
