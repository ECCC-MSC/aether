"""64-byte-aligned Arrow IPC packfile container (``.aetherpack``).

Layout::

    [64 B Header]  struct "<8sHHQQ36s"
                   magic="AETHPACK", version=1, flags=0,
                   footer_offset (u64), footer_len (u64), reserved[36]
    [Entry 0 @64B] Uncompressed Arrow IPC File (1-row RecordBatch of LargeList)
    [Entry 1 @64B] ...
    [Footer  @64B] Uncompressed Arrow IPC File table:
                   key, kind, offset, length, crc32, algo_family,
                   algo_epoch, n_src, n_dst, nnz, meta_json
"""

from __future__ import annotations

import json
import mmap
import os
import struct
import uuid
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Union

import numpy as np

from aether.errors import WeightError

if TYPE_CHECKING:
    from aether.grid import Grid
    from aether.weights import Weights

try:
    import pyarrow as pa
    import pyarrow.ipc as pa_ipc
except ImportError:  # pragma: no cover
    pa = None
    pa_ipc = None

PACK_MAGIC = b"AETHPACK"
PACK_VERSION = 1
HEADER_STRUCT = struct.Struct("<8sHHQQ36s")
HEADER_SIZE = 64
ALIGN = 64
_I32_MAX = 2**31 - 1


def _require_pyarrow() -> None:
    if pa is None or pa_ipc is None:
        raise ImportError("pyarrow is required for .aetherpack I/O")


def _pad_len(pos: int, align: int = ALIGN) -> int:
    rem = pos % align
    return 0 if rem == 0 else align - rem


def _write_padding(fh: BinaryIO, pos: int) -> int:
    pad = _pad_len(pos)
    if pad:
        fh.write(b"\x00" * pad)
    return pos + pad


def _ipc_bytes_from_arrays(
    arrays: dict[str, np.ndarray],
    entry_meta: dict[str, Any],
) -> bytes:
    """Serialize 1-D numpy arrays as a 1-row LargeList Arrow IPC File."""
    _require_pyarrow()
    fields = []
    cols = []
    for name, arr in arrays.items():
        np_arr = np.ascontiguousarray(arr)
        pa_vals = pa.array(np_arr, from_pandas=False)
        offsets = pa.array([0, len(pa_vals)], type=pa.int64())
        ll = pa.LargeListArray.from_arrays(offsets, pa_vals)
        fields.append(pa.field(name, ll.type, nullable=False))
        cols.append(ll)
    schema = pa.schema(
        fields,
        metadata={b"aether_entry": json.dumps(entry_meta, default=str).encode("utf-8")},
    )
    batch = pa.RecordBatch.from_arrays(cols, schema=schema)
    sink = pa.BufferOutputStream()
    with pa_ipc.new_file(sink, schema) as writer:
        writer.write_batch(batch)
    return sink.getvalue().to_pybytes()


def _extract_1d_zero_copy(
    batch: Any,
    col_name: str,
    mm: mmap.mmap,
    entry_offset: int,
    entry_base_addr: int,
    writable: bool,
) -> np.ndarray:
    """Return a contiguous 1-D NumPy view over ``mm`` (writable when supported)."""
    ll = batch.column(batch.schema.get_field_index(col_name))
    vals = ll.values
    n = len(vals)
    np_dtype = np.dtype(vals.type.to_pandas_dtype())
    if n == 0:
        return np.empty(0, dtype=np_dtype)
    if writable:
        # Arrow-backed numpy views are read-only; np.frombuffer on MAP_PRIVATE
        # mmap gives a zero-copy writable view so Mojo kernels skip copying.
        data_buf = vals.buffers()[1]
        if data_buf is not None:
            rel = int(data_buf.address) - int(entry_base_addr)
            if rel >= 0 and (rel + n * np_dtype.itemsize) <= (len(mm) - entry_offset):
                return np.frombuffer(
                    mm,
                    dtype=np_dtype,
                    count=n,
                    offset=entry_offset + rel,
                )
    return vals.to_numpy(zero_copy_only=True)


def _try_compact_nearest_col(weights: Weights) -> np.ndarray | None:
    """Return dense ``int32`` source index map (``-1`` = untouched) if eligible."""
    if str(weights.method).strip().lower() != "nearest":
        return None
    if weights.cosa is not None or weights.sina is not None:
        return None
    if int(weights.n_src) > _I32_MAX:
        return None
    indptr, indices, data = weights.csr_buffers(np.float64)
    if int(data.size) > int(weights.n_dst):
        return None
    counts = np.diff(indptr)
    if counts.size and int(counts.max()) > 1:
        return None
    if data.size and not bool(np.all(data == 1.0)):
        return None
    col = np.full(int(weights.n_dst), -1, dtype=np.int32)
    if data.size:
        col[counts == 1] = np.asarray(indices, dtype=np.int32)
    return col


@dataclass(frozen=True)
class PackEntry:
    """Footer index record for one entry inside a ``.aetherpack`` file."""

    key: str
    kind: str
    offset: int
    length: int
    crc32: int
    algo_family: str
    algo_epoch: int
    n_src: int
    n_dst: int
    nnz: int
    meta: dict[str, Any]


def _footer_schema():
    _require_pyarrow()
    return pa.schema(
        [
            ("key", pa.string()),
            ("kind", pa.string()),
            ("offset", pa.int64()),
            ("length", pa.int64()),
            ("crc32", pa.uint32()),
            ("algo_family", pa.string()),
            ("algo_epoch", pa.int32()),
            ("n_src", pa.int64()),
            ("n_dst", pa.int64()),
            ("nnz", pa.int64()),
            ("meta_json", pa.string()),
        ]
    )


class PackWriter:
    """Atomic writer for a 64-byte-aligned ``.aetherpack`` container."""

    def __init__(self, path: Union[str, Path]) -> None:
        _require_pyarrow()
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._tmp_path = self.path.parent / (f".{self.path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        self._fh: BinaryIO | None = open(self._tmp_path, "wb")  # noqa: SIM115
        self._fh.write(b"\x00" * HEADER_SIZE)
        self._pos = HEADER_SIZE
        self._entries: list[PackEntry] = []
        self._seen_keys: set[str] = set()
        self._closed = False

    def __enter__(self) -> PackWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            self.abort()
        else:
            self.close()

    def _append_blob(
        self,
        *,
        key: str,
        kind: str,
        arrays: dict[str, np.ndarray],
        algo_family: str,
        algo_epoch: int,
        n_src: int,
        n_dst: int,
        nnz: int,
        meta: dict[str, Any],
    ) -> PackEntry:
        if self._closed or self._fh is None:
            raise RuntimeError("PackWriter is already closed")
        if key in self._seen_keys:
            raise ValueError(f"duplicate key in packfile: {key!r}")
        blob = _ipc_bytes_from_arrays(arrays, meta)
        self._pos = _write_padding(self._fh, self._pos)
        offset = self._pos
        self._fh.write(blob)
        length = len(blob)
        self._pos += length
        crc = zlib.crc32(blob) & 0xFFFFFFFF
        entry = PackEntry(
            key=str(key),
            kind=str(kind),
            offset=int(offset),
            length=int(length),
            crc32=int(crc),
            algo_family=str(algo_family),
            algo_epoch=int(algo_epoch),
            n_src=int(n_src),
            n_dst=int(n_dst),
            nnz=int(nnz),
            meta=dict(meta),
        )
        self._entries.append(entry)
        self._seen_keys.add(key)
        return entry

    def add_weights(
        self,
        key: str,
        weights: Weights,
        *,
        algo_family: str = "stencil",
        algo_epoch: int = 1,
        compact_nearest: bool = True,
        meta: dict[str, Any] | None = None,
    ) -> PackEntry:
        """Append a ``Weights`` matrix as ``nearest_idx`` (if eligible) or ``csr``."""
        entry_meta: dict[str, Any] = dict(weights.meta)
        if meta:
            entry_meta.update(meta)
        entry_meta.update(
            {
                "method": str(weights.method),
                "n_src": int(weights.n_src),
                "n_dst": int(weights.n_dst),
                "algo_family": str(algo_family),
                "algo_epoch": int(algo_epoch),
                "has_uv_angles": weights.cosa is not None and weights.sina is not None,
            }
        )
        if compact_nearest:
            col = _try_compact_nearest_col(weights)
            if col is not None:
                entry_meta["kind"] = "nearest_idx"
                return self._append_blob(
                    key=key,
                    kind="nearest_idx",
                    arrays={"col": col},
                    algo_family=algo_family,
                    algo_epoch=algo_epoch,
                    n_src=int(weights.n_src),
                    n_dst=int(weights.n_dst),
                    nnz=int(np.count_nonzero(col >= 0)),
                    meta=entry_meta,
                )

        indptr, indices, data = weights.csr_buffers(np.float64)
        idx_dtype = np.int32 if int(weights.n_src) <= _I32_MAX else np.int64
        arrays: dict[str, np.ndarray] = {
            "indptr": np.ascontiguousarray(indptr, dtype=np.int64),
            "indices": np.ascontiguousarray(indices, dtype=idx_dtype),
            "weight": np.ascontiguousarray(data, dtype=np.float64),
        }
        if weights.cosa is not None and weights.sina is not None:
            arrays["cosa"] = np.ascontiguousarray(weights.cosa, dtype=np.float64)
            arrays["sina"] = np.ascontiguousarray(weights.sina, dtype=np.float64)
        entry_meta["kind"] = "csr"
        entry_meta["indices_dtype"] = str(idx_dtype.__name__)
        return self._append_blob(
            key=key,
            kind="csr",
            arrays=arrays,
            algo_family=algo_family,
            algo_epoch=algo_epoch,
            n_src=int(weights.n_src),
            n_dst=int(weights.n_dst),
            nnz=int(data.size),
            meta=entry_meta,
        )

    def add_grid(
        self,
        gid: str,
        grid: Grid,
        *,
        aliases: list[str] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> PackEntry:
        """Append a canonical ``Grid`` definition."""
        safe_attrs: dict[str, Any] = {}
        for k, v in (grid.attrs or {}).items():
            if isinstance(v, np.ndarray):
                safe_attrs[k] = v.tolist()
            elif isinstance(v, (np.integer,)):
                safe_attrs[k] = int(v)
            elif isinstance(v, (np.floating,)):
                safe_attrs[k] = float(v)
            elif isinstance(v, (np.bool_,)):
                safe_attrs[k] = bool(v)
            else:
                safe_attrs[k] = v
        entry_meta: dict[str, Any] = {
            "kind": "grid",
            "grtyp": str(grid.grtyp),
            "ny": int(grid.ny),
            "nx": int(grid.nx),
            "attrs": safe_attrs,
            "aliases": list(aliases or []),
        }
        if meta:
            entry_meta.update(meta)
        arrays: dict[str, np.ndarray] = {
            "lon": np.ascontiguousarray(grid.lon, dtype=np.float64).ravel(),
            "lat": np.ascontiguousarray(grid.lat, dtype=np.float64).ravel(),
        }
        if grid.x_axis is not None:
            arrays["x_axis"] = np.ascontiguousarray(grid.x_axis, dtype=np.float64).ravel()
        if grid.y_axis is not None:
            arrays["y_axis"] = np.ascontiguousarray(grid.y_axis, dtype=np.float64).ravel()
        return self._append_blob(
            key=gid,
            kind="grid",
            arrays=arrays,
            algo_family="grid",
            algo_epoch=1,
            n_src=int(grid.size),
            n_dst=int(grid.size),
            nnz=0,
            meta=entry_meta,
        )

    def add_u_panel(
        self,
        key: str,
        cache: Any,
        *,
        n_src: int,
        n_dst: int,
        algo_epoch: int = 1,
        meta: dict[str, Any] | None = None,
    ) -> PackEntry:
        """Append a Yin-Yang ``YyUvCache`` entry (panel flags + yin/yang CSR)."""
        mask_yin = np.asarray(cache.mask_yin, dtype=np.bool_).ravel()
        mask_yang = np.asarray(cache.mask_yang, dtype=np.bool_).ravel()
        yang_owned = np.asarray(cache.yang_owned, dtype=np.bool_).ravel()
        n_dst_i = int(n_dst)
        if mask_yin.size != n_dst_i or mask_yang.size != n_dst_i or yang_owned.size != n_dst_i:
            raise WeightError(
                f"u_panel mask size mismatch: expected {n_dst_i}",
                n_src=int(n_src),
                n_dst=n_dst_i,
            )
        flags = mask_yin.astype(np.uint8) | (mask_yang.astype(np.uint8) << 1) | (yang_owned.astype(np.uint8) << 2)
        arrays: dict[str, np.ndarray] = {"panel_flags": flags}
        entry_meta: dict[str, Any] = dict(meta or {})
        total_nnz = 0
        for label, rg in (("yin", cache.rg_yin), ("yang", cache.rg_yang)):
            if rg is None:
                entry_meta[f"has_{label}"] = False
                entry_meta[f"n_src_{label}"] = 0
                entry_meta[f"n_dst_{label}"] = 0
                arrays[f"{label}_indptr"] = np.zeros(1, dtype=np.int64)
                arrays[f"{label}_indices"] = np.empty(0, dtype=np.int32)
                arrays[f"{label}_weight"] = np.empty(0, dtype=np.float64)
                continue
            w = rg.weights
            indptr, indices, data = w.csr_buffers(np.float64)
            idx_dt = np.int32 if int(w.n_src) <= _I32_MAX else np.int64
            entry_meta[f"has_{label}"] = True
            entry_meta[f"n_src_{label}"] = int(w.n_src)
            entry_meta[f"n_dst_{label}"] = int(w.n_dst)
            arrays[f"{label}_indptr"] = np.ascontiguousarray(indptr, dtype=np.int64)
            arrays[f"{label}_indices"] = np.ascontiguousarray(indices, dtype=idx_dt)
            arrays[f"{label}_weight"] = np.ascontiguousarray(data, dtype=np.float64)
            total_nnz += int(data.size)

        entry_meta.update(
            {
                "kind": "u_panel",
                "method": str(cache.method),
                "yin_ny": int(cache.yin_ny),
                "n_src": int(n_src),
                "n_dst": n_dst_i,
                "algo_family": "u_panel",
                "algo_epoch": int(algo_epoch),
                "has_uv_angles": False,
            }
        )
        return self._append_blob(
            key=key,
            kind="u_panel",
            arrays=arrays,
            algo_family="u_panel",
            algo_epoch=int(algo_epoch),
            n_src=int(n_src),
            n_dst=n_dst_i,
            nnz=total_nnz,
            meta=entry_meta,
        )

    def close(self) -> Path:
        if self._closed or self._fh is None:
            return self.path
        try:
            self._pos = _write_padding(self._fh, self._pos)
            footer_offset = self._pos
            schema = _footer_schema()
            batch = pa.RecordBatch.from_pydict(
                {
                    "key": [e.key for e in self._entries],
                    "kind": [e.kind for e in self._entries],
                    "offset": [e.offset for e in self._entries],
                    "length": [e.length for e in self._entries],
                    "crc32": [e.crc32 for e in self._entries],
                    "algo_family": [e.algo_family for e in self._entries],
                    "algo_epoch": [e.algo_epoch for e in self._entries],
                    "n_src": [e.n_src for e in self._entries],
                    "n_dst": [e.n_dst for e in self._entries],
                    "nnz": [e.nnz for e in self._entries],
                    "meta_json": [json.dumps(e.meta, default=str) for e in self._entries],
                },
                schema=schema,
            )
            sink = pa.BufferOutputStream()
            with pa_ipc.new_file(sink, schema) as writer:
                writer.write_batch(batch)
            footer_bytes = sink.getvalue().to_pybytes()
            self._fh.write(footer_bytes)
            footer_len = len(footer_bytes)

            self._fh.seek(0)
            header = HEADER_STRUCT.pack(
                PACK_MAGIC,
                PACK_VERSION,
                0,
                footer_offset,
                footer_len,
                b"\x00" * 36,
            )
            self._fh.write(header)
            self._fh.flush()
            self._fh.close()
            self._fh = None
            os.replace(self._tmp_path, self.path)
            self._closed = True
            return self.path
        except Exception:
            self.abort()
            raise

    def abort(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except OSError:
                pass
            self._fh = None
        if self._tmp_path.exists():
            self._tmp_path.unlink(missing_ok=True)
        self._closed = True

    @property
    def entries(self) -> tuple[PackEntry, ...]:
        return tuple(self._entries)


class PackReader:
    """Zero-copy ``mmap`` reader for a ``.aetherpack`` container."""

    def __init__(self, path: Union[str, Path]) -> None:
        _require_pyarrow()
        self.path = Path(path)
        self._fd = os.open(self.path, os.O_RDONLY)
        self._writable = False
        self._mm: mmap.mmap | None = None
        try:
            try:
                self._mm = mmap.mmap(self._fd, 0, access=mmap.ACCESS_COPY)
                self._writable = True
            except (OSError, ValueError):
                self._mm = mmap.mmap(self._fd, 0, access=mmap.ACCESS_READ)
                self._writable = False
            self.entries = self._read_footer()
        except Exception:
            self.close()
            raise

    def _read_footer(self) -> dict[str, PackEntry]:
        assert self._mm is not None
        size = len(self._mm)
        if size < HEADER_SIZE:
            raise WeightError(f"truncated .aetherpack header: {self.path}", path=str(self.path))
        magic, version, _flags, footer_offset, footer_len, _res = HEADER_STRUCT.unpack_from(self._mm, 0)
        if magic != PACK_MAGIC:
            raise WeightError(f"invalid .aetherpack magic in {self.path}", path=str(self.path))
        if version != PACK_VERSION:
            raise WeightError(
                f"unsupported .aetherpack version {version} in {self.path}",
                path=str(self.path),
            )
        if footer_offset + footer_len > size:
            raise WeightError(f"corrupt .aetherpack footer bounds in {self.path}", path=str(self.path))
        mv = memoryview(self._mm)[footer_offset : footer_offset + footer_len]
        buf = pa.py_buffer(mv)
        reader = pa_ipc.open_file(buf)
        table = reader.read_all()
        del reader, buf, mv
        cols = table.to_pydict()
        out: dict[str, PackEntry] = {}
        for i in range(len(cols["key"])):
            meta = json.loads(cols["meta_json"][i]) if cols["meta_json"][i] else {}
            entry = PackEntry(
                key=str(cols["key"][i]),
                kind=str(cols["kind"][i]),
                offset=int(cols["offset"][i]),
                length=int(cols["length"][i]),
                crc32=int(cols["crc32"][i]),
                algo_family=str(cols["algo_family"][i]),
                algo_epoch=int(cols["algo_epoch"][i]),
                n_src=int(cols["n_src"][i]),
                n_dst=int(cols["n_dst"][i]),
                nnz=int(cols["nnz"][i]),
                meta=meta,
            )
            out[entry.key] = entry
        return out

    def _open_entry_batch(
        self,
        entry: PackEntry,
        *,
        verify_crc: bool = False,
    ) -> tuple[Any, dict[str, Any], int]:
        if self._mm is None:
            raise RuntimeError(f"PackReader is closed: {self.path}")
        if entry.offset + entry.length > len(self._mm):
            raise WeightError(f"entry {entry.key!r} exceeds packfile size", path=str(self.path))
        mv = memoryview(self._mm)[entry.offset : entry.offset + entry.length]
        if verify_crc:
            crc = zlib.crc32(mv) & 0xFFFFFFFF
            if crc != entry.crc32:
                raise WeightError(
                    f"CRC mismatch for entry {entry.key!r} in {self.path}",
                    path=str(self.path),
                )
        buf = pa.py_buffer(mv)
        base_addr = int(buf.address)
        reader = pa_ipc.open_file(buf)
        batch = reader.get_batch(0)
        raw_meta = batch.schema.metadata or {}
        meta = (
            json.loads(raw_meta[b"aether_entry"].decode("utf-8")) if b"aether_entry" in raw_meta else dict(entry.meta)
        )
        return batch, meta, base_addr

    def read_weights(self, key: str, *, verify_crc: bool = False) -> Weights:
        from aether.weights import Weights

        if key not in self.entries:
            raise KeyError(f"weight key {key!r} not in {self.path}")
        entry = self.entries[key]
        if entry.kind not in ("csr", "nearest_idx"):
            raise WeightError(
                f"entry {key!r} has kind={entry.kind!r}, expected csr|nearest_idx",
                path=str(self.path),
            )
        batch, meta, base_addr = self._open_entry_batch(entry, verify_crc=verify_crc)
        assert self._mm is not None
        method = str(meta.get("method", "linear"))
        if entry.kind == "nearest_idx":
            col = _extract_1d_zero_copy(batch, "col", self._mm, entry.offset, base_addr, self._writable)
            return Weights.from_nearest_idx_array(
                col,
                n_src=entry.n_src,
                method=method,
                meta=meta,
                keep_mmap_ref=self,
            )

        indptr = _extract_1d_zero_copy(batch, "indptr", self._mm, entry.offset, base_addr, self._writable)
        indices = _extract_1d_zero_copy(batch, "indices", self._mm, entry.offset, base_addr, self._writable)
        data = _extract_1d_zero_copy(batch, "weight", self._mm, entry.offset, base_addr, self._writable)
        names = set(batch.schema.names)
        cosa = (
            _extract_1d_zero_copy(batch, "cosa", self._mm, entry.offset, base_addr, self._writable)
            if "cosa" in names
            else None
        )
        sina = (
            _extract_1d_zero_copy(batch, "sina", self._mm, entry.offset, base_addr, self._writable)
            if "sina" in names
            else None
        )
        return Weights.from_csr(
            indptr,
            indices,
            data,
            n_src=entry.n_src,
            n_dst=entry.n_dst,
            method=method,
            meta=meta,
            cosa=cosa,
            sina=sina,
            keep_mmap_ref=self,
        )

    def read_grid(self, gid: str, *, verify_crc: bool = False) -> Grid:
        from aether.grid import Grid

        if gid not in self.entries:
            raise KeyError(f"grid id {gid!r} not in {self.path}")
        entry = self.entries[gid]
        if entry.kind != "grid":
            raise WeightError(
                f"entry {gid!r} has kind={entry.kind!r}, expected 'grid'",
                path=str(self.path),
            )
        batch, meta, base_addr = self._open_entry_batch(entry, verify_crc=verify_crc)
        assert self._mm is not None
        ny = int(meta["ny"])
        nx = int(meta["nx"])
        lon = _extract_1d_zero_copy(batch, "lon", self._mm, entry.offset, base_addr, self._writable).reshape(ny, nx)
        lat = _extract_1d_zero_copy(batch, "lat", self._mm, entry.offset, base_addr, self._writable).reshape(ny, nx)
        names = set(batch.schema.names)
        x_axis = (
            _extract_1d_zero_copy(batch, "x_axis", self._mm, entry.offset, base_addr, self._writable)
            if "x_axis" in names
            else None
        )
        y_axis = (
            _extract_1d_zero_copy(batch, "y_axis", self._mm, entry.offset, base_addr, self._writable)
            if "y_axis" in names
            else None
        )
        return Grid(
            lon=lon,
            lat=lat,
            grtyp=str(meta.get("grtyp", "L")),
            attrs=dict(meta.get("attrs") or {}),
            x_axis=x_axis,
            y_axis=y_axis,
        )

    def read_u_panel(
        self,
        key: str,
        src_grid: Grid,
        dst_grid: Grid,
        *,
        verify_crc: bool = False,
    ) -> Any:
        """Hydrate a ``YyUvCache`` zero-copy from a ``u_panel`` entry."""
        from aether.grid import Grid
        from aether.grids.u import y_panel_from_u
        from aether.regridder import Regridder
        from aether.uv import YyUvCache
        from aether.weights import Weights

        if key not in self.entries:
            raise KeyError(f"u_panel key {key!r} not in {self.path}")
        entry = self.entries[key]
        if entry.kind != "u_panel":
            raise WeightError(
                f"entry {key!r} has kind={entry.kind!r}, expected 'u_panel'",
                path=str(self.path),
            )
        batch, meta, base_addr = self._open_entry_batch(entry, verify_crc=verify_crc)
        assert self._mm is not None
        method = str(meta.get("method", "linear"))
        yin_ny = int(meta["yin_ny"])
        yin_pole = src_grid.attrs.get("yin_pole")
        yang_pole = src_grid.attrs.get("yang_pole")
        yin = y_panel_from_u(
            src_grid.lon[:yin_ny, :],
            src_grid.lat[:yin_ny, :],
            src_grid.attrs,
            yin_pole,
        )
        yang = y_panel_from_u(
            src_grid.lon[yin_ny:, :],
            src_grid.lat[yin_ny:, :],
            src_grid.attrs,
            yang_pole,
        )
        flags = _extract_1d_zero_copy(batch, "panel_flags", self._mm, entry.offset, base_addr, self._writable)
        dst_shape = dst_grid.shape
        mask_yin = ((flags & 1) != 0).reshape(dst_shape)
        mask_yang = ((flags & 2) != 0).reshape(dst_shape)
        yang_owned = ((flags & 4) != 0).reshape(dst_shape)

        def _build_rg(label: str, panel: Grid, mask: np.ndarray):
            if not bool(meta.get(f"has_{label}", False)) or not np.any(mask):
                return None
            indptr = _extract_1d_zero_copy(batch, f"{label}_indptr", self._mm, entry.offset, base_addr, self._writable)
            indices = _extract_1d_zero_copy(
                batch, f"{label}_indices", self._mm, entry.offset, base_addr, self._writable
            )
            data = _extract_1d_zero_copy(batch, f"{label}_weight", self._mm, entry.offset, base_addr, self._writable)
            w = Weights.from_csr(
                indptr,
                indices,
                data,
                n_src=int(meta[f"n_src_{label}"]),
                n_dst=int(meta[f"n_dst_{label}"]),
                method=method,
                meta=dict(meta),
                keep_mmap_ref=self,
            )
            sub_lon = np.asarray(dst_grid.lon[mask], dtype=np.float64).reshape(1, -1)
            sub_lat = np.asarray(dst_grid.lat[mask], dtype=np.float64).reshape(1, -1)
            sub_dst = Grid(sub_lon, sub_lat, grtyp="Y", attrs={"subset": True})
            return Regridder(
                panel,
                sub_dst,
                method=method,
                weights=w,
                extrap="undef",
                weights_db=False,
            )

        cache = YyUvCache()
        cache.method = method
        cache.yin = yin
        cache.yang = yang
        cache.mask_yin = mask_yin
        cache.mask_yang = mask_yang
        cache.rg_yin = _build_rg("yin", yin, mask_yin)
        cache.rg_yang = _build_rg("yang", yang, mask_yang)
        cache.yin_ny = yin_ny
        cache.yang_owned = yang_owned
        return cache

    def close(self) -> None:
        if self._mm is not None:
            try:
                self._mm.close()
            except BufferError:
                pass
            self._mm = None
        if self._fd >= 0:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = -1

    def __enter__(self) -> PackReader:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
