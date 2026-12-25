"""Parquet weight I/O and COO weight container."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Union

import numpy as np

from aether.errors import WeightError

if TYPE_CHECKING:
    from aether.grid import Grid

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:  # pragma: no cover
    pa = None
    pq = None


def _strict_enabled() -> bool:
    return os.environ.get("AETHER_STRICT", "").strip() == "1"


def _reuse_trust_legacy() -> bool:
    return os.environ.get("AETHER_REUSE_TRUST_LEGACY", "").strip() == "1"


def _json_roundtrip(obj: Any) -> Any:
    return json.loads(json.dumps(obj, default=str))


def _fp_values_match(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb):
            return True
        return math.isclose(fa, fb, rel_tol=0.0, abs_tol=1e-7)
    return a == b


def _fingerprints_match(stored: dict[str, Any], current: dict[str, Any]) -> bool:
    stored_rt = _json_roundtrip(stored)
    current_rt = _json_roundtrip(current)
    if not isinstance(stored_rt, dict) or not isinstance(current_rt, dict):
        return False
    for key, sval in stored_rt.items():
        if key not in current_rt:
            continue
        if not _fp_values_match(sval, current_rt[key]):
            return False
    return True


@dataclass
class Weights:
    """Sparse COO remapping weights: out[row] += weight * in[col].

    ``meta["approx"]`` may be ``"bilinear_proxy"`` or ``"nearest_proxy"`` when the
    named method is not yet a true geometry builder (remaining AGG/GEOM proxies).
    Rectilinear ``conservative`` / ``normalized_conservative`` are real builders
    and do not set ``approx``.

    Optional ``cosa`` / ``sina`` are **per destination cell** (length ``n_dst``),
    used by weightindex UV rotation after SpMV — not per COO nnz.
    """

    row: np.ndarray
    col: np.ndarray
    weight: np.ndarray
    n_src: int
    n_dst: int
    method: str = "linear"
    meta: dict[str, Any] = field(default_factory=dict)
    cosa: np.ndarray | None = None
    sina: np.ndarray | None = None
    _csr: Any = field(default=None, init=False, repr=False, compare=False)
    _csr32: Any = field(default=None, init=False, repr=False, compare=False)
    _touched: Any = field(default=None, init=False, repr=False, compare=False)
    _csr_bufs: Any = field(default=None, init=False, repr=False, compare=False)
    _csr_bufs32: Any = field(default=None, init=False, repr=False, compare=False)
    _csr_only: bool = field(default=False, init=False, repr=False, compare=False)
    _keepalive: Any = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.row = np.asarray(self.row, dtype=np.int64)
        self.col = np.asarray(self.col, dtype=np.int64)
        self.weight = np.asarray(self.weight, dtype=np.float64)
        self._csr = None
        self._csr32 = None
        self._touched = None
        self._csr_bufs = None
        self._csr_bufs32 = None
        self._csr_only = False
        self._keepalive = None
        n = self.row.size
        if self.col.size != n or self.weight.size != n:
            raise WeightError(
                "row/col/weight length mismatch",
                n_src=self.n_src,
                n_dst=self.n_dst,
            )
        if (self.cosa is None) ^ (self.sina is None):
            raise WeightError(
                "cosa and sina must both be set or both None",
                n_src=self.n_src,
                n_dst=self.n_dst,
            )
        if self.cosa is not None:
            self.cosa = np.asarray(self.cosa, dtype=np.float64).reshape(-1)
            self.sina = np.asarray(self.sina, dtype=np.float64).reshape(-1)
            if self.cosa.size != self.n_dst or self.sina.size != self.n_dst:
                raise WeightError(
                    "cosa/sina length must match n_dst",
                    n_src=self.n_src,
                    n_dst=self.n_dst,
                )
        if _strict_enabled() and n:
            if np.any(self.row < 0) or np.any(self.row >= self.n_dst):
                raise WeightError(
                    "row indices out of bounds for n_dst",
                    n_src=self.n_src,
                    n_dst=self.n_dst,
                )
            if np.any(self.col < 0) or np.any(self.col >= self.n_src):
                raise WeightError(
                    "col indices out of bounds for n_src",
                    n_src=self.n_src,
                    n_dst=self.n_dst,
                )
            if not bool(np.isfinite(self.weight).all()):
                raise WeightError(
                    "non-finite weight values",
                    n_src=self.n_src,
                    n_dst=self.n_dst,
                )
            if self.cosa is not None:
                if not bool(np.isfinite(self.cosa).all()) or not bool(np.isfinite(self.sina).all()):
                    raise WeightError(
                        "non-finite cosa/sina values",
                        n_src=self.n_src,
                        n_dst=self.n_dst,
                    )

    def _ensure_coo(self) -> None:
        """Materialize COO row/col/weight lazily when loaded via ``from_csr``."""
        if not self._csr_only:
            return
        coo = self.csr(np.float64).tocoo(copy=False)
        self.row = np.asarray(coo.row, dtype=np.int64)
        self.col = np.asarray(coo.col, dtype=np.int64)
        self.weight = np.asarray(coo.data, dtype=np.float64)
        self._csr_only = False

    def with_uv_angles(self, cosa: np.ndarray, sina: np.ndarray) -> Weights:
        """Return a copy with per-destination UV rotation angles attached."""
        if self._csr_only and self._csr_bufs is not None:
            indptr, indices, data = self._csr_bufs
            return Weights.from_csr(
                indptr,
                indices,
                data,
                n_src=self.n_src,
                n_dst=self.n_dst,
                method=self.method,
                meta=dict(self.meta),
                cosa=cosa,
                sina=sina,
                keep_mmap_ref=self._keepalive,
            )
        return Weights(
            row=self.row,
            col=self.col,
            weight=self.weight,
            n_src=self.n_src,
            n_dst=self.n_dst,
            method=self.method,
            meta=dict(self.meta),
            cosa=cosa,
            sina=sina,
        )

    def with_src_mask(self, valid: np.ndarray) -> Weights:
        """Drop dry source donors and renorm remaining weights per dest row.

        ``valid`` is wet=True (length ``n_src`` or broadcastable). Rows that lose
        all mass are omitted (destination stays untouched → extrap fill).
        """
        self._ensure_coo()
        wet = np.asarray(valid, dtype=np.bool_).reshape(-1)
        if wet.size != self.n_src:
            raise WeightError(
                "src_mask length must match n_src",
                n_src=self.n_src,
                n_dst=self.n_dst,
            )
        if self.row.size == 0:
            meta = dict(self.meta)
            meta["src_mask"] = True
            return Weights(
                row=self.row,
                col=self.col,
                weight=self.weight,
                n_src=self.n_src,
                n_dst=self.n_dst,
                method=self.method,
                meta=meta,
                cosa=self.cosa,
                sina=self.sina,
            )
        keep = wet[self.col]
        if not bool(np.any(keep)):
            meta = dict(self.meta)
            meta["src_mask"] = True
            return Weights(
                row=np.empty(0, dtype=np.int64),
                col=np.empty(0, dtype=np.int64),
                weight=np.empty(0, dtype=np.float64),
                n_src=self.n_src,
                n_dst=self.n_dst,
                method=self.method,
                meta=meta,
                cosa=self.cosa,
                sina=self.sina,
            )
        row = self.row[keep]
        col = self.col[keep]
        weight = self.weight[keep].astype(np.float64, copy=True)
        # Renorm per destination row
        sums = np.bincount(row, weights=weight, minlength=self.n_dst)
        row_sum = sums[row]
        positive = row_sum > 0.0
        row = row[positive]
        col = col[positive]
        weight = weight[positive] / row_sum[positive]
        meta = dict(self.meta)
        meta["src_mask"] = True
        return Weights(
            row=row,
            col=col,
            weight=weight,
            n_src=self.n_src,
            n_dst=self.n_dst,
            method=self.method,
            meta=meta,
            cosa=self.cosa,
            sina=self.sina,
        )

    @property
    def nnz(self) -> int:
        if self._csr_only and self._csr_bufs is not None:
            return int(self._csr_bufs[2].size)
        return int(self.row.size)

    def csr(self, dtype=np.float64):
        """Cached SciPy CSR matrix ``(n_dst, n_src)`` for repeated apply.

        ``dtype`` may be ``float64`` (default) or ``float32``. Apply SpMV always
        uses float64 CSR (#44); float32 is retained for callers that still warm
        or inspect a demoted buffer.
        """
        dt = np.dtype(dtype)
        if dt == np.float32:
            if self._csr32 is not None:
                return self._csr32
            base = self.csr(np.float64)
            self._csr32 = base.astype(np.float32)
            return self._csr32
        if dt != np.float64:
            raise WeightError(
                f"csr dtype must be float32 or float64; got {dt}",
                n_src=self.n_src,
                n_dst=self.n_dst,
            )
        if self._csr is not None:
            return self._csr
        if self._csr_only and self._csr_bufs is not None:
            from scipy.sparse import csr_matrix

            indptr, indices, data = self._csr_bufs
            self._csr = csr_matrix(
                (data, indices, indptr),
                shape=(self.n_dst, self.n_src),
                copy=False,
            )
            self._csr.has_canonical_format = True
            return self._csr
        from scipy.sparse import coo_matrix

        if self.row.size == 0:
            self._csr = coo_matrix((self.n_dst, self.n_src), dtype=np.float64).tocsr()
        else:
            self._csr = coo_matrix(
                (self.weight, (self.row, self.col)),
                shape=(self.n_dst, self.n_src),
            ).tocsr()
        return self._csr

    def csr_buffers(self, dtype=np.float64):
        """Cached ``(indptr, indices, data)`` for Mojo CSR SpMV.

        COO-built weights yield ``(int64, int64, apply-dtype)``. Weights loaded
        via :meth:`from_csr` preserve prebuilt ``indices`` dtype (``int32`` or
        ``int64``) to keep mmap buffers zero-copy.
        """
        dt = np.dtype(dtype)
        if dt == np.float32:
            if self._csr_bufs32 is not None:
                return self._csr_bufs32
            mat = self.csr(np.float32)
            bufs = (
                np.ascontiguousarray(mat.indptr, dtype=np.int64),
                np.ascontiguousarray(mat.indices, dtype=np.int64),
                np.ascontiguousarray(mat.data, dtype=np.float32),
            )
            self._csr_bufs32 = bufs
            return bufs
        if dt != np.float64:
            raise WeightError(
                f"csr_buffers dtype must be float32 or float64; got {dt}",
                n_src=self.n_src,
                n_dst=self.n_dst,
            )
        if self._csr_bufs is not None:
            return self._csr_bufs
        mat = self.csr(np.float64)
        bufs = (
            np.ascontiguousarray(mat.indptr, dtype=np.int64),
            np.ascontiguousarray(mat.indices, dtype=np.int64),
            np.ascontiguousarray(mat.data, dtype=np.float64),
        )
        self._csr_bufs = bufs
        return bufs

    def assert_matches(
        self,
        src: Grid,
        dst: Grid,
        method: str | None = None,
        *,
        geometry: bool = True,
    ) -> None:
        """Refuse reuse when Parquet geometry / sizes do not match ``src``/``dst``.

        Always-on for ``reuse_weights`` (not gated by ``AETHER_STRICT``).
        Set ``AETHER_REUSE_TRUST_LEGACY=1`` to skip missing ``meta['src'/'dst']``
        (still checks ``n_src`` / ``n_dst``). ``geometry=False`` skips fingerprint
        compare (earthkit MIR parquets).
        """
        if int(self.n_src) != int(src.size) or int(self.n_dst) != int(dst.size):
            raise WeightError(
                "weight geometry mismatch: n_src/n_dst do not match src/dst size",
                n_src=self.n_src,
                n_dst=self.n_dst,
                path=f"src.size={src.size} dst.size={dst.size}",
            )
        if method is not None:
            from aether.methods import normalize_method

            want = normalize_method(method).value
            have = normalize_method(self.method).value
            if want != have:
                raise WeightError(
                    "weight geometry mismatch: method does not match parquet",
                    method=f"parquet={have!r} requested={want!r}",
                    n_src=self.n_src,
                    n_dst=self.n_dst,
                )
        if not geometry:
            return
        src_fp = self.meta.get("src")
        dst_fp = self.meta.get("dst")
        if not isinstance(src_fp, dict) or not isinstance(dst_fp, dict):
            if _reuse_trust_legacy():
                return
            raise WeightError(
                "parquet missing src/dst fingerprint; rebuild weights",
                n_src=self.n_src,
                n_dst=self.n_dst,
            )
        cur_src = src.fingerprint()
        cur_dst = dst.fingerprint()
        if not _fingerprints_match(src_fp, cur_src) or not _fingerprints_match(dst_fp, cur_dst):
            raise WeightError(
                "weight geometry mismatch: parquet fingerprint does not match "
                f"src/dst (stored src={src_fp!r} dst={dst_fp!r}; "
                f"current src={cur_src!r} dst={cur_dst!r})",
                n_src=self.n_src,
                n_dst=self.n_dst,
            )

    def touched(self) -> np.ndarray:
        """Cached bool mask of destination indices that receive any weight."""
        if self._touched is not None:
            return self._touched
        if self._csr_only and self._csr_bufs is not None:
            indptr = self._csr_bufs[0]
            mask = np.asarray(indptr[1:] > indptr[:-1], dtype=np.bool_)
            self._touched = mask
            return mask
        mask = np.zeros(self.n_dst, dtype=np.bool_)
        if self.row.size:
            mask[self.row] = True
        self._touched = mask
        return mask

    @classmethod
    def from_csr(
        cls,
        indptr: np.ndarray,
        indices: np.ndarray,
        data: np.ndarray,
        *,
        n_src: int,
        n_dst: int,
        method: str = "linear",
        meta: dict[str, Any] | None = None,
        cosa: np.ndarray | None = None,
        sina: np.ndarray | None = None,
        keep_mmap_ref: Any = None,
    ) -> Weights:
        """Construct a CSR-backed ``Weights`` without materializing COO arrays.

        Preserves ``indices`` as ``int32`` or ``int64`` and keeps ``keep_mmap_ref``
        alive so zero-copy mmap views remain valid for the lifetime of this object.
        """
        indptr_a = np.asarray(indptr)
        indices_a = np.asarray(indices)
        data_a = np.asarray(data)
        if indptr_a.dtype != np.int64 or not indptr_a.flags["C_CONTIGUOUS"]:
            indptr_a = np.ascontiguousarray(indptr_a, dtype=np.int64)
        if indices_a.dtype not in (np.int32, np.int64) or not indices_a.flags["C_CONTIGUOUS"]:
            indices_a = np.ascontiguousarray(indices_a, dtype=np.int32 if int(n_src) < 2**31 else np.int64)
        if data_a.dtype != np.float64 or not data_a.flags["C_CONTIGUOUS"]:
            data_a = np.ascontiguousarray(data_a, dtype=np.float64)
        n_dst_i = int(n_dst)
        n_src_i = int(n_src)
        if indptr_a.ndim != 1 or int(indptr_a.size) != n_dst_i + 1:
            raise WeightError(
                f"CSR indptr length {indptr_a.size} != n_dst + 1 ({n_dst_i + 1})",
                n_src=n_src_i,
                n_dst=n_dst_i,
            )
        if indices_a.ndim != 1 or data_a.ndim != 1 or int(indices_a.size) != int(data_a.size):
            raise WeightError(
                "CSR indices/data length mismatch",
                n_src=n_src_i,
                n_dst=n_dst_i,
            )
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        obj = cls(
            row=empty_i,
            col=empty_i,
            weight=empty_f,
            n_src=n_src_i,
            n_dst=n_dst_i,
            method=str(method),
            meta=dict(meta or {}),
            cosa=cosa,
            sina=sina,
        )
        obj._csr_only = True
        obj._csr_bufs = (indptr_a, indices_a, data_a)
        obj._keepalive = keep_mmap_ref
        return obj

    @classmethod
    def from_nearest_idx_array(
        cls,
        col: np.ndarray,
        *,
        n_src: int,
        method: str = "nearest",
        meta: dict[str, Any] | None = None,
        keep_mmap_ref: Any = None,
    ) -> Weights:
        """Build CSR-backed nearest weights from dense ``col[n_dst]`` (``-1`` = untouched)."""
        col_a = np.asarray(col).reshape(-1)
        n_dst_i = int(col_a.size)
        n_src_i = int(n_src)
        valid = col_a >= 0
        indptr = np.empty(n_dst_i + 1, dtype=np.int64)
        indptr[0] = 0
        np.cumsum(valid, out=indptr[1:], dtype=np.int64)
        indices = col_a[valid]
        if indices.dtype not in (np.int32, np.int64):
            indices = indices.astype(np.int32 if n_src_i < 2**31 else np.int64, copy=False)
        else:
            indices = np.ascontiguousarray(indices)
        data = np.ones(int(indices.size), dtype=np.float64)
        return cls.from_csr(
            indptr,
            indices,
            data,
            n_src=n_src_i,
            n_dst=n_dst_i,
            method=method,
            meta=meta,
            keep_mmap_ref=keep_mmap_ref,
        )

    def to_parquet(self, path: Union[str, Path]) -> Path:
        self._ensure_coo()
        if pq is None or pa is None:
            raise ImportError("pyarrow is required for weight Parquet I/O")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, Any] = {
            "row": self.row,
            "col": self.col,
            "weight": self.weight,
        }
        if self.cosa is not None:
            arrays["cosa"] = self.cosa
        if self.sina is not None:
            arrays["sina"] = self.sina
        table = pa.Table.from_pydict(arrays)
        meta = {
            "aether_version": self.meta.get("aether_version", "0.1.0"),
            "method": self.method,
            "n_src": self.n_src,
            "n_dst": self.n_dst,
            **{k: v for k, v in self.meta.items() if k not in {"aether_version"}},
        }
        # Parquet schema metadata must be bytes
        schema_meta = {b"aether": json.dumps(meta, default=str).encode("utf-8")}
        table = table.replace_schema_metadata(schema_meta)
        pq.write_table(table, path)
        # Sidecar for human inspection
        side = path.with_suffix(path.suffix + ".meta.json")
        side.write_text(json.dumps(meta, indent=2, default=str))
        return path

    @classmethod
    def from_nearest_src_idx(
        cls,
        src_idx: np.ndarray,
        *,
        n_src: int,
        method: str = "nearest",
        meta: dict[str, Any] | None = None,
    ) -> Weights:
        """Build nearest weights from a dense flat source-index map (``col[n_dst]``).

        Locks remapping to an external nearest map (e.g. cached xESMF
        ``nearest_s2d`` columns) via ``Regridder(..., weights=...)``.
        """
        raw = np.asarray(src_idx)
        flat_f = np.asarray(raw, dtype=np.float64).reshape(-1)
        if flat_f.size and not np.isfinite(flat_f).all():
            raise WeightError(
                "from_nearest_src_idx requires finite source indices",
                n_src=int(n_src),
                n_dst=int(flat_f.size),
            )
        col = np.asarray(raw, dtype=np.int64).reshape(-1)
        n_dst = int(col.size)
        n_src_i = int(n_src)
        if n_src_i < 1:
            raise WeightError("from_nearest_src_idx requires n_src >= 1", n_src=n_src_i)
        if col.size and (np.any(col < 0) or np.any(col >= n_src_i)):
            raise WeightError(
                "from_nearest_src_idx source indices out of range",
                n_src=n_src_i,
                n_dst=n_dst,
            )
        meta_out: dict[str, Any] = dict(meta or {})
        meta_out["nearest_src_idx_lock"] = True
        return cls(
            row=np.arange(n_dst, dtype=np.int64),
            col=col,
            weight=np.ones(n_dst, dtype=np.float64),
            n_src=n_src_i,
            n_dst=n_dst,
            method=str(method),
            meta=meta_out,
        )

    @classmethod
    def from_parquet(cls, path: Union[str, Path]) -> Weights:
        if pq is None:
            raise ImportError("pyarrow is required for weight Parquet I/O")
        path = Path(path)
        table = pq.read_table(path)
        cols = {name: table.column(name).to_numpy() for name in table.column_names}
        meta: dict[str, Any] = {}
        raw = table.schema.metadata or {}
        if b"aether" in raw:
            meta = json.loads(raw[b"aether"].decode("utf-8"))
        else:
            side = path.with_suffix(path.suffix + ".meta.json")
            if side.is_file():
                meta = json.loads(side.read_text())
        return cls(
            row=cols["row"],
            col=cols["col"],
            weight=cols["weight"],
            n_src=int(meta.get("n_src", int(cols["col"].max()) + 1 if len(cols["col"]) else 0)),
            n_dst=int(meta.get("n_dst", int(cols["row"].max()) + 1 if len(cols["row"]) else 0)),
            method=str(meta.get("method", "linear")),
            meta=meta,
            cosa=cols.get("cosa"),
            sina=cols.get("sina"),
        )


def assert_nearest_src_idx(
    weights: Weights,
    src_idx: np.ndarray,
    *,
    max_report: int = 20,
) -> None:
    """Assert nearest COO matches a dense flat source-index map.

    Raises ``AssertionError`` with a short mismatch report (dest flat index,
    aether col, reference col) when any dest disagrees.
    """
    ref = np.asarray(src_idx, dtype=np.int64).reshape(-1)
    if int(ref.size) != int(weights.n_dst):
        raise AssertionError(f"src_idx length {ref.size} != weights.n_dst {weights.n_dst}")
    weights._ensure_coo()
    dense = np.full(weights.n_dst, -1, dtype=np.int64)
    if weights.row.size:
        # Last write wins if duplicate rows; nearest should be one per dest.
        dense[weights.row] = weights.col
    bad = np.flatnonzero(dense != ref)
    if bad.size == 0:
        return
    n = min(int(bad.size), int(max_report))
    lines = [
        f"nearest src_idx mismatch: {bad.size}/{weights.n_dst} dests",
    ]
    for d in bad[:n]:
        lines.append(f"  dest={int(d)} aether={int(dense[d])} ref={int(ref[d])}")
    if bad.size > n:
        lines.append(f"  ... and {bad.size - n} more")
    raise AssertionError("\n".join(lines))
