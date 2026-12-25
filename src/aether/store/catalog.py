"""Weights database release layout, ``catalog.parquet``, and ``manifest.json``."""

from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Union

from aether._version import __version__
from aether.store.identity import WEIGHT_ALGO_EPOCH
from aether.store.pack import PackReader

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:  # pragma: no cover
    pa = None
    pq = None

CATALOG_FILENAME = "catalog.parquet"
MANIFEST_FILENAME = "manifest.json"
GRIDS_PACK_FILENAME = "grids.aetherpack"
PACKS_DIRNAME = "packs"
CURRENT_LINKNAME = "current"
RELEASES_DIRNAME = "releases"


@dataclass(frozen=True)
class CatalogRecord:
    """One row from ``catalog.parquet`` pointing into a packfile."""

    weight_key: str
    pack_file: str
    kind: str
    offset: int
    length: int
    src_grid_id: str
    dst_grid_id: str
    src_alias: str
    dst_alias: str
    method: str
    extrap: str
    far_gate: bool
    algo_family: str
    algo_epoch: int
    n_src: int
    n_dst: int
    nnz: int
    has_uv_angles: bool


def _catalog_schema():
    if pa is None:
        raise ImportError("pyarrow is required for catalog.parquet I/O")
    return pa.schema(
        [
            ("weight_key", pa.string()),
            ("pack_file", pa.string()),
            ("kind", pa.string()),
            ("offset", pa.int64()),
            ("length", pa.int64()),
            ("src_grid_id", pa.string()),
            ("dst_grid_id", pa.string()),
            ("src_alias", pa.string()),
            ("dst_alias", pa.string()),
            ("method", pa.string()),
            ("extrap", pa.string()),
            ("far_gate", pa.bool_()),
            ("algo_family", pa.string()),
            ("algo_epoch", pa.int32()),
            ("n_src", pa.int64()),
            ("n_dst", pa.int64()),
            ("nnz", pa.int64()),
            ("has_uv_angles", pa.bool_()),
        ]
    )


def resolve_release_dir(root: Union[str, Path]) -> Path | None:
    """Return active release directory under ``root`` (or ``root`` itself if flat)."""
    base = Path(root)
    cur = base / CURRENT_LINKNAME
    if cur.is_dir():
        try:
            return cur.resolve(strict=True)
        except OSError:
            return None
    if (base / CATALOG_FILENAME).is_file():
        return base
    return None


class StoreCatalog:
    """Read-only view over ``manifest.json`` + ``catalog.parquet``."""

    def __init__(self, release_dir: Union[str, Path]) -> None:
        if pq is None:
            raise ImportError("pyarrow is required for catalog.parquet I/O")
        self.release_dir = Path(release_dir)
        manifest_path = self.release_dir / MANIFEST_FILENAME
        self.manifest: dict[str, Any] = (
            json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        )
        cat_path = self.release_dir / CATALOG_FILENAME
        if not cat_path.is_file():
            raise FileNotFoundError(f"catalog not found: {cat_path}")
        table = pq.read_table(cat_path)
        cols = table.to_pydict()
        self.by_key: dict[str, CatalogRecord] = {}
        self.by_alias: dict[tuple[str, str, str], list[CatalogRecord]] = {}
        n = len(cols.get("weight_key", []))
        for i in range(n):
            rec = CatalogRecord(
                weight_key=str(cols["weight_key"][i]),
                pack_file=str(cols["pack_file"][i]),
                kind=str(cols["kind"][i]),
                offset=int(cols["offset"][i]),
                length=int(cols["length"][i]),
                src_grid_id=str(cols["src_grid_id"][i] or ""),
                dst_grid_id=str(cols["dst_grid_id"][i] or ""),
                src_alias=str(cols["src_alias"][i] or ""),
                dst_alias=str(cols["dst_alias"][i] or ""),
                method=str(cols["method"][i] or ""),
                extrap=str(cols["extrap"][i] or "undef"),
                far_gate=bool(cols["far_gate"][i]),
                algo_family=str(cols["algo_family"][i] or "stencil"),
                algo_epoch=int(cols["algo_epoch"][i]),
                n_src=int(cols["n_src"][i]),
                n_dst=int(cols["n_dst"][i]),
                nnz=int(cols["nnz"][i]),
                has_uv_angles=bool(cols["has_uv_angles"][i]),
            )
            self.by_key[rec.weight_key] = rec
            if rec.src_alias and rec.dst_alias:
                ak = (rec.src_alias, rec.dst_alias, rec.method)
                self.by_alias.setdefault(ak, []).append(rec)

    @property
    def grids_pack_path(self) -> Path | None:
        p = self.release_dir / GRIDS_PACK_FILENAME
        return p if p.is_file() else None

    def pack_path(self, record: CatalogRecord) -> Path:
        return self.release_dir / record.pack_file

    def lookup(self, key: str) -> CatalogRecord | None:
        return self.by_key.get(key)

    def lookup_alias(
        self,
        src_alias: str,
        dst_alias: str,
        method: str,
        *,
        extrap: str | None = None,
        far_gate: bool | None = None,
    ) -> CatalogRecord | None:
        cands = self.by_alias.get((src_alias, dst_alias, method), ())
        for rec in cands:
            if extrap is not None and rec.extrap != extrap:
                continue
            if far_gate is not None and rec.far_gate != bool(far_gate):
                continue
            return rec
        return None


def _files_equal(a: Path, b: Path, chunk_size: int = 1 << 20) -> bool:
    """Streaming equality check (avoids loading multi-GB packs into RAM)."""
    if a.stat().st_size != b.stat().st_size:
        return False
    with open(a, "rb") as fa, open(b, "rb") as fb:
        while True:
            ba = fa.read(chunk_size)
            bb = fb.read(chunk_size)
            if ba != bb:
                return False
            if not ba:
                return True


def _atomic_swap_symlink(link_path: Path, target: str) -> None:
    """Atomically replace symlink ``link_path`` to point at ``target``."""
    tmp = link_path.parent / f".{link_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        os.symlink(target, tmp)
        os.replace(tmp, link_path)
    finally:
        if tmp.is_symlink() or tmp.exists():
            tmp.unlink(missing_ok=True)


def write_release(
    root: Union[str, Path],
    packs: Sequence[Union[str, Path]],
    *,
    release_id: str | None = None,
    grids_pack: Union[str, Path] | None = None,
    reuse_unchanged_from_current: bool = True,
    aliases: dict[str, tuple[str, str]] | None = None,
) -> Path:
    """Publish packs into ``<root>/releases/<release_id>`` and flip ``current``.

    Unchanged packfiles (matching filename and byte size) are hardlinked from
    the previous active release to save sitestore disk and I/O.
    """
    if pq is None or pa is None:
        raise ImportError("pyarrow is required to write catalog.parquet")
    base = Path(root)
    rel_id = release_id or dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    rel_dir = base / RELEASES_DIRNAME / rel_id
    packs_dir = rel_dir / PACKS_DIRNAME
    packs_dir.mkdir(parents=True, exist_ok=True)

    prev_dir = resolve_release_dir(base) if reuse_unchanged_from_current else None
    alias_map = dict(aliases or {})
    rows: dict[str, list[Any]] = {name: [] for name in _catalog_schema().names}
    rel_pack_names: list[str] = []

    for p_in in packs:
        src = Path(p_in)
        dst = packs_dir / src.name
        if src.resolve() != dst.resolve():
            prev_cand = (prev_dir / PACKS_DIRNAME / src.name) if prev_dir else None
            if prev_cand is not None and prev_cand.is_file() and _files_equal(prev_cand, src):
                if dst.exists():
                    dst.unlink()
                os.link(prev_cand, dst)
            else:
                shutil.copy2(src, dst)
        rel_name = f"{PACKS_DIRNAME}/{dst.name}"
        rel_pack_names.append(rel_name)
        with PackReader(dst) as reader:
            for entry in reader.entries.values():
                if entry.kind not in ("csr", "nearest_idx", "u_panel"):
                    continue
                m = entry.meta
                sa, da = alias_map.get(
                    entry.key,
                    (str(m.get("src_alias", "")), str(m.get("dst_alias", ""))),
                )
                rows["weight_key"].append(entry.key)
                rows["pack_file"].append(rel_name)
                rows["kind"].append(entry.kind)
                rows["offset"].append(entry.offset)
                rows["length"].append(entry.length)
                rows["src_grid_id"].append(str(m.get("src_id", m.get("src_grid_id", ""))))
                rows["dst_grid_id"].append(str(m.get("dst_id", m.get("dst_grid_id", ""))))
                rows["src_alias"].append(sa)
                rows["dst_alias"].append(da)
                rows["method"].append(str(m.get("method", "")))
                rows["extrap"].append(str(m.get("extrap", "undef")))
                rows["far_gate"].append(bool(m.get("far_gate", True)))
                rows["algo_family"].append(entry.algo_family)
                rows["algo_epoch"].append(entry.algo_epoch)
                rows["n_src"].append(entry.n_src)
                rows["n_dst"].append(entry.n_dst)
                rows["nnz"].append(entry.nnz)
                rows["has_uv_angles"].append(bool(m.get("has_uv_angles", False)))

    if grids_pack is not None:
        gsrc = Path(grids_pack)
        gdst = rel_dir / GRIDS_PACK_FILENAME
        if gsrc.resolve() != gdst.resolve():
            shutil.copy2(gsrc, gdst)

    table = pa.table(rows, schema=_catalog_schema())
    pq.write_table(table, rel_dir / CATALOG_FILENAME)

    manifest = {
        "format": "aether-weights-db-v1",
        "release_id": rel_id,
        "aether_version": __version__,
        "algo_epochs": dict(WEIGHT_ALGO_EPOCH),
        "created_at": dt.datetime.now(dt.UTC).isoformat(),
        "packs": rel_pack_names,
        "n_entries": len(rows["weight_key"]),
        "has_grids_pack": (rel_dir / GRIDS_PACK_FILENAME).is_file(),
    }
    (rel_dir / MANIFEST_FILENAME).write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    _atomic_swap_symlink(base / CURRENT_LINKNAME, f"{RELEASES_DIRNAME}/{rel_id}")
    return rel_dir
