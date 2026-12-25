"""Tiered weights resolver: RAM LRU → local cache → shared DB → live miss."""

from __future__ import annotations

import datetime as dt
import getpass
import json
import logging
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Union

from aether import site_config
from aether.constants import NAGGRMAX_DEFAULT
from aether.errors import WeightError
from aether.methods import Extrap, Method, normalize_extrap, normalize_method
from aether.store.catalog import StoreCatalog, resolve_release_dir
from aether.store.identity import (
    WEIGHT_ALGO_EPOCH,
    algo_family_for,
    current_algo_epoch,
    grid_id,
    weight_key,
)
from aether.store.pack import PackReader, PackWriter

if TYPE_CHECKING:
    from aether.grid import Grid
    from aether.weights import Weights

logger = logging.getLogger(__name__)

_DISABLED = frozenset({"0", "false", "no", "off", "none"})
_DEFAULT_RAM_CACHE = 32


def _clean_path_value(raw: Union[str, Path] | None) -> Path | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.lower() in _DISABLED:
        return None
    return Path(text).expanduser()


def _site_val(key: str, env_name: str) -> str | None:
    """Read env var dynamically first (so runtime/test overrides work), else site yaml."""
    if env_name in os.environ:
        val = os.environ[env_name].strip()
        return val if val else None
    cfg = site_config.load()
    raw = cfg.get(key)
    return str(raw).strip() if raw not in (None, "", "null") else None


def _env_ram_cache_size() -> int:
    raw = os.environ.get("AETHER_WEIGHTS_RAM_CACHE", "").strip()
    if not raw:
        return _DEFAULT_RAM_CACHE
    try:
        return max(0, int(raw))
    except ValueError:
        return _DEFAULT_RAM_CACHE


class WeightsStore:
    """Non-blocking tiered store over ``.aetherpack`` databases and caches."""

    def __init__(
        self,
        *,
        db_root: Union[str, Path] | None = None,
        cache_dir: Union[str, Path] | None = None,
        miss_dir: Union[str, Path] | None = None,
        mode: str = "auto",
        ram_cache_size: int | None = None,
    ) -> None:
        self.db_root = _clean_path_value(db_root)
        self.cache_dir = _clean_path_value(cache_dir)
        self.miss_dir = _clean_path_value(miss_dir)
        m = str(mode or "auto").strip().lower()
        self.mode = m if m in ("auto", "readonly", "off") else "auto"
        self.ram_cache_size = _env_ram_cache_size() if ram_cache_size is None else max(0, int(ram_cache_size))
        self._lock = threading.RLock()
        self._ram: OrderedDict[str, Weights] = OrderedDict()
        self._ram_u: OrderedDict[str, Any] = OrderedDict()
        self._catalog: StoreCatalog | None = None
        self._catalog_release: Path | None = None
        self._readers: dict[Path, PackReader] = {}
        self._grids_reader: PackReader | None = None
        self._logged_misses: set[str] = set()

    @classmethod
    def from_config(
        cls,
        *,
        db_override: Union[str, Path] | None = None,
        cache_override: Union[str, Path] | None = None,
    ) -> WeightsStore:
        """Build a store from runtime env vars and ``site.local.yaml``."""
        mode = _site_val("weights_mode", "AETHER_WEIGHTS_MODE") or "auto"
        db_raw: Union[str, Path] | None = (
            db_override if db_override is not None else _site_val("weights_db", "AETHER_WEIGHTS_DB")
        )
        cache_raw: Union[str, Path] | None = _site_val("weights_cache", "AETHER_WEIGHTS_CACHE") or cache_override
        miss_raw = _site_val("weights_miss_dir", "AETHER_WEIGHTS_MISS_DIR")
        return cls(
            db_root=db_raw,
            cache_dir=cache_raw,
            miss_dir=miss_raw,
            mode=mode,
        )

    @property
    def active(self) -> bool:
        """True when lookup is enabled and at least one tier is configured."""
        if self.mode == "off":
            return False
        return self.db_root is not None or self.cache_dir is not None

    def _ram_get(self, key: str) -> Weights | None:
        if self.ram_cache_size <= 0:
            return None
        with self._lock:
            w = self._ram.get(key)
            if w is not None:
                self._ram.move_to_end(key)
            return w

    def _ram_put(self, key: str, weights: Weights) -> None:
        if self.ram_cache_size <= 0:
            return
        with self._lock:
            self._ram[key] = weights
            self._ram.move_to_end(key)
            while len(self._ram) > self.ram_cache_size:
                self._ram.popitem(last=False)

    def clear_ram_cache(self) -> None:
        with self._lock:
            self._ram.clear()
            self._ram_u.clear()

    def _get_catalog(self) -> StoreCatalog | None:
        if self.db_root is None:
            return None
        with self._lock:
            rel_dir = resolve_release_dir(self.db_root)
            if rel_dir is None:
                return None
            if self._catalog is not None and self._catalog_release == rel_dir:
                return self._catalog
            # Release flipped or first open: close stale readers cleanly.
            self._close_readers_locked()
            try:
                self._catalog = StoreCatalog(rel_dir)
                self._catalog_release = rel_dir
            except Exception as exc:
                logger.debug("aether weights DB unavailable at %s: %s", rel_dir, exc)
                self._catalog = None
                self._catalog_release = None
            return self._catalog

    def _get_reader(self, path: Path) -> PackReader | None:
        with self._lock:
            reader = self._readers.get(path)
            if reader is not None:
                return reader
            try:
                reader = PackReader(path)
                self._readers[path] = reader
                return reader
            except Exception as exc:
                logger.debug("failed opening pack %s: %s", path, exc)
                return None

    def _close_readers_locked(self) -> None:
        for r in self._readers.values():
            try:
                r.close()
            except Exception:
                pass
        self._readers.clear()
        if self._grids_reader is not None:
            try:
                self._grids_reader.close()
            except Exception:
                pass
            self._grids_reader = None

    def close(self) -> None:
        with self._lock:
            self._close_readers_locked()
            self._ram.clear()
            self._ram_u.clear()
            self._catalog = None
            self._catalog_release = None

    def _local_pack_path(self, key: str) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / key[:2] / f"{key}.aetherpack"

    def _epoch_and_shape_ok(
        self,
        weights: Weights,
        *,
        expected_family: str,
        expected_epoch: int,
        n_src: int | None,
        n_dst: int | None,
    ) -> bool:
        got_epoch = weights.meta.get("algo_epoch")
        got_family = weights.meta.get("algo_family")
        if got_epoch is not None and int(got_epoch) != int(expected_epoch):
            logger.debug(
                "weights store epoch mismatch for %s: got %s want %s",
                expected_family,
                got_epoch,
                expected_epoch,
            )
            return False
        if got_family is not None and str(got_family) != str(expected_family):
            return False
        if n_src is not None and int(weights.n_src) != int(n_src):
            return False
        if n_dst is not None and int(weights.n_dst) != int(n_dst):
            return False
        return True

    def get_by_key(
        self,
        key: str,
        *,
        algo_family: str,
        algo_epoch: int | None = None,
        n_src: int | None = None,
        n_dst: int | None = None,
    ) -> Weights | None:
        """Look up weights by canonical ``weight_key`` across RAM → local → DB."""
        if self.mode == "off":
            return None
        want_epoch = current_algo_epoch(algo_family) if algo_epoch is None else int(algo_epoch)

        # Tier 1: RAM LRU
        hit = self._ram_get(key)
        if hit is not None and self._epoch_and_shape_ok(
            hit, expected_family=algo_family, expected_epoch=want_epoch, n_src=n_src, n_dst=n_dst
        ):
            return hit

        # Tier 2: Local writable overlay
        local_path = self._local_pack_path(key)
        if local_path is not None and local_path.is_file():
            try:
                reader = PackReader(local_path)
                w = reader.read_weights(key)
                if self._epoch_and_shape_ok(
                    w, expected_family=algo_family, expected_epoch=want_epoch, n_src=n_src, n_dst=n_dst
                ):
                    self._ram_put(key, w)
                    return w
                reader.close()
            except Exception as exc:
                logger.debug("skipping local weight pack %s: %s", local_path, exc)

        # Tier 3: Shared read-only DB
        cat = self._get_catalog()
        if cat is not None:
            rec = cat.lookup(key)
            if (
                rec is not None
                and rec.algo_family == algo_family
                and rec.algo_epoch == want_epoch
                and (n_src is None or rec.n_src == int(n_src))
                and (n_dst is None or rec.n_dst == int(n_dst))
            ):
                reader = self._get_reader(cat.pack_path(rec))
                if reader is not None:
                    try:
                        w = reader.read_weights(key)
                        if self._epoch_and_shape_ok(
                            w,
                            expected_family=algo_family,
                            expected_epoch=want_epoch,
                            n_src=n_src,
                            n_dst=n_dst,
                        ):
                            self._ram_put(key, w)
                            return w
                    except Exception as exc:
                        logger.debug("failed reading %s from %s: %s", key, rec.pack_file, exc)
        return None

    def lookup(
        self,
        src: Grid,
        dst: Grid,
        method: Union[str, Method],
        *,
        extrap: Union[str, Extrap] = "undef",
        far_gate: bool | None = None,
        nwgt: int = 0,
        naggrmax: int = NAGGRMAX_DEFAULT,
        celldim: int = 1,
        uv_angles: bool = False,
    ) -> tuple[Weights | None, str, dict[str, Any]]:
        """Compute ``(key, spec)`` and return ``(weights_or_None, key, spec)``."""
        key, spec = weight_key(
            src,
            dst,
            method,
            extrap=extrap,
            far_gate=far_gate,
            nwgt=nwgt,
            naggrmax=naggrmax,
            celldim=celldim,
            uv_angles=uv_angles,
        )
        w = self.get_by_key(
            key,
            algo_family=spec["algo_family"],
            algo_epoch=spec["algo_epoch"],
            n_src=int(src.size),
            n_dst=int(dst.size),
        )
        return w, key, spec

    def lookup_u_panel(
        self,
        src: Grid,
        dst: Grid,
        method: Union[str, Method],
        *,
        extrap: Union[str, Extrap] = "undef",
        far_gate: bool | None = None,
    ) -> tuple[Any | None, str, dict[str, Any]]:
        """Look up a ``u_panel`` ``YyUvCache`` across RAM → local → shared DB."""
        key, spec = weight_key(
            src,
            dst,
            method,
            extrap=extrap,
            far_gate=far_gate,
            algo_family="u_panel",
        )
        if self.mode == "off":
            return None, key, spec
        want_epoch = int(spec["algo_epoch"])
        n_src = int(src.size)
        n_dst = int(dst.size)

        # Tier 1: RAM LRU
        if self.ram_cache_size > 0:
            with self._lock:
                hit = self._ram_u.get(key)
                if hit is not None:
                    self._ram_u.move_to_end(key)
                    return hit, key, spec

        def _ram_u_put(cache: Any) -> None:
            if self.ram_cache_size <= 0:
                return
            with self._lock:
                self._ram_u[key] = cache
                self._ram_u.move_to_end(key)
                while len(self._ram_u) > self.ram_cache_size:
                    self._ram_u.popitem(last=False)

        # Tier 2: Local writable overlay
        local_path = self._local_pack_path(key)
        if local_path is not None and local_path.is_file():
            try:
                reader = PackReader(local_path)
                entry = reader.entries.get(key)
                if (
                    entry is not None
                    and entry.kind == "u_panel"
                    and entry.algo_epoch == want_epoch
                    and entry.n_src == n_src
                    and entry.n_dst == n_dst
                ):
                    cache = reader.read_u_panel(key, src, dst)
                    _ram_u_put(cache)
                    return cache, key, spec
                reader.close()
            except Exception as exc:
                logger.debug("skipping local u_panel pack %s: %s", local_path, exc)

        # Tier 3: Shared read-only DB
        cat = self._get_catalog()
        if cat is not None:
            rec = cat.lookup(key)
            if (
                rec is not None
                and rec.kind == "u_panel"
                and rec.algo_family == "u_panel"
                and rec.algo_epoch == want_epoch
                and rec.n_src == n_src
                and rec.n_dst == n_dst
            ):
                reader = self._get_reader(cat.pack_path(rec))
                if reader is not None:
                    try:
                        cache = reader.read_u_panel(key, src, dst)
                        _ram_u_put(cache)
                        return cache, key, spec
                    except Exception as exc:
                        logger.debug("failed reading u_panel %s from %s: %s", key, rec.pack_file, exc)
        return None, key, spec

    def save_local_u_panel(
        self,
        key: str,
        cache: Any,
        spec: dict[str, Any],
        *,
        n_src: int,
        n_dst: int,
    ) -> Path | None:
        """Persist a ``YyUvCache`` to the local writable overlay."""
        if self.mode != "auto" or self.cache_dir is None:
            return None
        path = self._local_pack_path(key)
        if path is None:
            return None
        try:
            with PackWriter(path) as writer:
                writer.add_u_panel(
                    key,
                    cache,
                    n_src=n_src,
                    n_dst=n_dst,
                    algo_epoch=int(spec.get("algo_epoch", WEIGHT_ALGO_EPOCH["u_panel"])),
                    meta=spec,
                )
            if self.ram_cache_size > 0:
                with self._lock:
                    self._ram_u[key] = cache
                    self._ram_u.move_to_end(key)
                    while len(self._ram_u) > self.ram_cache_size:
                        self._ram_u.popitem(last=False)
            return path
        except Exception as exc:
            logger.debug("failed saving local u_panel cache %s: %s", path, exc)
            return None

    def save_local(
        self,
        key: str,
        weights: Weights,
        spec: dict[str, Any],
    ) -> Path | None:
        """Persist weights to the local writable overlay (no-op if unset/readonly)."""
        if self.mode != "auto" or self.cache_dir is None:
            return None
        path = self._local_pack_path(key)
        if path is None:
            return None
        try:
            with PackWriter(path) as writer:
                writer.add_weights(
                    key,
                    weights,
                    algo_family=str(spec.get("algo_family", "stencil")),
                    algo_epoch=int(spec.get("algo_epoch", 1)),
                    meta=spec,
                )
            self._ram_put(key, weights)
            return path
        except Exception as exc:
            logger.debug("failed saving local weight cache %s: %s", path, exc)
            return None

    def record_miss(
        self,
        key: str,
        spec: dict[str, Any],
        src: Grid | None = None,
        dst: Grid | None = None,
    ) -> None:
        """Append one deduplicated JSONL miss record to ``miss_dir/<user>.jsonl``."""
        if self.miss_dir is None or self.mode == "off":
            return
        with self._lock:
            if key in self._logged_misses:
                return
            self._logged_misses.add(key)
        try:
            user = getpass.getuser()
        except Exception:
            user = os.environ.get("USER", "unknown")
        safe_user = "".join(c if c.isalnum() or c in "-_." else "_" for c in user) or "unknown"
        event: dict[str, Any] = {
            "ts": dt.datetime.now(dt.UTC).isoformat(),
            "weight_key": key,
            "user": safe_user,
            **spec,
        }
        if src is not None:
            event["src_fp"] = src.fingerprint()
        if dst is not None:
            event["dst_fp"] = dst.fingerprint()
        line = json.dumps(event, sort_keys=True, default=str) + "\n"
        try:
            self.miss_dir.mkdir(parents=True, exist_ok=True)
            log_path = self.miss_dir / f"{safe_user}.jsonl"
            # O_APPEND write keeps single-line appends safe across concurrent workers.
            fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o664)
            try:
                os.write(fd, line.encode("utf-8"))
            finally:
                os.close(fd)
        except Exception as exc:
            logger.debug("could not record weight miss in %s: %s", self.miss_dir, exc)

    def load_named(
        self,
        src_alias: str,
        dst_alias: str,
        method: Union[str, Method] = "bilinear",
        *,
        extrap: Union[str, Extrap] | None = None,
        far_gate: bool | None = None,
    ) -> Weights:
        """Load weights by catalog grid aliases (raises ``WeightError`` on miss)."""
        cat = self._get_catalog()
        if cat is None:
            raise WeightError(
                f"weights DB unavailable (root={self.db_root})",
                path=str(self.db_root) if self.db_root else None,
            )
        m = normalize_method(method).value
        ex = normalize_extrap(extrap).value if extrap is not None else None
        rec = cat.lookup_alias(src_alias, dst_alias, m, extrap=ex, far_gate=far_gate)
        if rec is None:
            raise WeightError(
                f"no DB weights for alias pair {src_alias!r} -> {dst_alias!r} method={m!r}",
                method=m,
            )
        want_epoch = current_algo_epoch(rec.algo_family)
        if rec.algo_epoch != want_epoch:
            raise WeightError(
                f"stale DB weights for {src_alias!r} -> {dst_alias!r}: epoch={rec.algo_epoch} != current={want_epoch}",
                method=m,
            )
        w = self.get_by_key(
            rec.weight_key,
            algo_family=rec.algo_family,
            algo_epoch=want_epoch,
            n_src=rec.n_src,
            n_dst=rec.n_dst,
        )
        if w is None:
            raise WeightError(
                f"failed to load DB weights {rec.weight_key} from {rec.pack_file}",
                path=str(cat.pack_path(rec)),
            )
        return w

    def load_grid(self, gid: str) -> Grid:
        """Load a canonical ``Grid`` definition from the DB's ``grids.aetherpack``."""
        cat = self._get_catalog()
        if cat is None or cat.grids_pack_path is None:
            raise WeightError(
                f"grids pack unavailable under {self.db_root}",
                path=str(self.db_root) if self.db_root else None,
            )
        with self._lock:
            if self._grids_reader is None or self._grids_reader.path != cat.grids_pack_path:
                self._grids_reader = PackReader(cat.grids_pack_path)
            reader = self._grids_reader
        return reader.read_grid(gid)


_DEFAULT_LOCK = threading.RLock()
_DEFAULT_STORE: WeightsStore | None = None
_DEFAULT_SIG: tuple[str | None, str | None, str | None, str | None, int] | None = None


def default_store() -> WeightsStore:
    """Return the process-wide ``WeightsStore``, reconfiguring if env vars change."""
    global _DEFAULT_STORE, _DEFAULT_SIG
    sig = (
        _site_val("weights_db", "AETHER_WEIGHTS_DB"),
        _site_val("weights_cache", "AETHER_WEIGHTS_CACHE"),
        _site_val("weights_miss_dir", "AETHER_WEIGHTS_MISS_DIR"),
        _site_val("weights_mode", "AETHER_WEIGHTS_MODE"),
        _env_ram_cache_size(),
    )
    with _DEFAULT_LOCK:
        if _DEFAULT_STORE is None or sig != _DEFAULT_SIG:
            if _DEFAULT_STORE is not None:
                _DEFAULT_STORE.close()
            _DEFAULT_STORE = WeightsStore(
                db_root=sig[0],
                cache_dir=sig[1],
                miss_dir=sig[2],
                mode=sig[3] or "auto",
                ram_cache_size=sig[4],
            )
            _DEFAULT_SIG = sig
        return _DEFAULT_STORE


def load(
    src: Union[Grid, str],
    dst: Union[Grid, str],
    method: Union[str, Method] = "bilinear",
    *,
    extrap: Union[str, Extrap] = "undef",
    far_gate: bool | None = None,
    weights_db: Union[str, Path] | None = None,
) -> Weights:
    """Convenience loader for named alias pairs or ``Grid`` objects."""
    store = WeightsStore.from_config(db_override=weights_db) if weights_db is not None else default_store()
    if isinstance(src, str) and isinstance(dst, str):
        return store.load_named(src, dst, method, extrap=extrap, far_gate=far_gate)
    if isinstance(src, str) or isinstance(dst, str):
        raise ValueError("src and dst must both be Grid objects or both be alias strings")
    w, key, _spec = store.lookup(src, dst, method, extrap=extrap, far_gate=far_gate)
    if w is None:
        raise WeightError(f"weights not found in store (key={key})", method=str(method))
    return w


def clear_default_store() -> None:
    """Close and reset the cached default store (useful in tests)."""
    global _DEFAULT_STORE, _DEFAULT_SIG
    with _DEFAULT_LOCK:
        if _DEFAULT_STORE is not None:
            _DEFAULT_STORE.close()
        _DEFAULT_STORE = None
        _DEFAULT_SIG = None


__all__ = [
    "WEIGHT_ALGO_EPOCH",
    "WeightsStore",
    "algo_family_for",
    "clear_default_store",
    "default_store",
    "grid_id",
    "load",
    "weight_key",
]
