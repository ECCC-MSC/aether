"""Resolve operational FST paths from checkpoint indexes / live suite dirs."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

from aether.ops_catalog.defaults import DEFAULT_OUT_SUITES

logger = logging.getLogger(__name__)


def _checkpoint_index(out_suites: Path) -> Dict[str, List[str]]:
    try:
        from boreal.io.xarray.coverage import build_checkpoint_index
    except ImportError:
        logger.debug("boreal-io unavailable; empty checkpoint index")
        return {}
    return build_checkpoint_index(out_suites)


def _pick_existing_in_dirs(
    dirs: List[Path],
    *,
    prefer_small: bool = True,
) -> Optional[Path]:
    """Pick a live FST under ``dirs`` when checkpoint paths have aged off disk."""
    live: List[Path] = []
    for d in dirs:
        if not d.is_dir():
            continue
        for p in d.iterdir():
            if not p.is_file() or p.name.startswith("."):
                continue
            # Skip tiny non-FST / monitor stubs
            try:
                if p.stat().st_size < 1_000_000:
                    continue
            except OSError:
                continue
            live.append(p)
    if not live:
        return None
    if prefer_small:
        return min(live, key=lambda p: p.stat().st_size)
    return max(live, key=lambda p: p.stat().st_size)


def resolve_product_path(
    product_key: str,
    *,
    out_suites: Path = DEFAULT_OUT_SUITES,
    prefer_small: bool = True,
    index: Optional[Dict[str, List[str]]] = None,
) -> Optional[Path]:
    try:
        from boreal.io.xarray.coverage import resolve_product_file
    except ImportError:
        logger.debug("boreal-io unavailable; cannot resolve %s", product_key)
        return None

    pk_paths = index if index is not None else _checkpoint_index(out_suites)
    path = resolve_product_file(
        product_key,
        pk_paths,
        out_suites=out_suites,
        prefer_small=prefer_small,
    )
    if path:
        return Path(path)

    # Checkpoints often list rotated-off files; fall back to the same product dirs.
    parents: List[Path] = []
    seen = set()
    for p in pk_paths.get(product_key, ()):
        parent = Path(p).parent
        key = str(parent)
        if key in seen:
            continue
        seen.add(key)
        parents.append(parent)
    return _pick_existing_in_dirs(parents, prefer_small=prefer_small)


def _product_dirs(product_key: str, index: Dict[str, List[str]]) -> List[Path]:
    parents: List[Path] = []
    seen = set()
    for p in index.get(product_key, ()):
        parent = Path(p).parent
        key = str(parent)
        if key in seen:
            continue
        seen.add(key)
        parents.append(parent)
    return parents


def _live_names(dirs: List[Path]) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    for d in dirs:
        if not d.is_dir():
            continue
        for p in d.iterdir():
            if not p.is_file() or p.name.startswith("."):
                continue
            try:
                if p.stat().st_size < 1_000_000:
                    continue
            except OSError:
                continue
            # Prefer smaller when duplicate names somehow appear
            prev = out.get(p.name)
            if prev is None or p.stat().st_size < prev.stat().st_size:
                out[p.name] = p
    return out
