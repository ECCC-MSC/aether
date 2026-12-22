"""Lazy Mojo extension loader — prefer prebuilt ``.so``, else ``mojo.importer``.

Published wheels/conda packages ship ``aether_kernels.so`` next to ``aether``
so import is a ``dlopen``, not an on-demand ``mojo build``. Editable checkouts
without ``.so`` fall back to ``mojo.importer`` + ``aether_kernels.mojo``.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_MOD: Any = None
_TRIED = False

# .../src or site-packages (parent of the ``aether`` package)
# loader.py lives at aether/_mojo/loader.py → parents[2] is that parent.
_SRC_DIR = Path(__file__).resolve().parents[2]


def _ensure_mojo_path() -> None:
    src = str(_SRC_DIR)
    if src not in sys.path:
        sys.path.insert(0, src)


def _import_aether_kernels() -> Any:
    """Import ``aether_kernels`` (prebuilt ``.so`` preferred)."""
    _ensure_mojo_path()

    # Prefer freshly built shared lib next to aether_kernels.mojo (editable).
    local_so = _SRC_DIR / "aether_kernels.so"
    if local_so.is_file():
        try:
            spec = importlib.util.spec_from_file_location(
                "aether_kernels", local_so
            )
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                sys.modules["aether_kernels"] = mod
                spec.loader.exec_module(mod)
                if hasattr(mod, "apply_weights_csr") or hasattr(mod, "find_pos"):
                    logger.debug("Loaded aether_kernels from %s", local_so)
                    return mod
        except Exception as exc:
            logger.debug("Skip local %s: %s", local_so, exc)
            sys.modules.pop("aether_kernels", None)

    # Prefer newest Mojo cache next to aether_kernels.mojo (editable trees).
    # Stale site-packages __mojocache__ can otherwise win after M0→M1 growth.
    cache_dir = _SRC_DIR / "__mojocache__"
    if cache_dir.is_dir():
        sos = sorted(
            cache_dir.glob("aether_kernels.hash-*.so"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for so in sos:
            try:
                spec = importlib.util.spec_from_file_location("aether_kernels", so)
                if spec is None or spec.loader is None:
                    continue
                mod = importlib.util.module_from_spec(spec)
                sys.modules["aether_kernels"] = mod
                spec.loader.exec_module(mod)
                if hasattr(mod, "interp_nearest") or hasattr(mod, "find_pos"):
                    logger.debug("Loaded aether_kernels from %s", so)
                    return mod
            except Exception as exc:
                logger.debug("Skip cache %s: %s", so, exc)
                sys.modules.pop("aether_kernels", None)

    try:
        mod = importlib.import_module("aether_kernels")
        path = getattr(mod, "__file__", "") or ""
        if path.endswith(".so"):
            logger.debug("Loaded prebuilt aether_kernels from %s", path)
        return mod
    except Exception as first_exc:
        logger.debug(
            "Prebuilt aether_kernels unavailable (%s); trying mojo.importer",
            first_exc,
        )

    sys.modules.pop("aether_kernels", None)
    try:
        import mojo.importer  # noqa: F401

        return importlib.import_module("aether_kernels")
    except Exception:
        sys.modules.pop("aether_kernels", None)
        raise


def _load() -> Any:
    global _MOD, _TRIED
    if _TRIED:
        return _MOD
    _TRIED = True
    try:
        _MOD = _import_aether_kernels()
        logger.debug("Loaded aether_kernels")
    except Exception as exc:  # pragma: no cover - depends on MAX
        logger.debug("Mojo aether_kernels unavailable: %s", exc)
        _MOD = None
    return _MOD


def _reload() -> Any:
    """Force re-import (e.g. after Mojo source grew new exports)."""
    global _MOD, _TRIED
    sys.modules.pop("aether_kernels", None)
    _MOD = None
    _TRIED = False
    return _load()


def available() -> bool:
    return _load() is not None
