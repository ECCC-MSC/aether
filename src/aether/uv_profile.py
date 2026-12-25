"""Optional UV apply stage timers (``AETHER_UV_PROFILE=1``)."""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from contextlib import contextmanager


def uv_profile_enabled() -> bool:
    return os.environ.get("AETHER_UV_PROFILE", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }


_ACCUM: dict[str, float] = {}
_COUNTS: dict[str, int] = {}


def uv_profile_reset() -> None:
    _ACCUM.clear()
    _COUNTS.clear()


def uv_profile_snapshot() -> dict[str, float]:
    return dict(_ACCUM)


def uv_profile_report(*, prefix: str = "uv_profile") -> str:
    if not _ACCUM:
        return f"{prefix}: (empty)"
    parts = [f"{k}={v:.3f}s" for k, v in sorted(_ACCUM.items(), key=lambda kv: -kv[1])]
    return f"{prefix}: " + " ".join(parts)


@contextmanager
def uv_stage(name: str) -> Iterator[None]:
    if not uv_profile_enabled():
        yield
        return
    t0 = time.perf_counter()
    try:
        yield
    finally:
        dt = time.perf_counter() - t0
        _ACCUM[name] = _ACCUM.get(name, 0.0) + dt
        _COUNTS[name] = _COUNTS.get(name, 0) + 1
