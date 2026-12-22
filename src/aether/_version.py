"""Package version (import ``aether``)."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("aether")
except PackageNotFoundError:
    __version__ = "2026.10.0"
