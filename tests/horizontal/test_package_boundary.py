"""Core package must not pull in gallery / ops_catalog."""

from __future__ import annotations

import sys

import pytest

pytestmark = pytest.mark.h0


def test_core_modules_do_not_import_gallery_or_ops():
    forbidden = {"aether.gallery", "aether.ops_catalog"}
    # Drop if already loaded from other tests in the same session
    for name in list(sys.modules):
        if name in forbidden or name.startswith("aether.gallery"):
            sys.modules.pop(name, None)
        if name.startswith("aether.ops_catalog"):
            sys.modules.pop(name, None)

    import aether.build
    import aether.grid
    import aether.method_registry
    import aether.methods
    import aether.registry
    import aether.regridder
    import aether.rpn_grids
    import aether.weights

    loaded = set(sys.modules) & forbidden
    assert not loaded, f"core import pulled non-core modules: {loaded}"
