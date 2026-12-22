"""Resolve operational FST paths from fst-classifier ``all_unique.parquet``.

**Non-core / demo-ops helper** — used by the HTML gallery and coverage CLI, not by
the published regrid API. Core modules (`Grid`, `Regridder`, ``build``, ``weights``)
must not import this package.

Uses the same checkpoint index as boreal-io coverage: product_key → on-disk
path under ``local-path``.
"""

from __future__ import annotations

from aether.ops_catalog.defaults import (
    DEFAULT_CATALOG,
    DEFAULT_OUT_SUITES,
    PREFERRED_PAIRS,
)
from aether.ops_catalog.paths import (
    _checkpoint_index,
    _live_names,
    _pick_existing_in_dirs,
    _product_dirs,
    resolve_product_path,
)
from aether.ops_catalog.products import (
    _match_sibling_path,
    pick_ops_pair,
    pick_ops_product,
)
from aether.ops_catalog.type_reps import (
    TYPE_REP_IDS,
    _AXIS_NOMVARS,
    _FIELD_NOMVAR_RANK,
    _TYPE_REP_SPECS,
    _probe_type_fst,
    _type_spec,
    pick_all_type_reps,
    pick_type_rep,
)

__all__ = [
    "DEFAULT_CATALOG",
    "DEFAULT_OUT_SUITES",
    "PREFERRED_PAIRS",
    "TYPE_REP_IDS",
    "pick_all_type_reps",
    "pick_ops_pair",
    "pick_ops_product",
    "pick_type_rep",
    "resolve_product_path",
]
