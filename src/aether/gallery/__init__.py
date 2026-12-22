"""Resume-safe regrid HTML gallery (boreal-io-style panels + index).

**Non-core / demo entry point** — not part of the published regrid library API.
Depends on core (`Grid`, `Regridder`) plus optional viz and ``ops_catalog``.
Core modules must not import this package.

Layout::

    out/regrid_gallery/
      panels/<slug>.png
      weights/<slug>.parquet   # optional, when caching weights
      manifest.jsonl
      index.html
"""

from __future__ import annotations

from .cross import (
    _render_cross_job,
    _render_ops_job,
    gallery_cross_regrids,
)
from .gdps import _render_triptych_job, gallery_gdps_regrids
from .html import (
    _append_manifest,
    _load_manifest_latest,
    slugify,
    write_gallery_html,
)
from .io import (
    _configure_gallery_backends,
    _field2d,
    _grid_from_ops_ds,
    _mask_land_fill,
    _open_ops_dataset,
    _panel_footprint_mask,
    _pick_field_var,
    _pick_var,
    _regrid_panel_to_masked_dst,
    _regrid_u_panels,
    _unwrap_lon_rows,
    _y_panel_from_u,
    find_gdps_pres,
)
from .jobs import (
    default_cross_jobs,
    default_gdps_jobs,
    default_synthetic_cross_jobs,
    default_type_matrix_jobs,
)
from .matrix import (
    _TYPE_REP_CACHE,
    _clear_type_rep_cache,
    _get_type_rep_field,
    _get_type_rep_grid_only,
    _load_type_rep_grid_field,
    _load_type_rep_grid_only,
    _pool_init,
    _preload_type_rep_seed,
    _render_type_job,
    _type_job_worker,
    _write_panelwise_weight_marker,
    gallery_type_matrix,
)
from .runners import gallery_regrids, gallery_synthetic_smoke
from .synthetic import (
    _make_rotated_e_for_gallery,
    _make_yin_yang_for_gallery,
    _regional_l,
    _smooth_field,
    _synthetic_l_global,
)

__all__ = [
    "default_cross_jobs",
    "default_gdps_jobs",
    "default_synthetic_cross_jobs",
    "default_type_matrix_jobs",
    "find_gdps_pres",
    "gallery_cross_regrids",
    "gallery_gdps_regrids",
    "gallery_regrids",
    "gallery_synthetic_smoke",
    "gallery_type_matrix",
    "slugify",
    "write_gallery_html",
]
