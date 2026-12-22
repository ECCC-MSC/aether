"""Cross-grid (ops catalog + synthetic E/U↔L) gallery panels."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Union

from aether.errors import GridError

from .html import _append_manifest, _load_manifest_latest, slugify
from .io import (
    _configure_gallery_backends,
    _field2d,
    _grid_from_ops_ds,
    _open_ops_dataset,
    _pick_field_var,
    _regrid_u_panels,
    _y_panel_from_u,
)
from .jobs import default_cross_jobs, default_synthetic_cross_jobs
from .synthetic import (
    _make_rotated_e_for_gallery,
    _make_yin_yang_for_gallery,
    _regional_l,
    _smooth_field,
)

logger = logging.getLogger(__name__)

def _render_cross_job(
    job: Mapping[str, Any],
    *,
    panels_dir: Path,
    weights_dir: Path,
) -> dict:
    """Render one synthetic E/U ↔ L triptych."""
    import numpy as np

    from aether import Regridder, grids
    from aether.grid import Grid
    from aether.viz import plot_regrid_triptych

    key = str(job["key"])
    slug = slugify(key)
    method = str(job["method"])
    kind = str(job["kind"])
    png = panels_dir / f"{slug}.png"
    wpath = weights_dir / f"{slug}.parquet"

    if kind == "e_to_l":
        src = _make_rotated_e_for_gallery()
        field = _smooth_field(src.lon, src.lat)
        dst = _regional_l(src)
        src_label, dst_label = "synthetic rotated E", "regional L covering E"
        t1 = time.perf_counter()
        rg = Regridder(src, dst, method=method, filename=wpath, extrap="undef")
        t_build = time.perf_counter() - t1
        t2 = time.perf_counter()
        out = rg(field)
        t_apply = time.perf_counter() - t2
        native, regridded = field, out
        mesh_src, mesh_dst = 8, 4
    elif kind == "l_to_e":
        dst = _make_rotated_e_for_gallery(ni=51, nj=35)
        src = _regional_l(dst, pad=6.0, dlon=1.25, dlat=1.25)
        field = _smooth_field(src.lon, src.lat)
        src_label, dst_label = "regional L", "synthetic rotated E"
        t1 = time.perf_counter()
        rg = Regridder(src, dst, method=method, filename=wpath, extrap="undef")
        t_build = time.perf_counter() - t1
        t2 = time.perf_counter()
        out = rg(field)
        t_apply = time.perf_counter() - t2
        native, regridded = field, out
        mesh_src, mesh_dst = 6, 8
    elif kind == "u_to_l":
        # Remap each U panel separately, then merge (stacked-U nearest fills the gap).
        yin, yang = _make_yin_yang_for_gallery()
        field_yin = _smooth_field(yin.lon, yin.lat)
        field_yang = _smooth_field(yang.lon, yang.lat)
        field_u = np.concatenate([field_yin, field_yang], axis=0)
        dst = grids.global_latlon(
            lon_min=-150.0,
            lon_max=150.0,
            lat_min=-50.0,
            lat_max=70.0,
            dlon=2.5,
            dlat=2.5,
        )
        src_u = Grid(
            np.concatenate([yin.lon, yang.lon], axis=0),
            np.concatenate([yin.lat, yang.lat], axis=0),
            grtyp="U",
            attrs={"subgrids": 2, "yin_ny": yin.ny},
        )
        src_label, dst_label = "synthetic U (yin|yang)", "regional L"
        t1 = time.perf_counter()
        out_yin = Regridder(yin, dst, method=method, extrap="undef")(field_yin)
        out_yang = Regridder(yang, dst, method=method, extrap="undef")(field_yang)
        t_build = time.perf_counter() - t1
        t2 = time.perf_counter()
        out = np.where(np.isfinite(out_yin), out_yin, out_yang)
        both = np.isfinite(out_yin) & np.isfinite(out_yang)
        out = np.where(both, 0.5 * (out_yin + out_yang), out)
        t_apply = time.perf_counter() - t2
        rg = type("RG", (), {"grid_in": src_u, "grid_out": dst})()
        native, regridded = field_u, out
        mesh_src, mesh_dst = 10, 5
        _ = wpath
    elif kind == "l_to_u":
        yin, yang = _make_yin_yang_for_gallery()
        dst_u = Grid(
            np.concatenate([yin.lon, yang.lon], axis=0),
            np.concatenate([yin.lat, yang.lat], axis=0),
            grtyp="U",
            attrs={"subgrids": 2, "yin_ny": yin.ny},
        )
        src = grids.global_latlon(
            lon_min=-150.0,
            lon_max=150.0,
            lat_min=-50.0,
            lat_max=70.0,
            dlon=2.0,
            dlat=2.0,
        )
        field = _smooth_field(src.lon, src.lat)
        src_label, dst_label = "regional L", "synthetic U (yin|yang)"
        t1 = time.perf_counter()
        rg = Regridder(src, dst_u, method=method, filename=wpath, extrap="undef")
        t_build = time.perf_counter() - t1
        t2 = time.perf_counter()
        out = rg(field)
        t_apply = time.perf_counter() - t2
        native, regridded = field, out
        mesh_src, mesh_dst = 6, 10
    else:
        raise ValueError(f"unknown cross job kind={kind!r}")

    plot_regrid_triptych(
        native,
        regridded,
        src_grid=rg.grid_in,
        dst_grid=rg.grid_out,
        timings={"build": t_build, "apply": t_apply},
        sources={"src": src_label, "dst": dst_label},
        extra={"var": "analytic", "method": method, "remap": kind},
        out=png,
        mesh_stride_src=mesh_src,
        mesh_stride_dst=mesh_dst,
    )
    return {
        "key": key,
        "slug": slug,
        "status": "ok",
        "png": f"panels/{slug}.png",
        "method": method,
        "var": "analytic",
        "kind": kind,
        "timing": f"build {t_build:.3f}s · apply {t_apply:.3f}s",
        "build_s": t_build,
        "apply_s": t_apply,
    }


def _render_ops_job(
    job: Mapping[str, Any],
    *,
    panels_dir: Path,
    weights_dir: Path,
) -> dict:
    """Open real ops FSTs from the catalog, regrid, write triptych."""
    import numpy as np

    from aether import Regridder, grids
    from aether.ops_catalog import pick_ops_pair, pick_ops_product
    from aether.viz import plot_regrid_triptych

    _configure_gallery_backends()

    key = str(job["key"])
    slug = slugify(key)
    method = str(job["method"])
    kind = str(job["kind"])
    src_g = str(job["src_grtyp"])
    dst_g = str(job["dst_grtyp"])
    png = panels_dir / f"{slug}.png"
    wpath = weights_dir / f"{slug}.parquet"

    t0 = time.perf_counter()
    if dst_g == "L":
        # Prefer a U/Z timestamp that still exists on both products when possible.
        if src_g in {"U", "Z"}:
            try:
                src_meta, _ = pick_ops_pair(src_g, "Z" if src_g == "U" else "U")
            except FileNotFoundError:
                src_meta = pick_ops_product(src_g)
        else:
            src_meta = pick_ops_product(src_g)
        dst_meta = {
            "grtyp": "L",
            "product_key": "aether.grids.global_latlon",
            "nomvar": src_meta["nomvar"],
            "path": None,
        }
        dst = grids.global_latlon(dlon=2.0, dlat=2.0)
        dst_label = "aether.grids.global_latlon(dlon=2)"
    else:
        src_meta, dst_meta = pick_ops_pair(src_g, dst_g)
        dst_ds = _open_ops_dataset(
            Path(dst_meta["path"]), dst_meta["nomvar"], prefer_grtyp=dst_g
        )
        dst = _grid_from_ops_ds(dst_ds, path=Path(dst_meta["path"]))
        # Dest U: use lon/lat grid only (field comes from src)
        if dst.grtyp == "U" and "yin_ny" not in dst.attrs and "rotated_pole_yin" in dst_ds:
            dst.attrs["yin_ny"] = int(
                dst_ds["rotated_pole_yin"].attrs.get("fst_y_slice_stop", dst.ny // 2)
            )
        dst_label = f"{dst_meta['product_key']} ({dst_meta['path']})"

    src_ds = _open_ops_dataset(
        Path(src_meta["path"]), src_meta["nomvar"], prefer_grtyp=src_g
    )
    var = _pick_field_var(src_ds, src_meta["nomvar"])
    src = _grid_from_ops_ds(src_ds, path=Path(src_meta["path"]))
    field = _field2d(src_ds, var)
    t_open = time.perf_counter() - t0

    t1 = time.perf_counter()
    if src.grtyp == "U" and src.attrs.get("yin_ny"):
        out = _regrid_u_panels(src, field, dst, method=method)
        rg_in, rg_out = src, dst
    elif dst.grtyp == "U" and dst.attrs.get("yin_ny"):
        # Dest U must be filled panel-wise (stacked bilinear bridges yin|yang).
        import numpy as np

        yin_ny = int(dst.attrs["yin_ny"])
        yin_dst = _y_panel_from_u(
            dst.lon[:yin_ny, :],
            dst.lat[:yin_ny, :],
            dst.attrs,
            dst.attrs.get("yin_pole"),
        )
        yang_dst = _y_panel_from_u(
            dst.lon[yin_ny:, :],
            dst.lat[yin_ny:, :],
            dst.attrs,
            dst.attrs.get("yang_pole"),
        )
        out_yin = Regridder(src, yin_dst, method=method, extrap="undef")(field)
        out_yang = Regridder(src, yang_dst, method=method, extrap="undef")(field)
        out = np.concatenate([out_yin, out_yang], axis=0)
        rg_in, rg_out = src, dst
    else:
        rg = Regridder(src, dst, method=method, filename=wpath, extrap="undef")
        out = rg(field)
        rg_in, rg_out = rg.grid_in, rg.grid_out

    # Prefer dest land mask when the dest FST carries the same field (U→Z WH).
    if dst_g != "L" and "dst_ds" in locals():
        try:
            dvar = _pick_field_var(dst_ds, dst_meta["nomvar"])
            dmask = _field2d(dst_ds, dvar)
            if dmask.shape == out.shape:
                out = np.where(np.isfinite(dmask), out, np.nan)
        except (ValueError, KeyError, OSError, GridError):
            pass

    t_build = time.perf_counter() - t1
    # apply folded into build for U dual path; report open separately
    t_apply = 0.0

    plot_regrid_triptych(
        field,
        out,
        src_grid=rg_in,
        dst_grid=rg_out,
        timings={"open": t_open, "build": t_build, "apply": t_apply},
        sources={
            "src": f"{src_meta['product_key']} :: {src_meta['path']}",
            "dst": dst_label,
        },
        extra={
            "var": var,
            "nomvar": src_meta["nomvar"],
            "method": method,
            "remap": kind,
        },
        out=png,
        mesh_stride_src=40 if src.nx * src.ny > 200_000 else 12,
        mesh_stride_dst=40 if dst.nx * dst.ny > 200_000 else 12,
    )
    return {
        "key": key,
        "slug": slug,
        "status": "ok",
        "png": f"panels/{slug}.png",
        "method": method,
        "var": var,
        "kind": kind,
        "src_product": src_meta["product_key"],
        "dst_product": dst_meta.get("product_key"),
        "src_path": str(src_meta["path"]),
        "timing": f"open {t_open:.2f}s · build {t_build:.3f}s",
        "open_s": t_open,
        "build_s": t_build,
    }


def gallery_cross_regrids(
    out_dir: Union[str, Path],
    *,
    jobs: Optional[Sequence[Mapping[str, Any]]] = None,
    methods: Sequence[str] = ("bilinear",),
    force: bool = False,
    latest: Optional[Dict[str, dict]] = None,
    manifest: Optional[Path] = None,
    synthetic: bool = False,
) -> dict:
    """Append cross-grid panels (ops catalog by default; synthetic optional)."""
    out_dir = Path(out_dir)
    panels = out_dir / "panels"
    weights = out_dir / "weights"
    panels.mkdir(parents=True, exist_ok=True)
    weights.mkdir(parents=True, exist_ok=True)
    if manifest is None:
        manifest = out_dir / "manifest.jsonl"
    if latest is None:
        latest = _load_manifest_latest(manifest)

    if jobs is not None:
        job_list = list(jobs)
    elif synthetic:
        job_list = default_synthetic_cross_jobs(methods=methods)
    else:
        job_list = default_cross_jobs(methods=methods)

    rendered = skipped = failed = 0
    for job in job_list:
        key = str(job["key"])
        slug = slugify(key)
        png = panels / f"{slug}.png"
        prev = latest.get(key, {})
        if not force and png.is_file() and prev.get("status") == "ok":
            skipped += 1
            continue
        try:
            if str(job.get("key", "")).startswith("ops/") or job.get("src_grtyp"):
                rec = _render_ops_job(job, panels_dir=panels, weights_dir=weights)
            else:
                rec = _render_cross_job(job, panels_dir=panels, weights_dir=weights)
            latest[key] = rec
            _append_manifest(manifest, rec)
            rendered += 1
        except Exception as exc:  # noqa: BLE001
            logger.exception("gallery cross/ops job failed key=%s", key)
            failed += 1
            rec = {
                "key": key,
                "slug": slug,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "method": job.get("method"),
                "kind": job.get("kind"),
            }
            latest[key] = rec
            _append_manifest(manifest, rec)
    return {
        "rendered": rendered,
        "skipped": skipped,
        "failed": failed,
        "keys": [str(j["key"]) for j in job_list],
        "latest": latest,
    }
