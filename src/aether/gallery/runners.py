"""Top-level gallery entry points (combined + synthetic smoke)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

from .cross import gallery_cross_regrids
from .gdps import gallery_gdps_regrids
from .html import _append_manifest, _load_manifest_latest, slugify, write_gallery_html
from .jobs import default_cross_jobs, default_gdps_jobs, default_synthetic_cross_jobs

def gallery_regrids(
    out_dir: Union[str, Path] = "out/regrid_gallery",
    *,
    fst_paths: Optional[Sequence[str]] = None,
    methods: Sequence[str] = ("nearest", "bilinear", "cubic"),
    cross_methods: Sequence[str] = ("bilinear",),
    nomvar: str = "TT",
    force: bool = False,
    html_only: bool = False,
    ncols: int = 2,
    also_legacy_png: bool = True,
    include_gdps: bool = True,
    include_cross: bool = True,
    synthetic_cross: bool = False,
) -> dict:
    """Full gallery: GDPS Z→L + operational U↔Z / U→L / Z→L (catalog FSTs)."""
    out_dir = Path(out_dir)
    html_path = out_dir / "index.html"
    manifest = out_dir / "manifest.jsonl"
    (out_dir / "panels").mkdir(parents=True, exist_ok=True)
    (out_dir / "weights").mkdir(parents=True, exist_ok=True)

    gdps_jobs = (
        default_gdps_jobs(methods=methods, var=nomvar) if include_gdps else []
    )
    if include_cross:
        cross_jobs = (
            default_synthetic_cross_jobs(methods=cross_methods)
            if synthetic_cross
            else default_cross_jobs(methods=cross_methods)
        )
    else:
        cross_jobs = []
    keys = [str(j["key"]) for j in gdps_jobs] + [str(j["key"]) for j in cross_jobs]
    latest = _load_manifest_latest(manifest)

    if html_only:
        write_gallery_html(html_path, keys=keys, latest=latest, ncols=ncols)
        return {
            "html": html_path,
            "out_dir": out_dir,
            "rendered": 0,
            "skipped": 0,
            "failed": 0,
            "keys": keys,
        }

    rendered = skipped = failed = 0
    fst_path = None
    open_s = None

    if include_gdps:
        try:
            gdps = gallery_gdps_regrids(
                out_dir,
                fst_paths=fst_paths,
                jobs=gdps_jobs,
                methods=methods,
                nomvar=nomvar,
                force=force,
                html_only=False,
                ncols=ncols,
                also_legacy_png=also_legacy_png,
            )
            rendered += int(gdps.get("rendered", 0))
            skipped += int(gdps.get("skipped", 0))
            failed += int(gdps.get("failed", 0))
            fst_path = gdps.get("fst")
            open_s = gdps.get("open_s")
            latest = _load_manifest_latest(manifest)
        except FileNotFoundError as exc:
            # No site7 — still emit lacune records so HTML shows the gap
            for job in gdps_jobs:
                key = str(job["key"])
                rec = {
                    "key": key,
                    "slug": slugify(key),
                    "status": "error",
                    "error": str(exc),
                    "method": job.get("method"),
                }
                latest[key] = rec
                _append_manifest(manifest, rec)
                failed += 1

    if include_cross:
        cross = gallery_cross_regrids(
            out_dir,
            jobs=cross_jobs,
            methods=cross_methods,
            force=force,
            latest=latest,
            manifest=manifest,
            synthetic=synthetic_cross,
        )
        rendered += int(cross["rendered"])
        skipped += int(cross["skipped"])
        failed += int(cross["failed"])
        latest = cross["latest"]

    write_gallery_html(html_path, keys=keys, latest=latest, ncols=ncols)
    return {
        "html": html_path,
        "out_dir": out_dir,
        "rendered": rendered,
        "skipped": skipped,
        "failed": failed,
        "keys": keys,
        "fst": fst_path,
        "open_s": open_s,
    }


def gallery_synthetic_smoke(
    out_dir: Union[str, Path] = "out/regrid_gallery_synth",
    *,
    methods: Sequence[str] = ("nearest", "bilinear", "cubic"),
    force: bool = True,
) -> dict:
    """Tiny L→L + E/U↔L gallery for CI (no site7 / boreal-io required)."""
    import numpy as np

    from aether import Regridder, grids
    from aether.grid import Grid
    from aether.viz import plot_regrid_triptych

    out_dir = Path(out_dir)
    panels = out_dir / "panels"
    weights = out_dir / "weights"
    manifest = out_dir / "manifest.jsonl"
    html_path = out_dir / "index.html"
    panels.mkdir(parents=True, exist_ok=True)
    weights.mkdir(parents=True, exist_ok=True)

    lon = np.linspace(-180, 170, 36)
    lat = np.linspace(-90, 90, 19)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    src = Grid(lon2d, lat2d, grtyp="L", x_axis=lon, y_axis=lat)
    field = np.cos(np.deg2rad(lat2d)) * np.sin(np.deg2rad(lon2d))
    dst = grids.global_latlon(dlon=20.0, dlat=20.0)

    keys: List[str] = []
    latest: Dict[str, dict] = _load_manifest_latest(manifest)
    rendered = 0
    for method in methods:
        key = f"synth/L20/{method}"
        keys.append(key)
        slug = slugify(key)
        png = panels / f"{slug}.png"
        if png.is_file() and not force:
            latest[key] = {
                "key": key,
                "status": "ok",
                "png": f"panels/{slug}.png",
                "method": method,
            }
            continue
        t1 = time.perf_counter()
        rg = Regridder(src, dst, method=method, extrap="value")
        t_build = time.perf_counter() - t1
        t2 = time.perf_counter()
        out = rg(field)
        t_apply = time.perf_counter() - t2
        plot_regrid_triptych(
            field,
            out,
            src_grid=src,
            dst_grid=dst,
            timings={"build": t_build, "apply": t_apply},
            sources={"src": "synthetic L 36×19", "dst": "global_latlon(dlon=20)"},
            extra={"var": "analytic", "method": method},
            out=png,
            mesh_stride_src=4,
            mesh_stride_dst=1,
        )
        rec = {
            "key": key,
            "slug": slug,
            "status": "ok",
            "png": f"panels/{slug}.png",
            "method": method,
            "var": "analytic",
            "timing": f"build {t_build:.3f}s · apply {t_apply:.3f}s",
        }
        latest[key] = rec
        _append_manifest(manifest, rec)
        rendered += 1

    cross = gallery_cross_regrids(
        out_dir,
        jobs=default_synthetic_cross_jobs(methods=("bilinear",)),
        methods=("bilinear",),
        force=force,
        latest=latest,
        manifest=manifest,
        synthetic=True,
    )
    keys.extend(cross["keys"])
    latest = cross["latest"]
    rendered += int(cross["rendered"])

    write_gallery_html(
        html_path,
        keys=keys,
        latest=latest,
        ncols=2,
        title="aether synthetic regrid gallery",
    )
    return {
        "html": html_path,
        "out_dir": out_dir,
        "keys": keys,
        "rendered": rendered,
    }
