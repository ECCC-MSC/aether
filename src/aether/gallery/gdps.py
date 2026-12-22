"""GDPS → global-L gallery panels."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

from .html import _append_manifest, _load_manifest_latest, slugify, write_gallery_html
from .io import _pick_var, find_gdps_pres
from .jobs import default_gdps_jobs

logger = logging.getLogger(__name__)

def _render_triptych_job(
    job: Mapping[str, Any],
    *,
    ds,
    fst_path: str,
    panels_dir: Path,
    weights_dir: Path,
    open_s: float,
    mesh_stride_src: int = 40,
    mesh_stride_dst: int = 20,
) -> dict:
    """Regrid + write one triptych PNG; return manifest record."""
    from aether import Regridder, grids
    from aether.viz import plot_regrid_triptych

    key = str(job["key"])
    slug = slugify(key)
    method = str(job["method"])
    var = _pick_var(ds, job.get("var"))
    dlon = float(job["dlon"])
    dlat = float(job["dlat"])
    png = panels_dir / f"{slug}.png"
    wpath = weights_dir / f"{slug}.parquet"

    dst = grids.global_latlon(dlon=dlon, dlat=dlat)
    t1 = time.perf_counter()
    rg = Regridder(ds, dst, method=method, filename=wpath, extrap="undef")
    t_build = time.perf_counter() - t1
    t2 = time.perf_counter()
    out = rg(ds[[var]])
    t_apply = time.perf_counter() - t2

    plot_regrid_triptych(
        ds[var],
        out[var],
        src_grid=rg.grid_in,
        dst_grid=dst,
        timings={"open": open_s, "build": t_build, "apply": t_apply},
        sources={
            "src": fst_path,
            "dst": f"aether.grids.global_latlon(dlon={dlon}, dlat={dlat}, lon∈[-180,180])",
        },
        extra={"var": var, "method": method, "dest": str(job.get("dest_id", ""))},
        out=png,
        mesh_stride_src=mesh_stride_src,
        mesh_stride_dst=mesh_stride_dst,
    )
    return {
        "key": key,
        "slug": slug,
        "status": "ok",
        "png": f"panels/{slug}.png",
        "method": method,
        "var": var,
        "dest_id": job.get("dest_id"),
        "timing": f"open {open_s:.2f}s · build {t_build:.3f}s · apply {t_apply:.3f}s",
        "open_s": open_s,
        "build_s": t_build,
        "apply_s": t_apply,
        "fst": fst_path,
    }


def gallery_gdps_regrids(
    out_dir: Union[str, Path] = "out/regrid_gallery",
    *,
    fst_paths: Optional[Sequence[str]] = None,
    jobs: Optional[Sequence[Mapping[str, Any]]] = None,
    methods: Sequence[str] = ("nearest", "bilinear", "cubic"),
    nomvar: str = "TT",
    force: bool = False,
    html_only: bool = False,
    ncols: int = 2,
    also_legacy_png: bool = True,
) -> dict:
    """Render GDPS → global-L triptychs into a resume-safe HTML gallery.

    Returns paths and counts. Skips existing ok panels unless ``force``.
    """
    out_dir = Path(out_dir)
    panels = out_dir / "panels"
    weights = out_dir / "weights"
    manifest = out_dir / "manifest.jsonl"
    html_path = out_dir / "index.html"
    panels.mkdir(parents=True, exist_ok=True)
    weights.mkdir(parents=True, exist_ok=True)

    job_list = list(jobs) if jobs is not None else default_gdps_jobs(methods=methods, var=nomvar)
    keys = [str(j["key"]) for j in job_list]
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

    if fst_paths is None:
        fst_paths = find_gdps_pres(limit=1)
    if not fst_paths:
        raise FileNotFoundError("no GDPS g1 prog/pres FST found under local-path")

    from boreal.io import open_fst

    from aether.fst_io import pick_open_dataset

    fst_path = str(fst_paths[0])
    t0 = time.perf_counter()
    datasets = open_fst([fst_path], prefer_mojo=True, nomvars=[nomvar], chunks=False)
    open_s = time.perf_counter() - t0
    if not datasets:
        raise RuntimeError(f"open_fst returned empty for {fst_path}")
    ds = pick_open_dataset(datasets)

    rendered = 0
    skipped = 0
    failed = 0
    for job in job_list:
        key = str(job["key"])
        slug = slugify(key)
        png = panels / f"{slug}.png"
        prev = latest.get(key, {})
        if not force and png.is_file() and prev.get("status") == "ok":
            skipped += 1
            continue
        try:
            rec = _render_triptych_job(
                job,
                ds=ds,
                fst_path=fst_path,
                panels_dir=panels,
                weights_dir=weights,
                open_s=open_s,
            )
            latest[key] = rec
            _append_manifest(manifest, rec)
            rendered += 1
            # Keep familiar single-file path for the bilinear 1° case
            if also_legacy_png and key.endswith("/bilinear/L1deg") and png.is_file():
                legacy = Path("out/gdps_g1_triptych.png")
                legacy.parent.mkdir(parents=True, exist_ok=True)
                legacy.write_bytes(png.read_bytes())
        except Exception as exc:  # noqa: BLE001 — record lacune, keep going
            logger.exception("gallery panel failed key=%s", key)
            failed += 1
            rec = {
                "key": key,
                "slug": slug,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "method": job.get("method"),
                "var": job.get("var"),
                "fst": fst_path,
            }
            latest[key] = rec
            _append_manifest(manifest, rec)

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
