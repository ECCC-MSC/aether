"""Type×type remapping gallery (panels, weights, coverage)."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from .html import _append_manifest, _load_manifest_latest, slugify, write_gallery_html
from .io import (
    _configure_gallery_backends,
    _field2d,
    _grid_from_ops_ds,
    _open_ops_dataset,
    _pick_field_var,
    _regrid_u_panels,
    _y_panel_from_u,
)
from .jobs import default_type_matrix_jobs
from .synthetic import _synthetic_l_global

logger = logging.getLogger(__name__)

def _write_panelwise_weight_marker(
    path: Path,
    *,
    method: str,
    n_src: int,
    n_dst: int,
    meta: Optional[Mapping[str, Any]] = None,
) -> None:
    """Persist a Parquet marker so U panelwise remaps count as weights-present."""
    import numpy as np

    from aether.weights import Weights

    Weights(
        row=np.array([], dtype=np.int64),
        col=np.array([], dtype=np.int64),
        weight=np.array([], dtype=np.float64),
        n_src=int(n_src),
        n_dst=int(n_dst),
        method=str(method),
        meta={"panelwise_u": True, **dict(meta or {})},
    ).to_parquet(path)


# Per-process type-rep cache (G1). Spawn workers start empty unless seeded.
_TYPE_REP_CACHE: Dict[tuple, Any] = {}
_HEAVY_TYPE_REP_IDS: tuple[str, ...] = ("G_global",)


def _clear_type_rep_cache() -> None:
    """Test helper: drop process-local type-rep cache."""
    _TYPE_REP_CACHE.clear()


def _type_rep_cache_key(rep: Mapping[str, Any], role: str) -> tuple:
    path = rep.get("path")
    path_s = str(Path(path).resolve()) if path else ""
    return (
        str(role),
        path_s,
        str(rep.get("nomvar", "")),
        str(rep.get("grtyp", "")),
        str(rep.get("source", "")),
        str(rep.get("kind", "fst")),
        str(rep.get("id", "")),
    )


def _load_type_rep_grid_field_uncached(rep: Mapping[str, Any]):
    """Return ``(grid, field, var_name, label)`` for a type rep (no cache)."""
    import numpy as np

    kind = str(rep.get("kind", "fst"))
    if kind == "synthetic" or rep.get("path") is None:
        grid, field = _synthetic_l_global()
        return grid, field, "analytic", "aether.grids.global_latlon(dlon=2)"

    path = Path(rep["path"])
    nomvar = str(rep["nomvar"])
    grtyp = str(rep["grtyp"])
    # Geometry-only CI meshes (e.g. libgeoref O/X.fstd): analytic field on axes.
    if str(rep.get("source", "")) == "ci_fallback" or nomvar.upper() == "GRID":
        from aether.fst_io import grid_from_o_fst, grid_from_x_fst

        gt = grtyp.upper()
        if gt == "O":
            grid = grid_from_o_fst(path)
        elif gt == "X":
            grid = grid_from_x_fst(path)
        else:
            ds = _open_ops_dataset(path, "TT", prefer_grtyp=grtyp)
            grid = _grid_from_ops_ds(ds, path=path)
        field = np.cos(np.deg2rad(grid.lat)) * np.sin(np.deg2rad(grid.lon))
        label = f"{rep['product_key']} ({path})"
        return grid, field, "analytic", label

    ds = _open_ops_dataset(path, nomvar, prefer_grtyp=grtyp)
    var = _pick_field_var(ds, nomvar)
    grid = _grid_from_ops_ds(ds, path=path)
    if grid.grtyp == "U" and "yin_ny" not in grid.attrs and "rotated_pole_yin" in ds:
        grid.attrs["yin_ny"] = int(
            ds["rotated_pole_yin"].attrs.get("fst_y_slice_stop", grid.ny // 2)
        )
    field = _field2d(ds, var)
    label = f"{rep['product_key']} ({path})"
    return grid, field, var, label


def _materialize_type_rep(rep: Mapping[str, Any]) -> None:
    """Open once (if needed); store both ``field`` and ``grid_only`` entries."""
    import numpy as np

    field_key = _type_rep_cache_key(rep, "field")
    grid_key = _type_rep_cache_key(rep, "grid_only")
    if field_key in _TYPE_REP_CACHE and grid_key in _TYPE_REP_CACHE:
        return

    grid, field, var, label = _load_type_rep_grid_field_uncached(rep)
    field_c = np.ascontiguousarray(field, dtype=np.float64)
    kind = str(rep.get("kind", "fst"))
    nomvar = str(rep.get("nomvar", ""))
    is_synth = kind == "synthetic" or rep.get("path") is None
    is_ci = str(rep.get("source", "")) == "ci_fallback" or nomvar.upper() == "GRID"
    # Dest mask: ops FST field (e.g. ocean-only); CI/synthetic → no mask.
    mask_c = None if (is_synth or is_ci) else field_c.copy()
    _TYPE_REP_CACHE[field_key] = (grid, field_c, var, label)
    _TYPE_REP_CACHE[grid_key] = (grid, mask_c, label)


def _get_type_rep_field(rep: Mapping[str, Any]):
    """Cached ``(grid, field, var_name, label)``; field is a writable copy."""
    _materialize_type_rep(rep)
    grid, field, var, label = _TYPE_REP_CACHE[_type_rep_cache_key(rep, "field")]
    return grid, field.copy(), var, label


def _get_type_rep_grid_only(rep: Mapping[str, Any]):
    """Cached ``(grid, dest_mask_or_None, label)``; mask is a writable copy."""
    _materialize_type_rep(rep)
    grid, mask, label = _TYPE_REP_CACHE[_type_rep_cache_key(rep, "grid_only")]
    if mask is None:
        return grid, None, label
    return grid, mask.copy(), label


def _preload_type_rep_seed(reps: Mapping[str, Mapping[str, Any]]) -> dict:
    """Parent: materialize heavy reps once; return picklable cache seed."""
    seed: dict = {}
    for tid in _HEAVY_TYPE_REP_IDS:
        meta = reps.get(tid)
        if meta is None:
            continue
        print(f"[type-matrix] preloading heavy type-rep {tid} …", flush=True)
        t0 = time.perf_counter()
        _materialize_type_rep(meta)
        for role in ("field", "grid_only"):
            key = _type_rep_cache_key(meta, role)
            if key in _TYPE_REP_CACHE:
                seed[key] = _TYPE_REP_CACHE[key]
        print(
            f"[type-matrix] preloaded {tid} in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
    return seed


# Back-compat aliases (tests / callers may still use these names).
def _load_type_rep_grid_field(rep: Mapping[str, Any]):
    return _get_type_rep_field(rep)


def _load_type_rep_grid_only(rep: Mapping[str, Any]):
    """Dest geometry + optional finite mask (no Dataset)."""
    return _get_type_rep_grid_only(rep)


def _render_type_job(
    job: Mapping[str, Any],
    *,
    panels_dir: Path,
    weights_dir: Path,
    reps: Mapping[str, Mapping[str, Any]],
) -> dict:
    """Regrid one type→type pair; write triptych + weight Parquet."""
    import numpy as np

    from aether import Regridder
    from aether.viz import plot_regrid_triptych

    _configure_gallery_backends()

    key = str(job["key"])
    slug = slugify(key)
    method = str(job["method"])
    kind = str(job["kind"])
    src_id = str(job["src_type"])
    dst_id = str(job["dst_type"])
    png = panels_dir / f"{slug}.png"
    wpath = weights_dir / f"{slug}.parquet"

    if src_id not in reps:
        raise FileNotFoundError(f"missing type rep: {src_id}")
    if dst_id not in reps:
        raise FileNotFoundError(f"missing type rep: {dst_id}")
    src_rep = reps[src_id]
    dst_rep = reps[dst_id]

    t0 = time.perf_counter()
    src, field, var, src_label = _get_type_rep_field(src_rep)
    dst, dest_mask, dst_label = _get_type_rep_grid_only(dst_rep)
    t_open = time.perf_counter() - t0

    t_build = 0.0
    t_apply = 0.0
    panelwise = False
    if src.grtyp == "U" and src.attrs.get("yin_ny"):
        stage_timings: dict = {}
        out = _regrid_u_panels(
            src, field, dst, method=method, timings=stage_timings
        )
        t_build += stage_timings["build"]
        t_apply += stage_timings["apply"]
        rg_in, rg_out = src, dst
        panelwise = True
        t1 = time.perf_counter()
        _write_panelwise_weight_marker(
            wpath,
            method=method,
            n_src=src.nx * src.ny,
            n_dst=dst.nx * dst.ny,
            meta={"src_type": src_id, "dst_type": dst_id},
        )
        t_build += time.perf_counter() - t1
    elif dst.grtyp == "U" and dst.attrs.get("yin_ny"):
        t1 = time.perf_counter()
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
        rg_yin = Regridder(src, yin_dst, method=method, extrap="undef")
        rg_yang = Regridder(src, yang_dst, method=method, extrap="undef")
        t_build += time.perf_counter() - t1
        t1 = time.perf_counter()
        out_yin = rg_yin(field)
        out_yang = rg_yang(field)
        out = np.concatenate([out_yin, out_yang], axis=0)
        t_apply += time.perf_counter() - t1
        rg_in, rg_out = src, dst
        panelwise = True
        t1 = time.perf_counter()
        _write_panelwise_weight_marker(
            wpath,
            method=method,
            n_src=src.nx * src.ny,
            n_dst=dst.nx * dst.ny,
            meta={"src_type": src_id, "dst_type": dst_id, "dst_u_panels": True},
        )
        t_build += time.perf_counter() - t1
    else:
        t1 = time.perf_counter()
        rg = Regridder(src, dst, method=method, filename=wpath, extrap="undef")
        t_build += time.perf_counter() - t1
        t1 = time.perf_counter()
        out = rg(field)
        t_apply += time.perf_counter() - t1
        rg_in, rg_out = rg.grid_in, rg.grid_out

    t1 = time.perf_counter()
    if dest_mask is not None:
        try:
            if dest_mask.shape == out.shape:
                out = np.where(np.isfinite(dest_mask), out, np.nan)
        except (ValueError, TypeError):
            pass
    t_apply += time.perf_counter() - t1

    t1 = time.perf_counter()
    plot_regrid_triptych(
        field,
        out,
        src_grid=rg_in,
        dst_grid=rg_out,
        timings={"open": t_open, "build": t_build, "apply": t_apply},
        sources={"src": src_label, "dst": dst_label},
        extra={
            "var": var,
            "nomvar": src_rep.get("nomvar"),
            "method": method,
            "remap": kind,
            "src_type": src_id,
            "dst_type": dst_id,
        },
        out=png,
        mesh_stride_src=40 if src.nx * src.ny > 200_000 else 12,
        mesh_stride_dst=40 if dst.nx * dst.ny > 200_000 else 12,
    )
    t_plot = time.perf_counter() - t1
    return {
        "key": key,
        "slug": slug,
        "status": "ok",
        "png": f"panels/{slug}.png",
        "weights": f"weights/{slug}.parquet",
        "method": method,
        "var": var,
        "kind": kind,
        "src_type": src_id,
        "dst_type": dst_id,
        "src_product": src_rep.get("product_key"),
        "dst_product": dst_rep.get("product_key"),
        "panelwise": panelwise,
        "timing": (
            f"open {t_open:.2f}s · build {t_build:.3f}s · "
            f"apply {t_apply:.3f}s · plot {t_plot:.3f}s"
        ),
        "open_s": t_open,
        "build_s": t_build,
        "apply_s": t_apply,
        "plot_s": t_plot,
    }


def _pool_init(seed: Optional[dict] = None) -> None:
    """Child process setup: headless plotting, no nested thread oversubscription.

    Each job already parallelizes internally (KD queries, Mojo). With N worker
    processes on the same box, letting every child grab all cores thrashes the
    machine, so children run single-threaded libraries.

    ``seed`` (G1) is a picklable ``_TYPE_REP_CACHE`` fragment from the parent
    (heavy reps such as ``G_global``) so children skip FST re-opens.
    """
    import os

    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ["AETHER_KD_WORKERS"] = "1"
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[var] = "1"
    if seed:
        _TYPE_REP_CACHE.update(seed)


def _type_job_worker(payload: Mapping[str, Any]) -> dict:
    """Render one type×type job with Mojo CSR apply."""
    os.environ.setdefault("MPLBACKEND", "Agg")
    _configure_gallery_backends()

    job = dict(payload["job"])
    panels_dir = Path(payload["panels_dir"])
    weights_dir = Path(payload["weights_dir"])
    reps = {
        tid: {**meta, "path": Path(meta["path"]) if meta.get("path") else None}
        for tid, meta in dict(payload["reps"]).items()
    }
    key = str(job["key"])
    slug = slugify(key)
    try:
        return _render_type_job(
            job, panels_dir=panels_dir, weights_dir=weights_dir, reps=reps
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("type-matrix worker failed key=%s", key)
        return {
            "key": key,
            "slug": slug,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "method": job.get("method"),
            "kind": job.get("kind"),
            "src_type": job.get("src_type"),
            "dst_type": job.get("dst_type"),
        }


def gallery_type_matrix(
    out_dir: Union[str, Path] = "out/regrid_gallery",
    *,
    methods: Sequence[str] = ("bilinear",),
    type_ids: Optional[Sequence[str]] = None,
    force: bool = False,
    html_only: bool = False,
    ncols: int = 2,
    coverage_md: Optional[Union[str, Path]] = "out/grid_coverage_types.md",
    workers: int = 1,
) -> dict:
    """Resume-safe type×type remaps → panels + weights + coverage markdown.

    ``workers > 1`` (or ``AETHER_GALLERY_WORKERS``) runs jobs via
    :class:`~concurrent.futures.ProcessPoolExecutor`.
    """
    import os
    from concurrent.futures import ProcessPoolExecutor

    from aether.coverage_cli import write_type_coverage_matrix
    from aether.ops_catalog import TYPE_REP_IDS, pick_all_type_reps

    n_workers = int(workers) if workers and int(workers) > 0 else 1
    if n_workers <= 1:
        env_w = os.environ.get("AETHER_GALLERY_WORKERS", "").strip()
        if env_w:
            try:
                n_workers = max(1, int(env_w))
            except ValueError:
                n_workers = 1

    out_dir = Path(out_dir)
    panels = out_dir / "panels"
    weights = out_dir / "weights"
    manifest = out_dir / "manifest.jsonl"
    html_path = out_dir / "index.html"
    panels.mkdir(parents=True, exist_ok=True)
    weights.mkdir(parents=True, exist_ok=True)

    ids = list(type_ids) if type_ids is not None else list(TYPE_REP_IDS)
    job_list = default_type_matrix_jobs(methods=methods, type_ids=ids)
    keys = [str(j["key"]) for j in job_list]
    latest = _load_manifest_latest(manifest)

    if html_only:
        write_gallery_html(html_path, keys=keys, latest=latest, ncols=ncols)
        if coverage_md is not None:
            write_type_coverage_matrix(
                Path(coverage_md),
                type_ids=ids,
                latest=latest,
                panels_dir=panels,
                weights_dir=weights,
            )
        return {
            "html": html_path,
            "out_dir": out_dir,
            "rendered": 0,
            "skipped": 0,
            "failed": 0,
            "keys": keys,
        }

    print(f"[type-matrix] resolving {len(ids)} type reps …", flush=True)
    t_reps = time.perf_counter()
    reps = pick_all_type_reps(type_ids=tuple(ids))
    print(
        f"[type-matrix] reps ready ({len(reps)}/{len(ids)}) in "
        f"{time.perf_counter() - t_reps:.1f}s · jobs={len(job_list)}",
        flush=True,
    )
    missing = [t for t in ids if t not in reps]
    if missing:
        print(
            f"[type-matrix] missing reps (will fail related jobs): {missing}",
            flush=True,
        )

    pending: List[Mapping[str, Any]] = []
    rendered = skipped = failed = 0
    for job in job_list:
        key = str(job["key"])
        slug = slugify(key)
        png = panels / f"{slug}.png"
        wpath = weights / f"{slug}.parquet"
        prev = latest.get(key, {})
        if (
            not force
            and png.is_file()
            and wpath.is_file()
            and prev.get("status") == "ok"
        ):
            skipped += 1
            continue
        pending.append(job)

    print(
        f"[type-matrix] skip={skipped} · to_run={len(pending)} "
        f"(workers={n_workers})",
        flush=True,
    )

    seed: dict = {}
    if pending:
        seed = _preload_type_rep_seed(reps)

    def _consume(rec: dict, *, index: int, total: int) -> None:
        nonlocal rendered, failed
        key = str(rec["key"])
        latest[key] = rec
        _append_manifest(manifest, rec)
        if rec.get("status") == "ok":
            rendered += 1
            timing = rec.get("timing", "")
            print(
                f"[type-matrix] [{index}/{total}] ok  {key}  {timing}",
                flush=True,
            )
        else:
            failed += 1
            err = str(rec.get("error", ""))[:160]
            print(
                f"[type-matrix] [{index}/{total}] FAIL {key}  {err}",
                flush=True,
            )

    t0 = time.perf_counter()
    total = len(pending)
    if total == 0:
        print("[type-matrix] nothing to render", flush=True)
    else:
        reps_payload = {
            tid: {
                **{k: v for k, v in meta.items() if k != "path"},
                "path": str(meta["path"]) if meta.get("path") is not None else None,
            }
            for tid, meta in reps.items()
        }
        payloads = [
            {
                "job": job,
                "panels_dir": str(panels),
                "weights_dir": str(weights),
                "reps": reps_payload,
            }
            for job in pending
        ]
        if n_workers <= 1 or total == 1:
            _pool_init(seed)
            for i, payload in enumerate(payloads, start=1):
                key = str(payload["job"]["key"])
                print(f"[type-matrix] [{i}/{total}] start {key}", flush=True)
                t_job = time.perf_counter()
                rec = _type_job_worker(payload)
                _consume(rec, index=i, total=total)
                print(
                    f"[type-matrix] [{i}/{total}] done {key} "
                    f"({time.perf_counter() - t_job:.1f}s) "
                    f"· ok={rendered} fail={failed}",
                    flush=True,
                )
        else:
            # 'spawn', not the default 'fork': reps resolution already loaded
            # boreal-io / librmn / HDF5 in this process, and forking that state
            # deadlocks children on locks whose owning threads do not survive.
            import multiprocessing as mp
            from concurrent.futures import FIRST_COMPLETED, wait

            ctx = mp.get_context("spawn")
            done = 0
            with ProcessPoolExecutor(
                max_workers=n_workers,
                mp_context=ctx,
                initializer=_pool_init,
                initargs=(seed,),
            ) as pool:
                futures = {
                    pool.submit(_type_job_worker, p): str(p["job"]["key"])
                    for p in payloads
                }
                print(
                    f"[type-matrix] submitted {len(futures)} jobs to "
                    f"{n_workers} spawn workers (AETHER_KD_WORKERS=1 per child)",
                    flush=True,
                )
                waiting = set(futures)
                last_beat = time.perf_counter()
                while waiting:
                    finished, waiting = wait(
                        waiting, timeout=30.0, return_when=FIRST_COMPLETED
                    )
                    for fut in finished:
                        done += 1
                        key = futures[fut]
                        try:
                            rec = fut.result()
                        except Exception as exc:  # noqa: BLE001 — worker crash
                            logger.exception("type-matrix future failed key=%s", key)
                            rec = {
                                "key": key,
                                "slug": slugify(key),
                                "status": "error",
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        _consume(rec, index=done, total=total)
                    now = time.perf_counter()
                    if waiting and now - last_beat >= 30.0:
                        last_beat = now
                        print(
                            f"[type-matrix] … {done}/{total} done · "
                            f"{len(waiting)} in flight · {now - t0:.0f}s elapsed",
                            flush=True,
                        )

    print(
        f"[type-matrix] finished in {time.perf_counter() - t0:.1f}s · "
        f"rendered={rendered} skipped={skipped} failed={failed}",
        flush=True,
    )
    write_gallery_html(html_path, keys=keys, latest=latest, ncols=ncols)
    cov_path = None
    if coverage_md is not None:
        cov_path = write_type_coverage_matrix(
            Path(coverage_md),
            type_ids=ids,
            latest=latest,
            panels_dir=panels,
            weights_dir=weights,
        )
        print(f"[type-matrix] wrote {cov_path}", flush=True)
    return {
        "html": html_path,
        "out_dir": out_dir,
        "rendered": rendered,
        "skipped": skipped,
        "failed": failed,
        "keys": keys,
        "reps": {
            k: {kk: str(vv) if kk == "path" else vv for kk, vv in v.items()}
            for k, v in reps.items()
        },
        "coverage_md": str(cov_path) if cov_path else None,
    }
