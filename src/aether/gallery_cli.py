"""CLI: resume-safe regrid HTML gallery."""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="aether-gallery",
        description="Render regrid triptych panels + filterable index.html. "
        "Default cross jobs resolve real U/Z FSTs via all_unique.parquet checkpoints.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("out/regrid_gallery"),
        help="Gallery root (panels/, manifest.jsonl, index.html)",
    )
    p.add_argument(
        "--methods",
        default="nearest,bilinear,cubic",
        help="Comma-separated methods for GDPS jobs",
    )
    p.add_argument(
        "--cross-methods",
        default="bilinear",
        help="Methods for ops U↔Z / U→L / Z→L panels",
    )
    p.add_argument("--nomvar", default="TT")
    p.add_argument("--fst", type=Path, default=None, help="Optional FST path (else auto GDPS)")
    p.add_argument("--force", action="store_true", help="Re-render existing ok panels")
    p.add_argument(
        "--html-only",
        action="store_true",
        help="Rebuild index.html from manifest/panels only",
    )
    p.add_argument(
        "--synthetic",
        action="store_true",
        help="L→L + synthetic E/U↔L only (no site7 ops FSTs)",
    )
    p.add_argument(
        "--synthetic-cross",
        action="store_true",
        help="Use synthetic E/U↔L instead of catalog ops U/Z remaps",
    )
    p.add_argument(
        "--gdps-only",
        action="store_true",
        help="Only GDPS Z→L panels (skip cross-grid)",
    )
    p.add_argument(
        "--cross-only",
        action="store_true",
        help="Only U↔Z / U→L / Z→L panels (skip GDPS)",
    )
    p.add_argument(
        "--type-matrix",
        action="store_true",
        help="Type×type remaps (one rep per family) → panels + weights + coverage md",
    )
    p.add_argument(
        "--coverage-md",
        type=Path,
        default=Path("out/grid_coverage_types.md"),
        help="Type×type coverage markdown path (with --type-matrix)",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel type-matrix jobs (ProcessPoolExecutor). "
        "Also reads AETHER_GALLERY_WORKERS when --workers is 1.",
    )
    p.add_argument("--ncols", type=int, default=2)
    args = p.parse_args(argv)

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    cross_methods = [m.strip() for m in args.cross_methods.split(",") if m.strip()]

    if args.synthetic:
        from aether.gallery import gallery_synthetic_smoke

        result = gallery_synthetic_smoke(args.out_dir, methods=methods, force=args.force)
        print(f"synthetic gallery -> {result['html']}  keys={len(result.get('keys', []))}")
        return 0

    if args.type_matrix:
        import os

        from aether.gallery import gallery_type_matrix

        workers = int(args.workers)
        if workers <= 1:
            env_w = os.environ.get("AETHER_GALLERY_WORKERS", "").strip()
            if env_w:
                try:
                    workers = max(1, int(env_w))
                except ValueError:
                    workers = 1
        result = gallery_type_matrix(
            args.out_dir,
            methods=cross_methods,
            force=args.force,
            html_only=args.html_only,
            ncols=args.ncols,
            coverage_md=args.coverage_md,
            workers=workers,
        )
        print(
            f"type-matrix: rendered={result.get('rendered')} "
            f"skipped={result.get('skipped')} failed={result.get('failed')} "
            f"keys={len(result.get('keys', []))} -> {result['html']}"
        )
        if result.get("coverage_md"):
            print(f"coverage: {result['coverage_md']}")
        if result.get("failed") and result.get("rendered", 0) == 0 and not result.get("skipped"):
            return 1
        return 0

    from aether.gallery import gallery_regrids

    fst_paths = [str(args.fst)] if args.fst is not None else None
    result = gallery_regrids(
        args.out_dir,
        fst_paths=fst_paths,
        methods=methods,
        cross_methods=cross_methods,
        nomvar=args.nomvar,
        force=args.force,
        html_only=args.html_only,
        ncols=args.ncols,
        include_gdps=not args.cross_only,
        include_cross=not args.gdps_only,
        synthetic_cross=args.synthetic_cross,
    )
    print(
        f"gallery: rendered={result.get('rendered')} "
        f"skipped={result.get('skipped')} failed={result.get('failed')} "
        f"keys={len(result.get('keys', []))} -> {result['html']}"
    )
    if result.get("failed") and result.get("rendered", 0) == 0 and not result.get("skipped"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
