"""Build unique-grid coverage checklist from fst-classifier all_unique.parquet."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Mapping, Optional, Sequence


def unique_grids_from_parquet(path: Path):
    import pandas as pd

    df = pd.read_parquet(path)
    cols = [c for c in ("grtyp", "ni", "nj", "ig1", "ig2", "ig3", "ig4", "suite") if c in df.columns]
    if "grtyp" not in cols:
        raise ValueError("parquet missing grtyp column")
    g = df[cols].drop_duplicates()
    g = g.sort_values([c for c in ("suite", "grtyp", "ni", "nj") if c in g.columns])
    return g


def write_coverage_matrix(
    grids_df,
    out: Path,
    *,
    target_label: str = "L_global_-180_180",
) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Aether grid coverage checklist",
        "",
        f"Target column: `{target_label}` (standard global lat-lon, lon∈[-180,180]).",
        "",
        "Mark cells when Parquet weights exist for that source → target pair.",
        "",
        f"| # | suite | grtyp | ni | nj | ig1 | ig2 | ig3 | ig4 | → {target_label} |",
        "|---|-------|-------|----|----|-----|-----|-----|-----|---|",
    ]
    for i, row in enumerate(grids_df.itertuples(index=False), start=1):
        suite = getattr(row, "suite", "")
        grtyp = getattr(row, "grtyp", "")
        ni = getattr(row, "ni", "")
        nj = getattr(row, "nj", "")
        ig1 = getattr(row, "ig1", "")
        ig2 = getattr(row, "ig2", "")
        ig3 = getattr(row, "ig3", "")
        ig4 = getattr(row, "ig4", "")
        lines.append(
            f"| {i} | {suite} | {grtyp} | {ni} | {nj} | {ig1} | {ig2} | {ig3} | {ig4} | [ ] |"
        )
    lines.append("")
    lines.append(f"_Generated from {grids_df.shape[0]} unique horizontal grids._")
    out.write_text("\n".join(lines) + "\n")
    return out


def write_type_coverage_matrix(
    out: Path,
    *,
    type_ids: Optional[Sequence[str]] = None,
    latest: Optional[Mapping[str, Mapping]] = None,
    panels_dir: Optional[Path] = None,
    weights_dir: Optional[Path] = None,
    method: str = "bilinear",
) -> Path:
    """NxN type×type checklist; ``[x]`` only when PNG + Parquet both exist and ok."""
    from aether.gallery import slugify
    from aether.ops_catalog import TYPE_REP_IDS

    ids = list(type_ids) if type_ids is not None else list(TYPE_REP_IDS)
    latest = dict(latest or {})
    panels_dir = Path(panels_dir) if panels_dir is not None else None
    weights_dir = Path(weights_dir) if weights_dir is not None else None

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def _cell(src: str, dst: str) -> str:
        if src == dst:
            return "—"
        key = f"types/{src}_to_{dst}/{method}"
        slug = slugify(key)
        rec = latest.get(key, {})
        png_ok = panels_dir is not None and (panels_dir / f"{slug}.png").is_file()
        w_ok = weights_dir is not None and (weights_dir / f"{slug}.parquet").is_file()
        status = str(rec.get("status", ""))
        if status == "ok" and png_ok and w_ok:
            return "[x]"
        if status == "error":
            return "[!]"
        if png_ok or w_ok:
            return "[~]"
        return "[ ]"

    header = "| src \\ dst | " + " | ".join(ids) + " |"
    sep = "|---|" + "|".join(["---"] * len(ids)) + "|"
    lines = [
        "# Aether type×type coverage",
        "",
        "One representative per grid family (global/regional). "
        "Cell is `[x]` only when **both** triptych PNG and weight Parquet exist "
        f"and manifest status is `ok` (method=`{method}`).",
        "",
        "`[ ]` pending · `[~]` partial · `[!]` error · `—` identity",
        "",
        header,
        sep,
    ]
    ok = partial = err = pending = 0
    for src in ids:
        row = [src]
        for dst in ids:
            mark = _cell(src, dst)
            row.append(mark)
            if src == dst:
                continue
            if mark == "[x]":
                ok += 1
            elif mark == "[!]":
                err += 1
            elif mark == "[~]":
                partial += 1
            else:
                pending += 1
        lines.append("| " + " | ".join(row) + " |")
    n_pairs = len(ids) * (len(ids) - 1)
    lines.append("")
    lines.append(
        f"_Types={len(ids)} · pairs={n_pairs} · ok={ok} · partial={partial} · "
        f"error={err} · pending={pending}_"
    )
    out.write_text("\n".join(lines) + "\n")
    return out


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="aether-coverage")
    p.add_argument(
        "--parquet",
        type=Path,
        default=Path("inspiration/fst-classifier-mojo/all_unique.parquet"),
    )
    p.add_argument("--out", type=Path, default=Path("out/grid_coverage.md"))
    p.add_argument("--suite", default=None, help="Optional suite filter (e.g. gdps)")
    p.add_argument(
        "--filter",
        default=None,
        help="Optional product_key substring filter (e.g. g1_gridpt_usr_prog)",
    )
    p.add_argument(
        "--type-matrix",
        action="store_true",
        help="Write type×type coverage md from gallery panels/weights",
    )
    p.add_argument(
        "--gallery-dir",
        type=Path,
        default=Path("out/regrid_gallery"),
        help="Gallery root used with --type-matrix",
    )
    args = p.parse_args(argv)

    if args.type_matrix:
        from aether.gallery import _load_manifest_latest
        from aether.ops_catalog import TYPE_REP_IDS

        gal = Path(args.gallery_dir)
        out = args.out
        if out == Path("out/grid_coverage.md"):
            out = Path("out/grid_coverage_types.md")
        path = write_type_coverage_matrix(
            out,
            type_ids=list(TYPE_REP_IDS),
            latest=_load_manifest_latest(gal / "manifest.jsonl"),
            panels_dir=gal / "panels",
            weights_dir=gal / "weights",
        )
        print(f"wrote {path}")
        return 0

    import pandas as pd

    df = pd.read_parquet(args.parquet)
    if args.suite and "suite" in df.columns:
        df = df[df["suite"].astype(str).str.contains(args.suite, case=False, na=False)]
    if args.filter and "product_key" in df.columns:
        df = df[df["product_key"].astype(str).str.contains(args.filter, case=False, na=False)]
    cols = [c for c in ("grtyp", "ni", "nj", "ig1", "ig2", "ig3", "ig4", "suite") if c in df.columns]
    g = (
        df[cols]
        .drop_duplicates()
        .sort_values([c for c in ("suite", "grtyp", "ni", "nj") if c in cols])
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    path = write_coverage_matrix(g, args.out)
    print(f"wrote {path}  ({len(g)} unique grids)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
