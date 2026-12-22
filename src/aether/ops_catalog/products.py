"""Pick resolvable ops products and source/dest pairs from the parquet catalog."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from aether.ops_catalog.defaults import (
    DEFAULT_CATALOG,
    DEFAULT_OUT_SUITES,
    PREFERRED_PAIRS,
)
from aether.ops_catalog.paths import (
    _checkpoint_index,
    _live_names,
    _product_dirs,
    resolve_product_path,
)


def pick_ops_product(
    grtyp: str,
    *,
    nomvar: Optional[str] = None,
    catalog: Path = DEFAULT_CATALOG,
    out_suites: Path = DEFAULT_OUT_SUITES,
    max_npix: int = 2_500_000,
) -> dict:
    """Pick a resolvable ops product for ``grtyp`` (prefer curated keys, else smallest)."""
    import pandas as pd

    g = str(grtyp).strip().upper()
    index = _checkpoint_index(out_suites)

    for role, pk, nv in PREFERRED_PAIRS:
        if role != g:
            continue
        if nomvar and nv != nomvar:
            continue
        path = resolve_product_path(pk, out_suites=out_suites, index=index)
        if path is None:
            continue
        return {
            "grtyp": g,
            "product_key": pk,
            "nomvar": nv,
            "path": path,
            "source": "preferred",
        }

    cat = Path(catalog)
    if not cat.is_file():
        raise FileNotFoundError(f"catalog missing: {cat}")
    df = pd.read_parquet(cat, columns=["product_key", "nomvar", "grtyp", "ni", "nj"])
    sub = df[df["grtyp"].astype(str).str.strip().str.upper() == g].copy()
    if nomvar:
        sub = sub[sub["nomvar"].astype(str).str.strip() == nomvar]
    else:
        prefer = ("TT", "WH", "P0", "PN", "UU", "GZ")
        sub["_rank"] = (
            sub["nomvar"]
            .astype(str)
            .str.strip()
            .map({n: i for i, n in enumerate(prefer)})
            .fillna(99)
        )
        sub = sub.sort_values(["_rank", "ni", "nj"])
    sub["npix"] = sub["ni"].astype(int) * sub["nj"].astype(int)
    sub = sub[sub["npix"] <= int(max_npix)]
    seen = set()
    for _, row in sub.iterrows():
        pk = str(row["product_key"])
        if pk in seen:
            continue
        seen.add(pk)
        path = resolve_product_path(pk, out_suites=out_suites, index=index)
        if path is None:
            continue
        return {
            "grtyp": g,
            "product_key": pk,
            "nomvar": str(row["nomvar"]).strip(),
            "path": path,
            "ni": int(row["ni"]),
            "nj": int(row["nj"]),
            "source": "catalog",
        }
    raise FileNotFoundError(f"no resolvable ops FST for grtyp={g!r} nomvar={nomvar!r}")


def _match_sibling_path(src_path: Path, dst_meta: dict, index: Dict[str, List[str]]) -> dict:
    """Prefer a dest FST with the same basename as ``src_path`` when available."""
    pk = str(dst_meta["product_key"])
    name = src_path.name
    by_name = _live_names(_product_dirs(pk, index))
    if name in by_name:
        out = dict(dst_meta)
        out["path"] = by_name[name]
        out["source"] = "basename_match"
        return out
    return dst_meta


def pick_ops_pair(
    src_grtyp: str,
    dst_grtyp: str,
    *,
    nomvar: Optional[str] = None,
    catalog: Path = DEFAULT_CATALOG,
    out_suites: Path = DEFAULT_OUT_SUITES,
) -> Tuple[dict, dict]:
    """Resolve one source and one dest ops product (same nomvar / timestamp when possible)."""
    index = _checkpoint_index(out_suites)
    src = pick_ops_product(
        src_grtyp, nomvar=nomvar, catalog=catalog, out_suites=out_suites
    )
    try:
        dst = pick_ops_product(
            dst_grtyp, nomvar=src["nomvar"], catalog=catalog, out_suites=out_suites
        )
    except FileNotFoundError:
        dst = pick_ops_product(
            dst_grtyp, nomvar=nomvar, catalog=catalog, out_suites=out_suites
        )

    # Align to a common basename present under both product dirs (ops rotate FSTs).
    src_names = _live_names(_product_dirs(str(src["product_key"]), index))
    dst_names = _live_names(_product_dirs(str(dst["product_key"]), index))
    common = sorted(
        set(src_names) & set(dst_names),
        key=lambda n: src_names[n].stat().st_size + dst_names[n].stat().st_size,
    )
    if common:
        name = common[0]
        src = dict(src)
        dst = dict(dst)
        src["path"] = src_names[name]
        dst["path"] = dst_names[name]
        src["source"] = "pair_basename"
        dst["source"] = "pair_basename"
        return src, dst

    dst = _match_sibling_path(Path(src["path"]), dst, index)
    return src, dst
