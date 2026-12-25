"""CLI for building, verifying, publishing, and inspecting ``.aetherpack`` DBs.

Subcommands::

    aether-weights build --matrix matrix.yaml --out-dir stage [--shard 0/4]
    aether-weights publish --stage stage --db /path/to/aether_weights
    aether-weights verify --db /path/to/aether_weights [--verify-crc] [--sample 5]
    aether-weights harvest-misses --miss-dir /path/to/misses [--db ...] [--min-count 1]
    aether-weights inspect --db /path/to/aether_weights [--json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from aether.build import build_weights
from aether.grid import Grid, grids
from aether.grids.u import build_u_panel_cache
from aether.store.catalog import (
    GRIDS_PACK_FILENAME,
    StoreCatalog,
    resolve_release_dir,
    write_release,
)
from aether.store.identity import (
    WEIGHT_ALGO_EPOCH,
    algo_family_for,
    current_algo_epoch,
    grid_id,
    u_panel_content_hash,
    weight_key,
    weights_content_hash,
)
from aether.store.pack import PackReader, PackWriter


def _polar_stereo_n_preset(
    ni: int = 180,
    nj: int = 180,
    pi: float = 90.5,
    pj: float = 90.5,
    d60: float = 50_000.0,
    dgrw: float = 21.0,
) -> Grid:
    from aether.rpn_grids import _ps_llfxy

    ii = np.arange(1, ni + 1, dtype=np.float64)
    jj = np.arange(1, nj + 1, dtype=np.float64)
    i2d, j2d = np.meshgrid(ii, jj, indexing="xy")
    lat, lon = _ps_llfxy(i2d - pi, j2d - pj, d60, dgrw, 1)
    return Grid(
        lon,
        lat,
        grtyp="N",
        attrs={"ps_pi": pi, "ps_pj": pj, "ps_d60": d60, "ps_dlon": dgrw},
    )


PRESET_GRIDS: dict[str, Callable[[], Grid]] = {
    "latlon_0.25": lambda: grids.global_latlon(lon_min=0.0, lon_max=360.0, dlon=0.25, dlat=0.25),
    "latlon_0.25_pm180": lambda: grids.global_latlon(lon_min=-180.0, lon_max=180.0, dlon=0.25, dlat=0.25),
    "latlon_0.10": lambda: grids.global_latlon(lon_min=0.0, lon_max=360.0, dlon=0.10, dlat=0.10),
    "latlon_0.50": lambda: grids.global_latlon(lon_min=0.0, lon_max=360.0, dlon=0.50, dlat=0.50),
    "latlon_1.00": lambda: grids.global_latlon(lon_min=0.0, lon_max=360.0, dlon=1.00, dlat=1.00),
    "polar_stereo_n_50km": _polar_stereo_n_preset,
}


def resolve_preset_grid(name: str) -> Grid:
    key = str(name).strip()
    if key not in PRESET_GRIDS:
        known = ", ".join(sorted(PRESET_GRIDS))
        raise ValueError(f"unknown preset grid {name!r}; known: {known}")
    return PRESET_GRIDS[key]()


def _load_matrix(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return dict(json.loads(text))
    try:
        import yaml  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(f"PyYAML is required to read {path}; install pyyaml or pass a .json matrix") from exc
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"matrix file {path} must define a mapping at top level")
    return dict(data)


def _pick_latest_file(spec: dict[str, Any]) -> Path:
    """Resolve an exact ``path`` or pick the latest file in ``dir`` matching ``pattern``."""
    if spec.get("path"):
        p = Path(str(spec["path"]))
        if not p.is_file():
            raise FileNotFoundError(f"grid file not found: {p}")
        return p
    if spec.get("dir"):
        d = Path(str(spec["dir"]))
        if not d.is_dir():
            raise FileNotFoundError(f"grid dir not found: {d}")
        pat = str(spec.get("pattern", "*"))
        files = sorted(f for f in d.glob(pat) if f.is_file())
        if not files:
            raise FileNotFoundError(f"no files matching {pat!r} under {d}")
        return files[-1]
    raise ValueError(f"grid spec requires 'path' or 'dir': {spec!r}")


def _resolve_grid_spec(
    spec: Any,
    *,
    catalog_path: Path | None = None,
    ops_suites_path: Path | None = None,
) -> Grid:
    if isinstance(spec, str):
        return resolve_preset_grid(spec)
    if not isinstance(spec, dict):
        raise ValueError(f"unsupported grid spec: {spec!r}")
    gtype = str(spec.get("type", "")).strip().lower()
    if gtype == "preset":
        return resolve_preset_grid(str(spec["name"]))
    if gtype == "global_latlon":
        return grids.global_latlon(
            lon_min=float(spec.get("lon_min", -180.0)),
            lon_max=float(spec.get("lon_max", 180.0)),
            lat_min=float(spec.get("lat_min", -90.0)),
            lat_max=float(spec.get("lat_max", 90.0)),
            dlon=float(spec["dlon"]),
            dlat=float(spec["dlat"]),
        )
    if gtype == "polar_stereo_n":
        return _polar_stereo_n_preset(
            ni=int(spec.get("ni", 180)),
            nj=int(spec.get("nj", 180)),
            pi=float(spec.get("pi", 90.5)),
            pj=float(spec.get("pj", 90.5)),
            d60=float(spec.get("d60", 50_000.0)),
            dgrw=float(spec.get("dgrw", 21.0)),
        )
    if gtype == "stacked_u":
        from aether.rpn_grids import rotated_egrid_to_lonlat

        yin_pole = tuple(float(v) for v in spec["yin_pole"])
        yang_pole = tuple(float(v) for v in spec["yang_pole"])
        ax = np.linspace(float(spec["ax_min"]), float(spec["ax_max"]), int(spec["ni"]))
        ay = np.linspace(float(spec["ay_min"]), float(spec["ay_max"]), int(spec["nj"]))
        yin_lat, yin_lon = rotated_egrid_to_lonlat(*yin_pole, ay, ax)
        yang_lat, yang_lon = rotated_egrid_to_lonlat(*yang_pole, ay, ax)
        return Grid(
            np.concatenate([yin_lon, yang_lon], axis=0),
            np.concatenate([yin_lat, yang_lat], axis=0),
            grtyp="U",
            attrs={
                "subgrids": 2,
                "yin_ny": int(yin_lon.shape[0]),
                "yin_pole": yin_pole,
                "yang_pole": yang_pole,
            },
        )
    if gtype == "fst":
        from aether.fst_io import grids_from_fst

        fst_path = _pick_latest_file(spec)
        found = grids_from_fst(fst_path)
        if not found:
            raise FileNotFoundError(f"no grids found in FST: {fst_path}")
        idx = int(spec.get("index", 0))
        return found[idx]
    if gtype == "fst_dataset":
        import boreal.io as bio  # type: ignore[import-not-found]

        fst_path = _pick_latest_file(spec)
        nomvar = str(spec.get("nomvar", "TT")).strip()
        dsets = list(bio.open_fst([str(fst_path)], vars=[nomvar], chunks="record"))
        if not dsets:
            raise FileNotFoundError(f"variable {nomvar!r} not found in FST: {fst_path}")
        return Grid.from_dataset(dsets[0])
    if gtype in ("netcdf", "zarr"):
        import xarray as xr

        ds = xr.open_zarr(spec["path"]) if gtype == "zarr" else xr.open_dataset(spec["path"])
        try:
            return Grid.from_dataset(
                ds,
                lon_name=spec.get("lon_name"),
                lat_name=spec.get("lat_name"),
            )
        finally:
            ds.close()
    if gtype == "ops_catalog":
        # Lazy import keeps core package free of ops_catalog.
        from aether.fst_io import grids_from_fst
        from aether.ops_catalog.products import pick_ops_product

        kw: dict[str, Any] = {"grtyp": str(spec["grtyp"])}
        if spec.get("nomvar"):
            kw["nomvar"] = str(spec["nomvar"])
        if catalog_path is not None:
            kw["catalog"] = catalog_path
        if ops_suites_path is not None:
            kw["out_suites"] = ops_suites_path
        meta = pick_ops_product(**kw)
        found = grids_from_fst(Path(meta["path"]))
        if not found:
            raise FileNotFoundError(f"no grid found in ops FST: {meta['path']}")
        return found[0]
    raise ValueError(f"unknown grid spec type: {gtype!r}")


def _parse_shard(raw: str | None) -> tuple[int, int]:
    if not raw:
        return 0, 1
    parts = raw.split("/", 1)
    if len(parts) != 2:
        raise ValueError(f"invalid --shard {raw!r}; expected K/N (0-based)")
    k, n = int(parts[0]), int(parts[1])
    if n < 1 or k < 0 or k >= n:
        raise ValueError(f"invalid --shard {raw!r}; require 0 <= K < N")
    return k, n


def _is_u_panel_grid(grid: Grid) -> bool:
    yin_ny = grid.attrs.get("yin_ny")
    return str(grid.grtyp).strip().upper() == "U" and yin_ny is not None and 0 < int(yin_ny) < int(grid.ny)


def _cmd_build(args: argparse.Namespace) -> int:
    matrix = _load_matrix(Path(args.matrix))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_k, shard_n = _parse_shard(args.shard)
    catalog_path = Path(args.catalog) if args.catalog else None
    ops_suites_path = Path(args.ops_suites) if args.ops_suites else None

    default_methods = [str(m) for m in matrix.get("methods", ["bilinear", "nearest"])]
    default_extrap = str(matrix.get("extrap", "undef"))
    default_far_gate = bool(matrix.get("far_gate", True))
    default_uv_angles = bool(matrix.get("uv_angles", False))

    resolved_grids: dict[str, Grid] = {}
    grid_by_id: dict[str, Grid] = {}
    aliases_by_id: dict[str, list[str]] = defaultdict(list)

    def _get_grid(name: str, spec_map: dict[str, Any]) -> tuple[str, Grid]:
        if name in resolved_grids:
            g = resolved_grids[name]
            return grid_id(g), g
        if name in spec_map:
            g = _resolve_grid_spec(
                spec_map[name],
                catalog_path=catalog_path,
                ops_suites_path=ops_suites_path,
            )
        else:
            g = resolve_preset_grid(name)
        gid = grid_id(g)
        resolved_grids[name] = g
        grid_by_id[gid] = g
        if name not in aliases_by_id[gid]:
            aliases_by_id[gid].append(name)
        return gid, g

    sources_map = dict(matrix.get("sources") or {})
    targets_map = dict(matrix.get("targets") or {})
    all_specs = {**targets_map, **sources_map}

    jobs: list[dict[str, Any]] = []
    raw_pairs = matrix.get("pairs")
    if raw_pairs:
        for item in raw_pairs:
            src_name = str(item["src"])
            dst_name = str(item["dst"])
            methods = [str(m) for m in item.get("methods", default_methods)]
            extrap = str(item.get("extrap", default_extrap))
            far_gate = bool(item.get("far_gate", default_far_gate))
            uv_angles = bool(item.get("uv_angles", default_uv_angles))
            for m in methods:
                jobs.append(
                    {
                        "src_name": src_name,
                        "dst_name": dst_name,
                        "method": m,
                        "extrap": extrap,
                        "far_gate": far_gate,
                        "uv_angles": uv_angles,
                    }
                )
    else:
        for src_name in sources_map:
            for dst_name in targets_map:
                if src_name == dst_name:
                    continue
                for m in default_methods:
                    jobs.append(
                        {
                            "src_name": src_name,
                            "dst_name": dst_name,
                            "method": m,
                            "extrap": default_extrap,
                            "far_gate": default_far_gate,
                            "uv_angles": default_uv_angles,
                        }
                    )

    # Deterministic shard assignment by job signature hash.
    selected: list[dict[str, Any]] = []
    for job in jobs:
        sig = f"{job['src_name']}|{job['dst_name']}|{job['method']}|{job['extrap']}|{int(job['far_gate'])}"
        h = int(hashlib.blake2b(sig.encode("utf-8"), digest_size=4).hexdigest(), 16)
        if h % shard_n == shard_k:
            selected.append(job)

    pack_name = args.pack_name or (
        f"weights_shard{shard_k}of{shard_n}.aetherpack" if shard_n > 1 else "weights.aetherpack"
    )
    if not pack_name.endswith(".aetherpack"):
        pack_name += ".aetherpack"
    pack_path = out_dir / pack_name

    written = 0
    seen_keys: set[str] = set()
    used_grid_ids: set[str] = set()
    with PackWriter(pack_path) as writer:
        for job in selected:
            src_id, src_g = _get_grid(job["src_name"], all_specs)
            dst_id, dst_g = _get_grid(job["dst_name"], all_specs)
            is_u = _is_u_panel_grid(src_g)
            fam = "u_panel" if is_u else algo_family_for(src_g, job["method"])
            uv_angles = bool(job["uv_angles"]) and not is_u
            wkey, spec = weight_key(
                src_id,
                dst_id,
                job["method"],
                extrap=job["extrap"],
                far_gate=job["far_gate"],
                uv_angles=uv_angles,
                algo_family=fam,
            )
            if wkey in seen_keys:
                continue
            seen_keys.add(wkey)
            spec["src_alias"] = job["src_name"]
            spec["dst_alias"] = job["dst_name"]
            used_grid_ids.update((src_id, dst_id))
            if is_u:
                cache = build_u_panel_cache(src_g, dst_g, job["method"])
                writer.add_u_panel(
                    wkey,
                    cache,
                    n_src=int(src_g.size),
                    n_dst=int(dst_g.size),
                    algo_epoch=int(spec["algo_epoch"]),
                    meta=spec,
                )
            else:
                w = build_weights(
                    src_g,
                    dst_g,
                    job["method"],
                    extrap=job["extrap"],
                    far_gate=job["far_gate"],
                )
                if uv_angles:
                    from aether.uv import compute_weightindex_angles

                    cosa, sina = compute_weightindex_angles(src_g, dst_g)
                    w = w.with_uv_angles(cosa, sina)
                writer.add_weights(
                    wkey,
                    w,
                    algo_family=str(spec["algo_family"]),
                    algo_epoch=int(spec["algo_epoch"]),
                    meta=spec,
                )
            written += 1

    grids_out = out_dir / GRIDS_PACK_FILENAME
    # Merge with existing grids.aetherpack when multiple shards share --out-dir.
    existing_grids: dict[str, Grid] = {}
    if grids_out.is_file() and shard_n == 1:
        grids_out.unlink()
    elif grids_out.is_file():
        with PackReader(grids_out) as gr:
            for gid_existing in gr.entries:
                existing_grids[gid_existing] = gr.read_grid(gid_existing)
    for gid in sorted(used_grid_ids):
        existing_grids[gid] = grid_by_id[gid]
    if existing_grids:
        with PackWriter(grids_out) as gw:
            for gid, g in sorted(existing_grids.items()):
                gw.add_grid(gid, g, aliases=aliases_by_id.get(gid, []))

    print(f"built {written} entries -> {pack_path} (shard {shard_k}/{shard_n}, grids={len(existing_grids)})")
    return 0


def _cmd_publish(args: argparse.Namespace) -> int:
    stage = Path(args.stage)
    packs = sorted(p for p in stage.glob("*.aetherpack") if p.name != GRIDS_PACK_FILENAME)
    if not packs:
        print(f"error: no weight .aetherpack files found in {stage}", file=sys.stderr)
        return 1
    gpack = stage / GRIDS_PACK_FILENAME
    rel_dir = write_release(
        Path(args.db),
        packs,
        release_id=args.release_id,
        grids_pack=gpack if gpack.is_file() else None,
        reuse_unchanged_from_current=not bool(args.no_reuse_unchanged),
    )
    print(f"published {len(packs)} pack(s) -> {rel_dir}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    rel_dir = resolve_release_dir(args.db)
    if rel_dir is None:
        print(f"error: no active weights DB release under {args.db}", file=sys.stderr)
        return 1
    cat = StoreCatalog(rel_dir)
    pack_files = sorted({r.pack_file for r in cat.by_key.values()})
    total_bytes = sum((rel_dir / pf).stat().st_size for pf in pack_files if (rel_dir / pf).is_file())
    counts_by_family = Counter(r.algo_family for r in cat.by_key.values())
    counts_by_kind = Counter(r.kind for r in cat.by_key.values())
    stale = [r.weight_key for r in cat.by_key.values() if r.algo_epoch != current_algo_epoch(r.algo_family)]
    summary = {
        "release_dir": str(rel_dir),
        "release_id": cat.manifest.get("release_id", rel_dir.name),
        "aether_version": cat.manifest.get("aether_version", "unknown"),
        "n_entries": len(cat.by_key),
        "n_packs": len(pack_files),
        "total_bytes": int(total_bytes),
        "by_family": dict(counts_by_family),
        "by_kind": dict(counts_by_kind),
        "stale_entries": len(stale),
        "current_epochs": dict(WEIGHT_ALGO_EPOCH),
        "manifest_epochs": cat.manifest.get("algo_epochs", {}),
    }
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(f"Release: {summary['release_id']} (aether {summary['aether_version']})")
        print(f"Entries: {summary['n_entries']} across {summary['n_packs']} pack(s), {total_bytes / 1e6:.2f} MB")
        print(f"By family: {summary['by_family']}")
        print(f"By kind:   {summary['by_kind']}")
        print(f"Stale:     {summary['stale_entries']}")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    rel_dir = resolve_release_dir(args.db)
    if rel_dir is None:
        print(f"error: no active weights DB release under {args.db}", file=sys.stderr)
        return 1
    cat = StoreCatalog(rel_dir)
    errors: list[str] = []

    if not args.no_check_epochs:
        for rec in cat.by_key.values():
            want = current_algo_epoch(rec.algo_family)
            if rec.algo_epoch != want:
                errors.append(
                    f"epoch mismatch for {rec.weight_key} ({rec.algo_family}): db={rec.algo_epoch} != current={want}"
                )

    readers: dict[Path, PackReader] = {}
    try:
        if args.verify_crc:
            for rec in cat.by_key.values():
                pp = cat.pack_path(rec)
                if pp not in readers:
                    readers[pp] = PackReader(pp)
                r = readers[pp]
                try:
                    r._open_entry_batch(r.entries[rec.weight_key], verify_crc=True)
                except Exception as exc:
                    errors.append(f"CRC check failed for {rec.weight_key} in {rec.pack_file}: {exc}")

        if args.sample > 0:
            if cat.grids_pack_path is None:
                errors.append("--sample requires grids.aetherpack in the release directory")
            else:
                with PackReader(cat.grids_pack_path) as gr:
                    sampled = sorted(cat.by_key.values(), key=lambda r: r.weight_key)[: args.sample]
                    for rec in sampled:
                        if rec.src_grid_id not in gr.entries or rec.dst_grid_id not in gr.entries:
                            errors.append(f"missing grid geometry for sampled key {rec.weight_key}")
                            continue
                        src_g = gr.read_grid(rec.src_grid_id)
                        dst_g = gr.read_grid(rec.dst_grid_id)
                        pp = cat.pack_path(rec)
                        if pp not in readers:
                            readers[pp] = PackReader(pp)
                        r = readers[pp]
                        if rec.kind == "u_panel":
                            stored_u = r.read_u_panel(rec.weight_key, src_g, dst_g)
                            rebuilt_u = build_u_panel_cache(src_g, dst_g, rec.method)
                            if u_panel_content_hash(stored_u) != u_panel_content_hash(rebuilt_u):
                                errors.append(f"u_panel hash mismatch for {rec.weight_key}")
                        else:
                            stored_w = r.read_weights(rec.weight_key)
                            rebuilt_w = build_weights(
                                src_g, dst_g, rec.method, extrap=rec.extrap, far_gate=rec.far_gate
                            )
                            if rec.has_uv_angles:
                                from aether.uv import compute_weightindex_angles

                                cosa, sina = compute_weightindex_angles(src_g, dst_g)
                                rebuilt_w = rebuilt_w.with_uv_angles(cosa, sina)
                            if weights_content_hash(stored_w) != weights_content_hash(rebuilt_w):
                                errors.append(f"weight hash mismatch for {rec.weight_key}")
    finally:
        for r in readers.values():
            r.close()

    if errors:
        for msg in errors:
            print(f"FAIL: {msg}", file=sys.stderr)
        return 1
    print(f"OK: verified {len(cat.by_key)} entries under {rel_dir}")
    return 0


def _cmd_harvest_misses(args: argparse.Namespace) -> int:
    miss_dir = Path(args.miss_dir)
    if not miss_dir.is_dir():
        print(f"error: miss dir not found: {miss_dir}", file=sys.stderr)
        return 1
    existing_keys: set[str] = set()
    if args.db:
        rel_dir = resolve_release_dir(args.db)
        if rel_dir is not None:
            existing_keys = set(StoreCatalog(rel_dir).by_key.keys())

    agg: dict[str, dict[str, Any]] = {}
    for jf in sorted(miss_dir.glob("*.jsonl")):
        for raw in jf.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = str(ev.get("weight_key", "")).strip()
            fam = str(ev.get("algo_family", "")).strip()
            if not key or key in existing_keys:
                continue
            if fam in WEIGHT_ALGO_EPOCH and ev.get("algo_epoch") != current_algo_epoch(fam):
                continue
            row = agg.get(key)
            if row is None:
                row = {
                    "weight_key": key,
                    "count": 0,
                    "users": set(),
                    "algo_family": fam,
                    "method": ev.get("method", ""),
                    "extrap": ev.get("extrap", "undef"),
                    "far_gate": bool(ev.get("far_gate", True)),
                    "src_id": ev.get("src_id", ""),
                    "dst_id": ev.get("dst_id", ""),
                }
                agg[key] = row
            row["count"] += 1
            if ev.get("user"):
                row["users"].add(str(ev["user"]))

    results = [
        {**r, "users": sorted(r["users"])}
        for r in sorted(agg.values(), key=lambda x: (-x["count"], x["weight_key"]))
        if r["count"] >= int(args.min_count)
    ]
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    else:
        for r in results:
            print(f"{r['count']:4d}  {r['weight_key']}  {r['algo_family']}/{r['method']}  users={','.join(r['users'])}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="aether-weights",
        description="Build, verify, publish, and inspect .aetherpack weights databases.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    pb = sub.add_parser("build", help="Build sharded .aetherpack files from a matrix spec.")
    pb.add_argument("--matrix", required=True, help="Path to matrix .json or .yaml file.")
    pb.add_argument("--out-dir", required=True, help="Staging directory for output packfiles.")
    pb.add_argument("--shard", default=None, help="Optional shard K/N (0-based) for PBS fan-out.")
    pb.add_argument("--pack-name", default=None, help="Override output .aetherpack filename.")
    pb.add_argument("--catalog", default=None, help="Optional ops catalog parquet override.")
    pb.add_argument("--ops-suites", default=None, help="Optional ops suites root override.")
    pb.set_defaults(func=_cmd_build)

    pp = sub.add_parser("publish", help="Atomically publish staged packfiles as current release.")
    pp.add_argument("--stage", required=True, help="Staging directory containing *.aetherpack.")
    pp.add_argument("--db", required=True, help="Weights DB root directory.")
    pp.add_argument("--release-id", default=None, help="Optional release directory name.")
    pp.add_argument("--no-reuse-unchanged", action="store_true", help="Copy all packs instead of hardlinking.")
    pp.set_defaults(func=_cmd_publish)

    pv = sub.add_parser("verify", help="Verify epochs, CRCs, and optional live sample rebuilds.")
    pv.add_argument("--db", required=True, help="Weights DB root directory.")
    pv.add_argument("--verify-crc", action="store_true", help="Verify CRC32 of every entry.")
    pv.add_argument("--no-check-epochs", action="store_true", help="Skip WEIGHT_ALGO_EPOCH validation.")
    pv.add_argument("--sample", type=int, default=0, help="Rebuild and hash-check N sampled entries.")
    pv.set_defaults(func=_cmd_verify)

    ph = sub.add_parser("harvest-misses", help="Aggregate JSONL miss logs into promotion candidates.")
    ph.add_argument("--miss-dir", required=True, help="Directory containing <user>.jsonl miss logs.")
    ph.add_argument("--db", default=None, help="Optional DB root to exclude already-present keys.")
    ph.add_argument("--min-count", type=int, default=1, help="Minimum miss count to report.")
    ph.add_argument("--out", default=None, help="Optional output JSON report path.")
    ph.set_defaults(func=_cmd_harvest_misses)

    pi = sub.add_parser("inspect", help="Print release metadata, sizes, and staleness summary.")
    pi.add_argument("--db", required=True, help="Weights DB root directory.")
    pi.add_argument("--json", action="store_true", help="Emit JSON output.")
    pi.set_defaults(func=_cmd_inspect)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
