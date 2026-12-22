#!/usr/bin/env python3
"""Machine-tagged performance suite → docs/perf/results.jsonl + scoreboard.md.

Always-on synthetic cases; optional ``--site7`` GEPS. Append-only JSONL;
regenerate markdown with ``--render-only``. Absolute-ms CI gate is opt-in
(``--fail-on-regression``, 1.25× vs previous same-host same case_id).

Usage::

    pixi run -e dev perf
    pixi run -e dev perf-render
    pixi run -e dev python scripts/perf_suite.py --site7 --fail-on-regression
"""

from __future__ import annotations

from aether.site_config import get as site_get, join as site_join
import argparse
import json
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PERF_DIR = ROOT / "docs" / "perf"
JSONL = PERF_DIR / "results.jsonl"
SCOREBOARD = PERF_DIR / "scoreboard.md"
REGRESSION_FACTOR = 1.25
REPEATS = 3


def _timeit(fn: Callable[[], object], repeats: int = REPEATS) -> float:
    fn()  # warmup
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return "unknown"


def _parse_cpuset_list(spec: str) -> int:
    """Count CPUs in a Linux cpuset list like ``0-7,16,18-19``."""
    n = 0
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            n += int(b) - int(a) + 1
        else:
            n += 1
    return n


def _cgroup_cpu_count() -> Optional[int]:
    """CPUs from cgroup cpuset (job allocation), if present."""
    candidates = [
        Path("/syslocal-path"),
        Path("/syslocal-path"),
        Path("/syslocal-path"),
    ]
    # Walk relative cgroup path from /proc/self/cgroup (v1 + v2).
    try:
        for line in Path("/proc/self/cgroup").read_text(encoding="utf-8").splitlines():
            # v2: 0::/path  |  v1: *:*:/path
            if ":" not in line:
                continue
            rel = line.split(":", 2)[-1].lstrip("/")
            if not rel:
                continue
            for base in (Path("/syslocal-path"), Path("/syslocal-path")):
                for name in ("cpuset.cpus.effective", "cpuset.cpus"):
                    p = base / rel / name
                    if p.is_file():
                        candidates.append(p)
    except OSError:
        pass
    for p in candidates:
        try:
            text = p.read_text(encoding="utf-8").strip()
            if text:
                return _parse_cpuset_list(text)
        except OSError:
            continue
    return None


def _env_cpu_count() -> Optional[int]:
    """Scheduler-advertised CPU count (PBS / Slurm / Torque)."""
    for key in (
        "PBS_NCPUS",
        "NCPUS",
        "SLURM_CPUS_ON_NODE",
        "SLURM_CPUS_PER_TASK",
        "SLURM_JOB_CPUS_PER_NODE",
    ):
        raw = os.environ.get(key, "").strip()
        if not raw:
            continue
        # Slurm can use "128(x2)" for multi-node; take first integer token.
        token = raw.split("(")[0].split(",")[0].strip()
        try:
            n = int(token)
        except ValueError:
            continue
        if n > 0:
            return n
    return None


def _available_cpus() -> int:
    """CPUs usable by this process (job allocation), not the whole node.

    Preference order:

    1. Drop affinity/cgroup counts that look **unbound** (equal to host
       ``os.cpu_count()``) — common when PBS leaves cpuset wide open.
    2. If a scheduler env count exists (``PBS_NCPUS`` / Slurm) and nothing
       tighter remains, use it.
    3. Else ``min`` of remaining affinity/cgroup/env bounds.
    4. Else host ``os.cpu_count()``.
    """
    host = int(os.cpu_count() or 0)
    aff: Optional[int] = None
    try:
        aff = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        pass
    cg = _cgroup_cpu_count()
    env = _env_cpu_count()

    bounds: List[int] = []
    if aff is not None and aff > 0 and not (host > 0 and aff >= host):
        bounds.append(aff)
    if cg is not None and cg > 0 and not (host > 0 and cg >= host):
        bounds.append(cg)
    if env is not None and env > 0:
        bounds.append(env)

    if bounds:
        return min(bounds)
    if env is not None and env > 0:
        return env
    if aff is not None and aff > 0:
        return aff
    return host


def _cgroup_ram_bytes() -> Optional[int]:
    paths = [
        Path("/syslocal-path"),
        Path("/syslocal-path"),
        Path("/syslocal-path"),
    ]
    try:
        for line in Path("/proc/self/cgroup").read_text(encoding="utf-8").splitlines():
            if ":" not in line:
                continue
            rel = line.split(":", 2)[-1].lstrip("/")
            if not rel:
                continue
            for base, names in (
                (Path("/syslocal-path"), ("memory.max", "memory.high")),
                (Path("/syslocal-path"), ("memory.limit_in_bytes",)),
            ):
                for name in names:
                    paths.append(base / rel / name)
    except OSError:
        pass
    for p in paths:
        try:
            raw = p.read_text(encoding="utf-8").strip()
            if not raw or raw == "max":
                continue
            n = int(raw)
            # Ignore unset / "unlimited" sentinels (often 2^63-1 or huge).
            if 0 < n < (1 << 60):
                return n
        except (OSError, ValueError):
            continue
    return None


def _env_ram_gb() -> Optional[float]:
    """Best-effort from PBS/Slurm mem requests (bytes or human suffixes)."""
    for key in ("PBS_RESC_MEM", "SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU"):
        raw = os.environ.get(key, "").strip()
        if not raw:
            continue
        # Slurm often "345000" (MiB) or "345G"
        try:
            if raw[-1:] in "KkMmGgTt":
                mult = {"k": 1e3, "m": 1e6, "g": 1e9, "t": 1e12}[raw[-1].lower()]
                return round(float(raw[:-1]) * mult / 1e9, 1)
            # PBS bytes
            n = float(raw)
            if n > 1e6:  # treat as bytes
                return round(n / 1e9, 1)
            # Slurm MiB
            return round(n / 1024.0, 1)
        except ValueError:
            continue
    return None


def _ram_gb() -> Optional[float]:
    """RAM available to this job when cgroup/env say so; else host MemTotal."""
    cg = _cgroup_ram_bytes()
    if cg is not None:
        return round(cg / (1024.0 ** 3), 1)
    env = _env_ram_gb()
    if env is not None:
        return env
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024.0 * 1024.0), 1)
    except OSError:
        return None
    return None


def host_meta() -> Dict[str, Any]:
    host_cpus = int(os.cpu_count() or 0)
    avail = _available_cpus()
    return {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": _git_sha(),
        "hostname": platform.node(),
        "cpu_count": avail,
        "cpu_count_host": host_cpus,
        "ram_gb": _ram_gb(),
        "AETHER_APPLY_BACKEND": os.environ.get("AETHER_APPLY_BACKEND", ""),
        "AETHER_BUILD_BACKEND": os.environ.get("AETHER_BUILD_BACKEND", ""),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", ""),
    }


def _record(
    case_id: str,
    *,
    build_s: Optional[float] = None,
    apply_s: Optional[float] = None,
    n_src: Optional[int] = None,
    n_dst: Optional[int] = None,
    nnz: Optional[int] = None,
    note: str = "",
) -> Dict[str, Any]:
    rec: Dict[str, Any] = {"case_id": case_id}
    if build_s is not None:
        rec["build_s"] = round(build_s, 6)
    if apply_s is not None:
        rec["apply_s"] = round(apply_s, 6)
    if n_src is not None:
        rec["n_src"] = int(n_src)
    if n_dst is not None:
        rec["n_dst"] = int(n_dst)
    if nnz is not None:
        rec["nnz"] = int(nnz)
    if note:
        rec["note"] = note
    return rec


def _grids_S():
    from aether import grids

    src = grids.global_latlon(dlon=1.0, dlat=1.0)
    dst = grids.global_latlon(dlon=0.5, dlat=0.5)
    return src, dst


def case_stencil_bilin_S() -> Dict[str, Any]:
    from aether import Regridder

    src, dst = _grids_S()

    def build():
        return Regridder(src, dst, method="bilinear", extrap="undef").weights

    t = _timeit(build)
    w = build()
    return _record(
        "stencil_bilin_S",
        build_s=t,
        n_src=w.n_src,
        n_dst=w.n_dst,
        nnz=w.nnz,
    )


def case_stencil_bilin_250k() -> Dict[str, Any]:
    """Stencil kernel build at ~250k dst (fixed src 512×384; random fx/fy)."""
    from aether import _mojo
    from aether.methods import Extrap, Method
    from aether.vectorized import build_stencil_vectorized

    nx, ny = 512, 384
    n_dst = 250_000
    rng = np.random.default_rng(3)
    fx = np.clip(rng.uniform(0, nx - 1, size=n_dst), 1.1, nx - 3.1)
    fy = np.clip(rng.uniform(0, ny - 1, size=n_dst), 1.1, ny - 3.1)
    fx = np.ascontiguousarray(fx, dtype=np.float64)
    fy = np.ascontiguousarray(fy, dtype=np.float64)

    use_mojo = _mojo.available() and os.environ.get("AETHER_BUILD_BACKEND", "auto") != "numpy"

    def build():
        if use_mojo:
            return _mojo.build_stencil(
                fx, fy, nx, ny, "bilinear", "value", periodic_lon=False, fast=True
            )
        return build_stencil_vectorized(
            fx, fy, nx, ny, Method.BILINEAR, Extrap.VALUE, periodic_lon=False
        )

    t = _timeit(build)
    row, col, w = build()
    return _record(
        "stencil_bilin_250k",
        build_s=t,
        n_src=nx * ny,
        n_dst=n_dst,
        nnz=int(np.asarray(w).size),
        note="mojo" if use_mojo else "numpy",
    )


def _apply_S(n_fields: int, dtype: np.dtype) -> Dict[str, Any]:
    from aether import Regridder, build as abuild

    src, dst = _grids_S()
    w = Regridder(src, dst, method="bilinear", extrap="undef").weights
    rng = np.random.default_rng(0)
    if n_fields == 1:
        field = rng.standard_normal((src.ny, src.nx)).astype(dtype, copy=False)
    else:
        field = rng.standard_normal((n_fields, src.ny, src.nx)).astype(dtype, copy=False)

    def apply():
        return abuild.apply_weights(field, w, out_shape=dst.shape)

    t = _timeit(apply)
    tag = "f32" if dtype == np.float32 else "f64"
    return _record(
        f"apply_S_{tag}_{n_fields}",
        apply_s=t,
        build_s=None,
        n_src=w.n_src,
        n_dst=w.n_dst,
        nnz=w.nnz,
    )


def case_apply_S_f64_1() -> Dict[str, Any]:
    return _apply_S(1, np.float64)


def case_apply_S_f64_64() -> Dict[str, Any]:
    return _apply_S(64, np.float64)


def case_apply_S_f32_64() -> Dict[str, Any]:
    return _apply_S(64, np.float32)


def case_cons_rect_L() -> Dict[str, Any]:
    from aether import Regridder, grids

    src = grids.global_latlon(dlon=2.0, dlat=2.0)
    dst = grids.global_latlon(dlon=4.0, dlat=4.0)

    def build():
        return Regridder(src, dst, method="conservative", extrap="undef").weights

    t = _timeit(build)
    w = build()
    return _record(
        "cons_rect_L",
        build_s=t,
        n_src=w.n_src,
        n_dst=w.n_dst,
        nnz=w.nnz,
    )


def case_cons_poly_Z_L() -> Dict[str, Any]:
    from aether import Regridder
    from aether.grid import Grid

    nlon, nlat = 40, 28
    lon = np.linspace(-30, 30, nlon)
    lat = np.linspace(20, 50, nlat)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    lon2d = lon2d + 0.15 * np.sin(np.deg2rad(lat2d))
    lat2d = lat2d + 0.05 * np.cos(np.deg2rad(lon2d))
    src = Grid(lon2d, lat2d, grtyp="Z")
    dlon = np.linspace(-32, 32, 35)
    dlat = np.linspace(18, 52, 25)
    dst = Grid(
        *np.meshgrid(dlon, dlat, indexing="xy"),
        grtyp="L",
        x_axis=dlon,
        y_axis=dlat,
    )

    def build():
        return Regridder(src, dst, method="conservative", extrap="undef").weights

    t = _timeit(build, repeats=2)
    w = build()
    return _record(
        "cons_poly_Z_L",
        build_s=t,
        n_src=w.n_src,
        n_dst=w.n_dst,
        nnz=w.nnz,
        note=str(w.meta.get("backend", "")),
    )


def case_u_panel_maskyy() -> Dict[str, Any]:
    from aether import grids
    from aether.grid import Grid
    from aether.grids.u import regrid_u_panels
    from aether.rpn_grids import rotated_egrid_to_lonlat, wrap_longitude

    def panel(ni, nj, pole):
        xlat1, xlon1, xlat2, xlon2 = pole
        ax = np.linspace(0.0, 359.0, ni)
        ay = np.linspace(-89.0, 89.0, nj)
        lat, lon = rotated_egrid_to_lonlat(xlat1, xlon1, xlat2, xlon2, ay, ax)
        lon = wrap_longitude(np.asarray(lon, dtype=np.float64))
        lat = np.asarray(lat, dtype=np.float64)
        return Grid(
            lon,
            lat,
            grtyp="Y",
            attrs={
                "panel_pole": pole,
                "xlat1": xlat1,
                "xlon1": xlon1,
                "xlat2": xlat2,
                "xlon2": xlon2,
            },
            x_axis=ax,
            y_axis=ay,
        ), pole, ax, ay

    yin, yin_pole, _, _ = panel(48, 33, (0.0, 0.0, 0.0, -90.0))
    yang, yang_pole, _, _ = panel(48, 25, (0.0, -90.0, 0.0, 0.0))
    yin.attrs["yin_pole"] = yin_pole
    yang.attrs["yang_pole"] = yang_pole
    field = np.concatenate(
        [np.full(yin.shape, 10.0), np.full(yang.shape, 20.0)], axis=0
    )
    src = Grid(
        np.concatenate([yin.lon, yang.lon], axis=0),
        np.concatenate([yin.lat, yang.lat], axis=0),
        grtyp="U",
        attrs={
            "yin_ny": yin.ny,
            "yin_pole": yin_pole,
            "yang_pole": yang_pole,
        },
    )
    dst = grids.global_latlon(dlon=10.0, dlat=10.0)
    timings: dict = {}

    def apply():
        return regrid_u_panels(src, field, dst, method="nearest", timings=timings)

    t = _timeit(apply)
    apply()
    return _record(
        "u_panel_maskyy",
        apply_s=t,
        n_src=int(src.ny * src.nx),
        n_dst=int(dst.ny * dst.nx),
        note=str(timings.get("merge", "")),
    )


def case_site7_geps() -> Optional[Dict[str, Any]]:
    """Optional live GEPS Z→L bilinear build+apply (skip if missing)."""
    from pathlib import Path as P

    geps = P(
        (str(site_join('ops_suites_root', 'geps_20260317/e1/gridpt.usr/prog/ens.pres') or ".cmc-no-site-root"))
    )
    if not geps.is_dir():
        print("skip site7_geps: path missing", flush=True)
        return None
    try:
        import boreal.io  # noqa: F401
        from aether import Regridder, grids
        import xarray as xr
    except ImportError as e:
        print(f"skip site7_geps: {e}", flush=True)
        return None

    stamps = sorted(p.name for p in geps.glob("*_*_*") if p.is_file())
    if not stamps:
        print("skip site7_geps: no files", flush=True)
        return None
    # Prefer a known small lead if present.
    path = geps / stamps[0]
    try:
        ds = xr.open_dataset(path, engine="fst")
    except Exception as e:  # noqa: BLE001
        print(f"skip site7_geps: open failed ({e})", flush=True)
        return None
    try:
        # Heuristic: first 2-D+ data var with lon/lat coords via Grid.from_dataset
        from aether.grid import Grid

        src = Grid.from_dataset(ds)
        dst = grids.global_latlon(dlon=1.0, dlat=1.0)

        def build():
            return Regridder(src, dst, method="bilinear", extrap="undef").weights

        t_build = _timeit(build, repeats=1)
        w = build()
        # one field apply
        var = next(v for v in ds.data_vars if ds[v].ndim >= 2)
        field = np.asarray(ds[var].values, dtype=np.float64)
        while field.ndim > 2:
            field = field[0]

        def apply():
            from aether import build as abuild

            return abuild.apply_weights(field, w, out_shape=dst.shape)

        t_apply = _timeit(apply, repeats=2)
        return _record(
            "site7_geps",
            build_s=t_build,
            apply_s=t_apply,
            n_src=w.n_src,
            n_dst=w.n_dst,
            nnz=w.nnz,
            note=path.name,
        )
    finally:
        ds.close()


CASES: List[tuple[str, Callable[[], Dict[str, Any]]]] = [
    ("stencil_bilin_S", case_stencil_bilin_S),
    ("stencil_bilin_250k", case_stencil_bilin_250k),
    ("apply_S_f64_1", case_apply_S_f64_1),
    ("apply_S_f64_64", case_apply_S_f64_64),
    ("apply_S_f32_64", case_apply_S_f32_64),
    ("cons_rect_L", case_cons_rect_L),
    ("cons_poly_Z_L", case_cons_poly_Z_L),
    ("u_panel_maskyy", case_u_panel_maskyy),
]


def load_jsonl(path: Path = JSONL) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def append_run(meta: Dict[str, Any], cases: List[Dict[str, Any]], path: Path = JSONL) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {**meta, "cases": cases}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def _primary_seconds(case: Dict[str, Any]) -> Optional[float]:
    if case.get("apply_s") is not None and case.get("build_s") is not None:
        return float(case["apply_s"]) + float(case["build_s"])
    if case.get("apply_s") is not None:
        return float(case["apply_s"])
    if case.get("build_s") is not None:
        return float(case["build_s"])
    return None


def _fmt_s(v: Optional[float]) -> str:
    if v is None:
        return "—"
    if v < 0.001:
        return f"{v * 1e6:.0f} µs"
    if v < 1.0:
        return f"{v * 1e3:.2f} ms"
    return f"{v:.3f} s"


def detect_regressions(
    runs: List[Dict[str, Any]],
    *,
    hostname: str,
    factor: float = REGRESSION_FACTOR,
) -> List[str]:
    """Compare latest host run vs previous same-host run per case_id."""
    host_runs = [r for r in runs if r.get("hostname") == hostname]
    if len(host_runs) < 2:
        return []
    prev, curr = host_runs[-2], host_runs[-1]
    prev_map = {c["case_id"]: c for c in prev.get("cases", [])}
    msgs: List[str] = []
    for c in curr.get("cases", []):
        cid = c["case_id"]
        if cid not in prev_map:
            continue
        a = _primary_seconds(prev_map[cid])
        b = _primary_seconds(c)
        if a is None or b is None or a <= 0:
            continue
        if b > factor * a:
            msgs.append(
                f"{cid}: {b:.4f}s vs prev {a:.4f}s ({b / a:.2f}× > {factor}×)"
            )
    return msgs


def render_scoreboard(runs: List[Dict[str, Any]], path: Path = SCOREBOARD) -> str:
    lines: List[str] = [
        "# Performance scoreboard",
        "",
        "Auto-generated by `scripts/perf_suite.py`. Do not hand-edit;",
        "re-run `pixi run -e dev perf` or `perf-render`.",
        "",
        f"Regression warn threshold: **{REGRESSION_FACTOR}×** vs previous same-host",
        f"`case_id` (fail only with `--fail-on-regression`). Source: [`results.jsonl`](results.jsonl).",
        "",
    ]
    if not runs:
        lines.append("_No runs yet._")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return "\n".join(lines)

    # Latest run per hostname
    latest: Dict[str, Dict[str, Any]] = {}
    for r in runs:
        latest[r["hostname"]] = r

    lines.append("## Latest run per host")
    lines.append("")
    lines.append("| hostname | timestamp | git | cpus | host_cpus | ram_gb | apply | build | OMP |")
    lines.append("|----------|-----------|-----|-----:|----------:|-------:|-------|-------|-----|")
    for host, r in sorted(latest.items()):
        lines.append(
            f"| {host} | {r.get('timestamp', '')} | `{r.get('git_sha', '')}` | "
            f"{r.get('cpu_count', '')} | {r.get('cpu_count_host', '')} | "
            f"{r.get('ram_gb', '')} | "
            f"`{r.get('AETHER_APPLY_BACKEND', '')}` | "
            f"`{r.get('AETHER_BUILD_BACKEND', '')}` | "
            f"`{r.get('OMP_NUM_THREADS', '')}` |"
        )
    lines.append("")

    # case × host (primary time from latest)
    case_ids: List[str] = []
    seen = set()
    for r in runs:
        for c in r.get("cases", []):
            cid = c["case_id"]
            if cid not in seen:
                seen.add(cid)
                case_ids.append(cid)

    hosts = sorted(latest.keys())
    lines.append("## Case × host (latest primary time)")
    lines.append("")
    header = "| case_id | " + " | ".join(hosts) + " |"
    sep = "|---------| " + " | ".join("---:" for _ in hosts) + " |"
    lines.append(header)
    lines.append(sep)
    for cid in case_ids:
        cells = [cid]
        for h in hosts:
            cmap = {c["case_id"]: c for c in latest[h].get("cases", [])}
            cells.append(_fmt_s(_primary_seconds(cmap[cid])) if cid in cmap else "—")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    # Detail tables per latest run
    for host, r in sorted(latest.items()):
        lines.append(f"## Detail — `{host}` ({r.get('timestamp', '')})")
        lines.append("")
        lines.append("| case_id | build | apply | n_src | n_dst | nnz | note |")
        lines.append("|---------|------:|------:|------:|------:|----:|------|")
        cases = list(r.get("cases", []))
        for c in cases:
            lines.append(
                f"| `{c['case_id']}` | {_fmt_s(c.get('build_s'))} | "
                f"{_fmt_s(c.get('apply_s'))} | {c.get('n_src', '—')} | "
                f"{c.get('n_dst', '—')} | {c.get('nnz', '—')} | {c.get('note', '')} |"
            )
        # Slowest this run
        ranked = sorted(
            (( _primary_seconds(c), c["case_id"]) for c in cases if _primary_seconds(c) is not None),
            reverse=True,
        )
        if ranked:
            lines.append("")
            lines.append(
                f"Slowest this run: **`{ranked[0][1]}`** ({_fmt_s(ranked[0][0])})."
            )
        # Regression marks vs previous
        msgs = detect_regressions(runs, hostname=host)
        if msgs:
            lines.append("")
            lines.append("Regression warnings vs previous same-host run:")
            for m in msgs:
                lines.append(f"- ⚠ {m}")
        lines.append("")

    text = "\n".join(lines).rstrip() + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


def run_suite(*, site7: bool, repeats: int) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    global REPEATS
    REPEATS = repeats
    meta = host_meta()
    print(
        f"host={meta['hostname']} sha={meta['git_sha']} "
        f"cpus={meta['cpu_count']} (host={meta.get('cpu_count_host', '?')}) "
        f"ram_gb={meta['ram_gb']} "
        f"apply={meta['AETHER_APPLY_BACKEND']!r} build={meta['AETHER_BUILD_BACKEND']!r}",
        flush=True,
    )
    cases: List[Dict[str, Any]] = []
    for name, fn in CASES:
        print(f"… {name}", flush=True)
        rec = fn()
        print(f"   {rec}", flush=True)
        cases.append(rec)
    if site7:
        print("… site7_geps", flush=True)
        rec = case_site7_geps()
        if rec is not None:
            print(f"   {rec}", flush=True)
            cases.append(rec)
    return meta, cases


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--render-only", action="store_true", help="Rebuild scoreboard.md only")
    p.add_argument("--site7", action="store_true", help="Also time live GEPS if present")
    p.add_argument("--repeats", type=int, default=REPEATS)
    p.add_argument(
        "--fail-on-regression",
        action="store_true",
        help=f"Exit 1 if any case >{REGRESSION_FACTOR}× slower than previous same-host run",
    )
    p.add_argument("--jsonl", type=Path, default=JSONL)
    p.add_argument("--scoreboard", type=Path, default=SCOREBOARD)
    args = p.parse_args(list(argv) if argv is not None else None)

    if args.render_only:
        runs = load_jsonl(args.jsonl)
        render_scoreboard(runs, args.scoreboard)
        print(f"wrote {args.scoreboard}", flush=True)
        return 0

    meta, cases = run_suite(site7=args.site7, repeats=args.repeats)
    append_run(meta, cases, args.jsonl)
    runs = load_jsonl(args.jsonl)
    render_scoreboard(runs, args.scoreboard)
    print(f"appended → {args.jsonl}", flush=True)
    print(f"rendered → {args.scoreboard}", flush=True)

    msgs = detect_regressions(runs, hostname=meta["hostname"])
    for m in msgs:
        print(f"REGRESSION: {m}", flush=True)
    if args.fail_on_regression and msgs:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
