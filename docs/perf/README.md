# Performance database

Committed machine-tagged timings for aether horizontal remaps.

| File | Role |
|------|------|
| [`results.jsonl`](results.jsonl) | Append-only run records (one JSON object per line) |
| [`scoreboard.md`](scoreboard.md) | Regenerated tables (latest per host, case×host, regressions) |
| [`../performance.md`](../performance.md) | Narrative brief / defaults |

## Run

```bash
. r.load.dot "${PIXI_SSM:-}"   # if needed
cd /path/to/aether
pixi run -e dev perf              # benches + append JSONL + render
pixi run -e dev perf-render       # rebuild scoreboard.md only
pixi run -e dev python scripts/perf_suite.py --site7
pixi run -e dev python scripts/perf_suite.py --fail-on-regression
```

Synthetic cases always run. `--site7` adds live GEPS when `a site-local path` is present.
Absolute-ms CI gates are **off** by default; `--fail-on-regression` exits 1 when a
case is **>1.25×** slower than the previous same-host run for that `case_id`.

## Host fields (every run)

`timestamp`, `git_sha`, `hostname`, plus:

| Field | Meaning |
|-------|---------|
| `cpu_count` | CPUs **available to this process** (`sched_getaffinity` / cgroup / `PBS_NCPUS` / Slurm) — not the whole node |
| `cpu_count_host` | `os.cpu_count()` on the machine (for context on shared nodes) |
| `ram_gb` | Job cgroup / scheduler mem when set; else host `MemTotal` |
| `AETHER_*` / `OMP_NUM_THREADS` | Backends / thread cap if set |

On PBS (`qsub -l select=1:ncpus=128:mem=345G`), expect `cpu_count≈128`, not the node’s full SMT count.

## Case set

| case_id | What |
|---------|------|
| `stencil_bilin_S` | Regridder bilinear build ~1°→0.5° |
| `stencil_bilin_250k` | Stencil kernel build @ 250k dst |
| `apply_S_f64_1` / `apply_S_f64_64` | Apply 1 and 64 fields (f64) |
| `apply_S_f32_64` | Apply 64 fields (f32) |
| `cons_rect_L` | Rectilinear conservative build |
| `cons_poly_Z_L` | Warped Z→L polygon conservative build |
| `u_panel_maskyy` | Synthetic U→L nearest + MaskYY merge |
| `site7_geps` | Opt-in live GEPS (`--site7`) |

Timings are best-of-N (`--repeats`, default 3). Each case may record `build_s`,
`apply_s`, `n_src`, `n_dst`, `nnz`.

**P2.2 projection kernels** (rotated E / PS / T / Lambert) are **not** in this
suite — use [`../scripts/bench_rpn_grids_mojo.py`](../scripts/bench_rpn_grids_mojo.py)
and the table in [`../performance.md`](../performance.md).
