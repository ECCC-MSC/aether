# Performance & fidelity — colleague brief

**Claim:** production apply is Mojo CSR (SciPy fallback); multi-field cubes are
typically **5–37×** faster than SciPy. Stencil build uses Mojo above
`n_dst ≥ 65_536`. Every claimed speedup cites a command, host, and date.

Living scoreboard: committed machine-tagged DB in [`perf/scoreboard.md`](perf/scoreboard.md)
([`perf/results.jsonl`](perf/results.jsonl); run `pixi run -e dev perf`). Scientific
incidents: [`science-progress.md`](implementation/science-progress.md). Diary:
[`DEV_LOG.md`](implementation/DEV_LOG.md). Validation hub: [`validation.md`](validation.md).

## Issue #40 — Regridder / `Grid.lat` construction (2026-10-04)

Profiled on **a-compute-node** against boreal-postproc SPEEDUPS fixtures
(`scripts/profile_issue40_setup.py`, `$SPOOKI_DIR`):

| Fixture | Stage | Before | After | Notes |
|---------|-------|-------:|------:|-------|
| Coriolis `UUVVTT` Z 641×576 | `from_dataset` | **9.2 ms** | **0.67 ms** | skip redundant `wrap_longitude` mod |
| Coriolis | total → `sinφ` | 12.4 ms | 4.0 ms | formula now dominates |
| IHP 2 stations | `from_dataset` | 9.3 ms | 0.59 ms | same wrap fast-path |
| IHG N 191×141 | warm ctor+apply | ~30 ms | ~20 ms | setup; long stage-timer “apply” is multi-level dask unpack |

Levers landed: `wrap_longitude` no-op when already in `[-180,180)`; zero-copy f64;
skip rectilinear remesh; curvilinear KD cache on `Grid`; Dataset CSR warm one dtype;
Mojo CSR `apply.mojo` restored to `max.algorithm.parallelize` (MAX 26.7 /
Mojo 1.2 `…2026100406`) with **zero compiler warnings**.

Skills baseline: Modular `mojo-syntax` / `mojo-python-interop` /
`idiomatic-mojo` (explicit `{captures}` + `parallelize(func, n, workers)`).
Other kernel parts still use serial worker walks — restore incrementally;
`vectorize`/SIMD deferred (not on the #40 fixture critical path).

## Highlights

### Defaults

| Concern | Default | Override / fallback |
|---------|---------|---------------------|
| **Apply** | **Mojo CSR** | `AETHER_APPLY_BACKEND=scipy`; auto-fallback to SciPy |
| **Stencil build** | **auto** — Mojo when `n_dst ≥ 65_536` | `AETHER_BUILD_BACKEND=numpy\|mojo\|auto` |
| **Conservative build** | Mojo when `n_dst ≥ 50_000` (rectilinear edges + polygon quads) | NumPy fallback; quads still NumPy |
| Apply result dtype | match input f32/f64 (SpMV always f64, #44) | `AETHER_APPLY_DTYPE` / `Regridder(apply_dtype=)` |
| Dataset multi-var | auto ≤4 workers | `AETHER_APPLY_VAR_WORKERS` |

### Headline speedups (a-compute-node / compute-cluster · 2026-08-05)

| Workload | SciPy | Mojo | Speedup |
|----------|------:|-----:|--------:|
| Synthetic S, 64 fields f64 | 82.8 ms | **2.23 ms** | **~37×** |
| Synthetic workload, 160 fields f32 | 108.7 ms | **4.1 ms** | **~26×** |
| Live GEPS, 128 fields f32 | 58.7 ms | **10.9 ms** | **5.36×** |
| Live GEPS, 36 levels AirTemp | 37.9 ms | **2.1 ms** | **18.36×** |
| Stencil build bilinear @250k | 0.023 s | **0.013 s** | **1.75×** |

Single 2-D field ≈ SciPy (within noise). Type-matrix gallery is I/O-bound (~58 s / 72 jobs).

### Ops GEPS gallery (compute-cluster · 2026-08-05 · stamp `2026080512`)

`scripts/geps_regrid_gallery.py` — wall is open/load/plot; **apply is milliseconds**.

| Run | Dest | Panels | Build | Apply (per slice) | Wall | Out |
|-----|------|-------:|------:|-------------------:|-----:|-----|
| `--preview --workers 4 --force` | default L | 128 | 0.147 s (`n_src=1 038 240` → `n_dst=65 160`) | **~2.7–4.0 ms** (8 levels) | **78.5 s** | `out/geps_regrid_gallery/` |
| `--preview --dst N --levels 1000,500,250 --force` | N 180×180 | 48 | 0.039 s (`n_dst=32 400`) | **~2.0–4.4 ms** (3 levels) | **26.8 s** | `out/geps_regrid_gallery_n/` |

Open: first run ~11 s FST; N run ~1.7 s.

### Reproduce

```bash
. r.load.dot "${PIXI_SSM:-}"   # if needed
cd /path/to/aether

pixi run -e dev perf
pixi run -e dev python scripts/bench_apply.py --cases S --fields 1,64
pixi run -e dev python scripts/bench_apply_workload.py
pixi run -e dev python scripts/bench_mojo_stencil.py
pixi run -e dev python scripts/bench_rpn_grids_mojo.py   # P2.2 projections (not in `perf`)
pixi run -e dev pytest tests/horizontal/test_geps_ens_pres.py -m site7 -s
pixi run test-synthetic
```

Record: `hostname`, date, `AETHER_APPLY_BACKEND`, `OMP_NUM_THREADS` — or commit
the `perf` JSONL append + regenerated [`perf/scoreboard.md`](perf/scoreboard.md).

### Where to go next

| Doc | Role |
|------|------|
| [`perf/README.md`](perf/README.md) | How to run / interpret the committed scoreboard |
| [`perf/scoreboard.md`](perf/scoreboard.md) | Latest timings by host × case |
| [`validation.md`](validation.md) | Fidelity hub + command map |
| [`parity/horizontal.md`](parity/horizontal.md) | H evidence |
| [`parity/vertical.md`](parity/vertical.md) | V evidence |
| [`checklist.md`](implementation/checklist.md) | Todo / done checkboxes |
| [`science-progress.md`](implementation/science-progress.md) | Scientific problem → solution log |
| [#mojo-numpy-buffer-bug](#mojo-numpy-buffer-bug) | Resolved Mojo↔NumPy span bug |

---

## Does the package ship a compiled `.so`?

**Yes, for wheels / conda packages.** Hatch hook
[`scripts/hatch_mojo_hook.py`](../scripts/hatch_mojo_hook.py) runs
`scripts/build_mojo_extensions.sh` and force-includes `aether_kernels.so` next
to the `aether` package. Import is then a **`dlopen`**, not an on-demand
`mojo build`.

| Install mode | What you get |
|--------------|--------------|
| **Wheel / conda** | Prebuilt `aether_kernels.so` + `.mojo` source |
| **Editable (`pixi` / hatch editable)** | Hook **skips** compile; loader prefers `src/aether_kernels.so` if you built it, else `__mojocache__`, else `mojo.importer` (first import compiles) |

Rebuild after Mojo source changes (editable):

```bash
pixi run -e dev bash -c 'cd src && mojo build --emit shared-lib aether_kernels.mojo -o aether_kernels.so'
# optional: copy into the env so site-packages stays in sync
cp -f src/aether_kernels.so .pixi/envs/dev/lib/python3.12/site-packages/aether_kernels.so
```

Loader preference ([`src/aether/_mojo.py`](../src/aether/_mojo.py)): local
`aether_kernels.so` → newest `__mojocache__` → import / `mojo.importer`.

---

## Reproduce everything (one block)

```bash
. r.load.dot "${PIXI_SSM:-}"   # if needed
cd /path/to/aether

# --- Speed (synthetic; no site7) ---
pixi run -e dev python scripts/bench_apply.py --cases S --fields 1,64
AETHER_APPLY_BACKEND=scipy pixi run -e dev python scripts/bench_apply.py --cases S --fields 1,64 --backend scipy
pixi run -e dev python scripts/bench_apply_workload.py
AETHER_APPLY_DTYPE=float32 pixi run -e dev python scripts/bench_apply_workload.py
pixi run -e dev python scripts/bench_mojo_stencil.py
pixi run -e dev python scripts/bench_u_geometry.py
pixi run -e dev python scripts/bench_rpn_grids_mojo.py   # P2.2; not in `pixi run perf`

# --- Speed (site7 ops) ---
pixi run -e dev pytest tests/horizontal/test_geps_ens_pres.py -m site7 -s
pixi run -e dev python scripts/bench_apply_ops_dataset.py   # GDPS multi-var (A8)

# --- Gallery wall (site7; I/O dominated) ---
pixi run -e dev aether-gallery --type-matrix --force --workers 8

# --- Fidelity (always-on / OSS) ---
pixi run test-synthetic
pixi run -e dev pytest tests/horizontal/test_mojo_csr_apply.py tests/horizontal/test_mojo_parity.py -q

# --- Fidelity (SSM oracles) ---
# load rmn + georef SSM pins first — see validation.md / parity/horizontal.md
pixi run test-horizontal

# --- Ops GEPS gallery (site7) ---
pixi run -e dev python scripts/geps_regrid_gallery.py --preview --workers 4 --force
pixi run -e dev python scripts/geps_regrid_gallery.py --preview --dst N --levels 1000,500,250 --force
```

---

## Headline numbers (full tables)

Hosts: **a-compute-node** / **a compute cluster** · **2026-08-05** · branch `csr` / A10 Mojo CSR.

### Apply — synthetic case S (`scripts/bench_apply.py`)

Bilinear ~1°→0.5° · `n_src=65160` · `n_dst=259920` · `nnz=584280`

| Command / path | fields | dtype | SciPy | Mojo CSR | Notes |
|----------------|-------:|-------|------:|---------:|-------|
| `bench_apply.py --cases S --fields 1` | 1 | f64 | 0.65 ms | 0.67 ms | ~parity |
| `bench_apply.py --cases S --fields 64` | 64 | f64 | 82.8 ms | **2.23 ms** | **~37×** |
| same + `--dtype f32` / f32 CSR | 64 | f32 | 45.6 ms | **7.76 ms** | **~5.9×** |
| `bench_apply_workload.py` (2×80 fields) | 160 | f32 | 108.7 ms | **4.1 ms** | **~26×** |

a-compute-node (same benches, `OMP_NUM_THREADS=128`): 64f Mojo **2.33 ms** vs SciPy floor ~57 ms; workload 160f f32 **4.0 ms**.

### Apply — live GEPS (`pytest tests/horizontal/test_geps_ens_pres.py -m site7 -s`)

Stamp `2026080512` · GEPS `e1/.../ens.pres` · Z 0.25° → 1° L · float32 · compute-cluster

| Case | Cube | SciPy | Mojo | Speedup |
|------|------|------:|-----:|--------:|
| multi-var | 4 vars × 4 times × 8 lev = **128 fields**, 507 MiB | 58.7 ms | **10.9 ms** | **5.36×** |
| full column | `AirTemp` × **36** levels | 37.9 ms | **2.1 ms** | **18.36×** |

Open ~1.7 s · load 2.3 s · build 0.042 s. Asserts SciPy↔Mojo `rtol/atol=1e-5`.

### Apply — GDPS Dataset workers (pre-A10 SciPy; `scripts/bench_apply_ops_dataset.py`)

7 vars × 51 levels float32 → 1° L · `var_workers=1` **668 ms** → `var_workers=4` **366 ms** (**1.82×**). Re-run under Mojo default for updated A10+A8 numbers.

### Stencil build (`scripts/bench_mojo_stencil.py`)

| n_dst | method | NumPy | Mojo | Speedup |
|------:|--------|------:|-----:|--------:|
| 250 000 | bilinear | 0.023 s | **0.013 s** | **1.75×** |
| 250 000 | cubic | 0.134 s | **0.060 s** | **2.23×** |
| 1 000 000 | bilinear | 0.121 s | **0.067 s** | **1.81×** |

(From [#mojo-numpy-buffer-bug](#mojo-numpy-buffer-bug) / Mojo span enablement.)

### RPN projections P2.2 (`scripts/bench_rpn_grids_mojo.py`)

**Not covered by** `pixi run perf` (that suite is L→L / SpMV / conservative).
This script times Mojo vs forced-NumPy for the hot `rpn_grids` kernels and an
E→L weight build.

Host: **a-compute-node** · 128 job CPUs · **2026-08-06** · best-of-3 · `n=500_000`

| Case | NumPy | Mojo | Speedup |
|------|------:|-----:|--------:|
| `geographic_to_rotated_egrid` | 47.9 ms | **1.86 ms** | **~26×** |
| `ps_ll_to_xy` | 44.6 ms | **1.10 ms** | **~41×** |
| `t_ll_to_xy` | 37.0 ms | **1.02 ms** | **~36×** |
| E→L bilinear weight build (`n_dst=65_160`) | 10.5 ms | **5.39 ms** | **~1.9×** |

End-to-end build is smaller than the kernel ratios because stencil COO still
dominates after `ll_to_xy`. Reproduce:
`pixi run -e dev python scripts/bench_rpn_grids_mojo.py` (optional `--n`).

### U geometry (`scripts/bench_u_geometry.py` + gallery)

U→Z_global build ~50–57 s → **~2 s** after parallel KD + footprint-first panels (B2).

### Gallery type-matrix (`aether-gallery --type-matrix --force --workers 8`)

| Mode | Wall | Result |
|------|-----:|--------|
| Mojo forced off (legacy) | 60.9 s | 72/72 ok; ~42 s waiting on G_global FST opens |
| Mojo CSR apply + auto build | **58.2 s** | 72/72 ok; apply ~parity (1 field/job); still I/O-bound |
| **G1** parent preload `G_global` + per-worker cache | expect ≪58 s | one G FST open in parent; children seeded via spawn `initargs` |

---

## Optimization roadmap (apply-first)

| ID | Change | Status | Expected win | Bench |
|----|--------|--------|--------------|-------|
| A0 | SciPy CSR apply | **done** | ms vs seconds | historical |
| A1 | `Weights.csr()` cache | **done** | large on reuse | `bench_apply.py` |
| A2 | Avoid C-copy on matvec result | **done** | ~2.9× multi-field | `bench_apply.py` |
| A3 | Cache `touched` | **done** | ~2× single-field | `bench_apply.py` |
| A4 | auto result dtype (f32 out); SpMV f64 (#44) | **done** | halves output storage; SpMV stays f64 | `bench_apply_workload.py` |
| A5 | Mojo COO as default | **superseded by A10** | — | — |
| A6 | GPU apply | deferred | huge batches | — |
| A7 | Chunked multi-RHS | **done** | no OOM on huge cubes | workload |
| A8 | Dataset `var_workers` | **done** | ~1.6–1.8× | ops Dataset |
| A10 | Pure Mojo CSR SpMV | **done** | multi-field ≫ SciPy; **default** | benches + GEPS |
| B0–B2 | Vectorized / Mojo stencil + U KD | **done** | build / U geometry | stencil + U benches |
| P2.2 | Mojo `rpn_grids` projections | **done** | ~26–41× kernels; ~2× E→L build | `bench_rpn_grids_mojo.py` |
| G0 | Gallery spawn pool | **done** | ~61 s / 72 jobs | gallery |
| G1 | Cache G opens (lazy + parent seed) | **done** | reclaim ~40 s G open wave | type-matrix |

### Why A2 / A3 (a-compute-node)

`(mat @ flat.T).T` is F-ordered; forcing C-contiguous copied the whole cube.
A2 reshapes via `moveaxis`; A3 caches `Weights.touched()`. Case S 64-field
production apply 235 ms → **81 ms**.

---

## Validation — are we faithful?

Point colleagues at [`validation.md`](validation.md) for full detail. Short map:

| Gate | Command | Proves | Tolerance / note |
|------|---------|--------|------------------|
| **Mojo CSR ↔ SciPy** | `pytest tests/horizontal/test_mojo_csr_apply.py` | Same bilinear apply, float64 SpMV, 1 & 5 fields | f64 `1e-12` |
| **Mojo CSR ↔ SciPy (ops)** | `pytest tests/horizontal/test_geps_ens_pres.py -m site7 -s` | Live Z→L GEPS cubes | `1e-5` + printed timings |
| **Mojo ↔ NumPy COO (H0)** | `pytest tests/horizontal/test_mojo_parity.py` / `pixi run test-synthetic` | Stencil weights identical | `max\|Δw\| ≤ 1e-12` |
| **Mojo ↔ NumPy projections (H0)** | `pytest tests/horizontal/test_rpn_grids_mojo_parity.py` | E / PS / T / Lambert | angular `1e-12`; Lambert m `1e-8` |
| **U panel paths** | `pytest tests/horizontal/test_u_perf_parity.py` | Footprint-first / KD / analytic Y | `allclose` |
| **Apply layout A2–A7** | `pytest tests/horizontal/test_apply_layout.py` | reshape / touched / f32 / chunked | `allclose` |
| **H1 geometry** | `pixi run test-horizontal` (`-m rmn_grid`) | lon/lat vs librmn `gdll` | float32-class |
| **H2 field product** | `pixi run test-georef` | aether ↔ georef `IR_*` | method tols in parity/horizontal.md |
| **H3 ezscint** | `pixi run test-ezscint` | nearest/linear vs `gdllsval` | float32 oracle |
| **Conservative** | `pytest tests/horizontal/test_conservative.py` + `test_conservative_curvilinear.py` | L/A/B + polygon Mojo↔NumPy | property / `1e-12` |
| **Vertical Mojo↔NumPy** | `test_vertical_mojo_parity.py` | Interp / levels | always-on |
| **Vertical vs rmn/vgrid** | `pixi run test-vertical` | Interp1D / vcodes | SSM |

Georef / ezscint parity is **numerical**, not bitwise (their paths are float32;
aether weights are float64). H2 children historically force Mojo **build** off
so the NumPy stencil is the oracle baseline — apply Mojo CSR is separately
gated by `test_mojo_csr_apply` / GEPS.

---

## Workload knobs (ops Dataset)

Typical: **~30 vars × 140 times × 80 levels**, weights reused via Parquet.

| Knob | Default | Effect |
|------|---------|--------|
| float32 input / `AETHER_APPLY_DTYPE` | auto-match f32 **result** (SpMV f64, #44) | half output storage; weights stay f64 |
| `AETHER_APPLY_FIELD_CHUNK` | auto (512 MiB) | single-shot or chunked SpMV |
| `AETHER_APPLY_VAR_WORKERS` | auto ≤4 | parallel Dataset vars |
| `reuse_weights=True` | — | build once, apply many |

---

## Baselines — case L (larger dest)

`scripts/bench_apply.py --cases L` · 0.5°→0.25° · `n_dst=1038240`

| Path | fields | after (ms) |
|------|-------:|-----------:|
| raw CSR | 1 | 3.2 |
| apply scipy | 1 | **3.1** |
| raw CSR | 64 | 345 |
| apply scipy | 64 | **346** (at floor) |

(Re-run with `--backend mojo` after A10 for Mojo L numbers.)

---

## Workflow for a new optimization

1. Run the cited bench on **main** → paste into this file if missing.
2. Implement; keep numerics gated by the validation table above.
3. Re-run the **same** flags on the same host class.
4. Update roadmap status + dated row.
5. One-line note in `DEV_LOG.md` if non-obvious.

---

## Related

- [`validation.md`](validation.md) — fidelity hub
- [`parity/horizontal.md`](parity/horizontal.md)
- [`parity/vertical.md`](parity/vertical.md)
- [`checklist.md`](implementation/checklist.md) · [`science-progress.md`](implementation/science-progress.md) · [`DEV_LOG.md`](implementation/DEV_LOG.md)
- Scripts: [`bench_apply.py`](../scripts/bench_apply.py) · [`bench_apply_workload.py`](../scripts/bench_apply_workload.py) · [`bench_apply_ops_dataset.py`](../scripts/bench_apply_ops_dataset.py) · [`bench_mojo_stencil.py`](../scripts/bench_mojo_stencil.py) · [`bench_u_geometry.py`](../scripts/bench_u_geometry.py) · [`bench_rpn_grids_mojo.py`](../scripts/bench_rpn_grids_mojo.py)
- Tests: [`test_mojo_csr_apply.py`](../tests/horizontal/test_mojo_csr_apply.py) · [`test_geps_ens_pres.py`](../tests/horizontal/test_geps_ens_pres.py) · [`test_mojo_parity.py`](../tests/horizontal/test_mojo_parity.py) · [`test_rpn_grids_mojo_parity.py`](../tests/horizontal/test_rpn_grids_mojo_parity.py)

---

## Appendix: Mojo ↔ NumPy buffer access bug {#mojo-numpy-buffer-bug}

Zero-copy Mojo access to preallocated NumPy arrays is unblocked. The stencil
build now runs in Mojo for large destination grids and beats NumPy.

**Status (2026-08-05):** fixed on Mojo `1.0.0b3.dev2026080406` / numpy `2.5.1`.
Production stencil build uses Mojo above `n_dst ≥ 65_536`
(`src/aether/build.py`). Closed under P2.1 (see
[`checklist.md`](implementation/checklist.md) Todo for remaining items).

### Root cause

Not corrupt *stores*. It was a **read-after-free of the source array**.

```mojo
UnsafePointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(py=arr.ctypes.data))
```

carries an **untracked origin**, so it does not keep `arr` alive. After the
pointer was taken, the numpy object's last tracked use was over and Mojo
destroyed it; numpy freed the buffer and the allocator wrote free-list
metadata into its first bytes. The kernel loop then read that freed memory.

That is why the symptom looked like "the float64 weight channel is garbage":
`weight[i] = fx[i] * 0.5` was computed from a freed `fx`, so the first few
weights came out as heap addresses or zeros while the rest were fine, and the
`row`/`col` channels (pure stores, no read) always looked correct.

The fix is the supported API, `std.python.numpy.from_numpy_array`, whose span
origin is tied to the numpy binding so the compiler keeps the array alive:

```mojo
from std.python.numpy import from_numpy_array

var fx_s = from_numpy_array[DType.float64](fx)      # zero-copy borrow
var w_s = from_numpy_array[DType.float64](weight)   # mutable → writes visible to numpy
w_s[i] = fx_s[i] * 0.5
```

Mutability follows the binding: bind a function argument to a local `var`
before borrowing if you need to write into a caller-provided array.

### Evidence (isolation ladder)

`scripts/mojo_numpy_pointer_repro/` — `pixi run python run_repro.py` prints a
case × size matrix. Sizes 1 / 2 / 8 / 64 / 4096 / 65536.

| Case | ≤ 64 | ≥ 4096 | Reads a numpy buffer? |
|------|------|--------|-----------------------|
| `fill_f64`, `fill_i64`, `fill_f64_parallel` | ok | ok | no |
| `two_write_f64`, `two_write_i64_f64`, `three_write_no_read` | ok | ok | no |
| `apply_prealloc_pointer` | ok | ok | no |
| `read_one_write_f64` | ok | **FAIL** | yes |
| `stencil_like`, `stencil_like_parallel` | ok | **FAIL** | yes |
| `stencil_like_list_fx`, `stencil_like_bitcast` | ok | **FAIL** | yes |
| `stencil_like_keepalive` (touches objects after the loop) | ok | ok | yes |
| `stencil_like_reacquire` (pointer re-taken each iteration) | ok | ok | yes |
| `span_*`, `option_c_*` (supported API) | ok | ok | yes |

Every failure reads a numpy buffer through a raw pointer; every case that
keeps the object alive (or uses spans) passes. Pure-store cases never failed,
which had previously pointed the investigation at the wrong channel. Small
sizes pass because the freed block is not recycled quickly enough to be
observed.

### Results

| Date | Mojo version | Repro | Apply→prealloc | Build @250k vs NumPy | Notes |
|------|--------------|-------|----------------|----------------------|-------|
| 2026-08-05 | 1.0.0b3.dev2026080406 | all cases ok (span API) | ok, serial + `parallelize` | **1.75× faster** (bilinear) | raw-pointer reads still fail ≥4096 by design, kept as regression cases |

Stencil build, src `512×384`, best of 3 (seconds):

| n_dst | method | NumPy | Mojo span | speedup |
|-------|--------|-------|-----------|---------|
| 65 536 | bilinear | 0.005 | 0.004 | 1.35× |
| 250 000 | bilinear | 0.023 | 0.013 | 1.75× |
| 1 000 000 | bilinear | 0.121 | 0.067 | 1.81× |
| 250 000 | cubic | 0.134 | 0.060 | 2.23× |
| 1 000 000 | cubic | 0.509 | 0.302 | 1.69× |
| 250 000 | nearest | 0.005 | 0.004 | 1.23× |

Apply (4 fields, vs SciPy CSR), `max|Δ| = 8.9e-16`:

| n_dst | SciPy | Mojo | speedup |
|-------|-------|------|---------|
| 250 000 | 0.023 | 0.015 | 1.52× |
| 1 000 000 | 0.096 | 0.055 | 1.75× |

Reproduce: `pixi run python scripts/bench_mojo_stencil.py`.

### What shipped

- `src/aether_kernels.mojo`
  - `build_stencil_weights_fast` — span COO writeback into preallocated numpy
    buffers, worst-case allocation sliced to the filled prefix. Same emission
    order and zero-weight filtering as the list kernel.
  - `apply_weights` — all numpy access via `from_numpy_array` spans.
  - `build_stencil_weights` (list kernel) kept as the parity reference.
- `src/aether/_mojo.py` — `build_stencil(..., fast=True)` selects the span
  kernel, falling back to the list kernel when unavailable.
- `src/aether/build.py` — `MOJO_STENCIL_MIN_DST = 65_536`, env override
  `AETHER_BUILD_BACKEND=numpy|mojo|auto`, NumPy fallback on any Mojo error.
  Weights carry `meta["backend"] = "mojo_span" | "numpy_vectorized"`.
- `tests/horizontal/test_mojo_parity.py` — every case parametrized over both kernels,
  plus `test_mojo_fast_matches_list_kernel_large` (200k dests, well past the
  4096 threshold where the old bug appeared).

Apply still defaults to SciPy CSR historically; production now defaults to Mojo
CSR with SciPy fallback — see Highlights above.

### Guidance for new kernels

1. Use `from_numpy_array[DType.…](arr)` for every numpy buffer, read or write.
2. To write into a caller-provided array, rebind first: `var a = arg`, then
   borrow `a` (an argument is an immutable borrow, so its span is read-only).
3. `from_numpy_array` requires 1-D, C-contiguous, writable, exact dtype —
   `_writable_1d(np, obj, dtype)` in `aether_kernels.mojo` normalizes that.
   Reshape 2-D arrays with `.reshape(-1)` (a view, so writes propagate).
4. Under `parallelize`, capture `span.unsafe_ptr()` but keep the span itself
   live past the kernel (e.g. a `len(span)` guard) so the array is not freed.
5. Never rebuild `UnsafePointer(unsafe_from_address=arr.ctypes.data)`.

The remaining `_f64_ptr` / `_i64_ptr` / `_u8_ptr` helpers were removed after
vertical migration; conservative build uses Python list accumulation and never
called them. See [#vertical-mojo](#vertical-mojo).

## Vertical Mojo {#vertical-mojo}

**Status (2026-08-05):** FindPos / Interp1D / Extrap1D / `levels` use
`from_numpy_array` spans + `parallelize` over `n_ij` (threshold `n_ij > 4096`),
native `log`/`exp`, and column-major loop order. Visint cubes go through public
`levels()`; surface FindPos + clamped cubics use Mojo when available.

| Check | Command |
|-------|---------|
| Mojo↔NumPy | `pytest tests/vertical/test_vertical_mojo_parity.py` |
| Surface / Visint V0 | `pytest tests/vertical/test_vertical_surface.py tests/vertical/test_vertical_visint.py` |
| Oracle V1–V2 | `pixi run test-vertical` (SSM) |

Quick host timing (a compute node · 2026-08-05): `find_pos` + `interp_linear` on
`n_ij=20 000`, 80→50 levels ≈ **61 ms/iter** after reload.
