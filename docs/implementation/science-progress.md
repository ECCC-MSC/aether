# Scientific progress

Curated engineering record of **problems → diagnosis → solution → proof**.
Oldest first (implementation narrative).

| Doc | Role |
|-----|------|
| [checklist.md](checklist.md) | Living checkboxes (todo / done) |
| [parity/horizontal.md](parity/horizontal.md) / [vertical.md](parity/vertical.md) | Fidelity evidence, tols, SSM |
| [DEV_LOG.md](DEV_LOG.md) | Raw diary (newest first) |
| **This file** | Scientific incidents worth re-reading |

Entry template: Context · Problem · Diagnosis · Solution · Proof · Follow-ups.

---

## 2026-08-04 — Project bootstrap and early DX

### Context
Greenfield Mojo + NumPy remapper aimed at georef / librmn semantics without
linking CMC C libs into the OSS package.

### Problem
Need a reproducible editable env, importable kernels, and honest licensing.

### Solution
Pixi + hatch; `aether_kernels` shared library; LGPL-3.0-or-later + document georef as
algorithmic inspiration (BSD). Typed errors; gallery / coverage CLIs landed
soon after.

### Proof
`pixi run test`; `import aether`; conda/internal conda publish path in
[packaging.md](packaging.md).

---

## 2026-08-04 — Mojo import and buffer pitfalls

### Context
Early Mojo extension loading and COO writeback.

### Problem
(1) `import` inside `try` illegal in Mojo. (2) Circular `__version__` import.
(3) Writing COO into preallocated NumPy via raw `UnsafePointer` produced
pointer-shaped garbage / zeros above ~4k destinations — Mojo build stayed off.

### Diagnosis
`UnsafePointer(unsafe_from_address=…)` uses `MutUntrackedOrigin`; Mojo dropped
the NumPy object, the allocator reused the buffer, and the loop read free-list
metadata. Stores were fine; **reads** of a dead buffer were not.

### Solution
Use `std.python.numpy.from_numpy_array` so the span origin keeps the array
alive. Fast stencil path + enable Mojo build for `n_dst ≥ 65_536`
(`AETHER_BUILD_BACKEND`). Details:
[performance.md#mojo-numpy-buffer-bug](performance.md#mojo-numpy-buffer-bug).

### Proof
`scripts/mojo_numpy_pointer_repro/`; `scripts/bench_mojo_stencil.py` (~1.75×
bilinear @ 250k); H0 `tests/horizontal/test_mojo_parity.py`.

---

## 2026-08-04 — Horizontal fidelity harness (H0–H3)

### Context
Need float64 self-checks plus float32-class product claims vs librmn/georef.

### Problem
Georef SEGVs on a second `interp` in-process; ezscint grid tables can pollute
forked H2 children if mixed in one pytest process.

### Solution
Layered markers: H0 property/Mojo COO; H1 `gdll`; H2 georef field matrix in
**children**; H3 `gdllsval`. `test-horizontal` runs **three** processes:
georef → rmn_grid → ezscint. Later: children use **spawn** (multi-threaded
parent + fork SEGVs FST scenarios).

### Proof
`pixi run test-parity` on compute node; `test-georef` / `test-ezscint`.
Evidence: [parity/horizontal.md](parity/horizontal.md).

---

## 2026-08-04 — Rectilinear conservative

### Context
Match georef `IR_CONSERVATIVE` / normalized on L/A/B.

### Problem
Need spherical overlap weights `w = A_overlap / A_source`, not AGG proxies.

### Solution
NumPy (+ Mojo for large `n_dst`) edge-based conservative COO; H0 identity/mass
tests.

### Proof
`tests/horizontal/test_conservative.py`.

---

## 2026-08-04 → 08-05 — Vertical M0–M6

### Context
Column remapping vs pinned Interp1D / vgrid / ZRef / TestVI.

### Problem
Horizontal georef SSM ≠ vertical nvhpc Interp1D ≠ intel vgrid — one mixed load
fails. No live `N_Visint` in SSM (static `.a` only). ZRef options are sticky /
process-global.

### Diagnosis
Must phase SSM reloads (`test-parity`). Visint asserted vs **composed**
Cvgd+Interp1D. Surface is dual-coordinate (FindPos on lnP; SL + Extrap1D on
height). TestVI 12/14/15 goldens are the **error path** (missing Y), not
physics.

### Solution
Ship M0→M6 kernels + facades; V0 always-on; V1/V2/V3 oracle markers; fork/spawn
per ZRef cell; force NumPy build in oracle children.

### Proof
`pixi run test-vertical` / `test-georef-vertical`; surface goldens in
`test_vertical_surface.py`. Report: [parity/vertical.md](parity/vertical.md).

---

## 2026-08-05 — Gallery pool hang (fork + oversubscription)

### Context
Type-matrix gallery with `--workers 8`.

### Problem
Pool deadlocked with zero output after parent had loaded fst-xarray / librmn.

### Diagnosis
`ProcessPoolExecutor` defaulted to **fork**; children inherited locks without
owning threads. Nested `cKDTree(workers=-1)` × 8 jobs oversubscribed cores.

### Solution
**Spawn** context; `AETHER_KD_WORKERS=1` in pool children; heartbeats.

### Proof
72/72 type-matrix jobs; [DEV_LOG](DEV_LOG.md) 2026-08-05 gallery timing entry.

---

## 2026-08-05 — Apply path A2–A10 (Mojo CSR)

### Context
Production apply was SciPy CSR; Mojo had a slow COO walker.

### Problem
Multi-field cubes (GEPS, Dataset vars) were apply-bound; need SciPy parity and
large speedups without breaking f32/f64.

### Diagnosis
SciPy `csr_matvec` is the right kernel; multi-RHS wants **field-parallel** SpMV
(not cube transpose). Layout copies and missing touched masks added overhead.

### Solution
- A2/A3: reshape without forced C-copy; cache touched mask  
- A4/A7: f32 path + chunked RHS  
- A8: Dataset `var_workers` with BLAS caps per worker  
- **A10:** Mojo `apply_weights_csr` (SciPy `csr.h` port); default
  `AETHER_APPLY_BACKEND=mojo` with SciPy fallback; `Weights.csr_buffers`

### Proof (a-compute-node / compute-cluster)

| Workload | SciPy | Mojo | Speedup |
|----------|------:|-----:|--------:|
| Synthetic S, 64× f64 | 82.8 ms | 2.23 ms | ~37× |
| Workload 160× f32 | 108.7 ms | 4.1 ms | ~26× |
| GEPS 128× f32 | 58.7 ms | 10.9 ms | ~5.4× |
| GEPS AirTemp × 36 | 37.9 ms | 2.1 ms | ~18× |

Tests: `test_mojo_csr_apply.py`, `test_geps_ens_pres.py` (`-m site7`).
Scoreboard: [performance.md](performance.md), [perf/](perf/).

---

## 2026-08-05 — Vertical Mojo spans

### Context
Vertical kernels still used ctypes `_f64_ptr` and serial column loops.

### Problem
Visint cubes / surface FindPos bypassed Mojo; latent buffer bugs same class as
horizontal stencil.

### Solution
Migrate FindPos / Interp / Extrap / `levels` to `from_numpy_array` +
`parallelize` over `n_ij`; remove dead ctypes helpers.

### Proof
Vertical Mojo/surface/visint suites green;
[performance.md#vertical-mojo](performance.md#vertical-mojo).

---

## 2026-08 (later) — O / U / B / X product grids

### Context
H2 matrix incomplete for ORCA, Yin-Yang, pole-inclusive B, positional X.

### Problem
O needs WithinCell + scalable KD; U flat getll→Y is wrong; B poles must match
georef `Δlon=360/(ni−1)`; X shares O mesh tagged positional.

### Solution
O Mojo `ll_to_xy` + stride-2 KD (`AETHER_O_KD_STEP`); `from_yin_yang` panel
merge; pole-inclusive B; X attach via positional axes; gallery CI FST
fallbacks.

### Proof
H2 `o_to_l` / `u_to_l` / `synth_b_to_l`; `test_o_fst` / `test_x_fst`; checklist
Done “Horizontal product grids”.

---

## 2026-08 — Curvilinear conservative vs georef

### Context
Z/E/#/O/X need polygon overlap; georef 1.6.0 often rejects HRDPS Z→L
`IR_CONSERVATIVE`.

### Problem
Cannot claim H2 field parity for curvilinear AGG until upstream accepts the
method; aether still needs a correct builder.

### Solution
Convex polygon clip (Sutherland–Hodgman) + spherical areas; Mojo twin at
`n_dst ≥ 50k`; H0 Mojo↔NumPy COO; H2 keeps conservative skips for
stencil-only / rejected scenarios.

### Proof
`test_conservative_curvilinear.py`; gallery-conservative; standing exclusions
in [parity/horizontal.md](parity/horizontal.md).

---

## 2026-08 — MaskYY and UV

### Context
U overlap ownership and wind rotation.

### Problem
Closer-panel KD ≠ georef MaskYY yin window; scalar UU remap wrong on rotated
grids.

### Solution
`grids/yymask.py` Define window `AX∈[45,315]`, `AY∈[-45,45]`; yin-priority
merge in `regrid_u_panels`. `Regridder.apply_uv` (InterpUV + weightindex).

### Proof
`test_yymask.py`, `test_uv.py`; U/N/S H2 UV landed later (see UV H2 entry).

---

## 2026-08-06 — Test suites + H2 spawn SEGV

### Context
Flat `tests/test_*.py` vs H/V mental model; `test-parity` H2 failures after
Mojo-threaded parents.

### Problem
(1) Always-on vs oracle suites unclear. (2) `fork` after Mojo/OpenMP:
multi-threaded parent → child exit −11 on FST scenarios (`hrdps`/`o`/`u`).
(3) Some `pytestmark` lines trapped inside docstrings → false deselects.

### Solution
`tests/horizontal|vertical` + markers `h0`/`v0`; `aether-test` CLI;
`run_in_fork` → **spawn**; fix docstring marks. Perf host meta uses job
affinity / `PBS_NCPUS` (RAM still best-effort).

### Proof
`pixi run test` → 277 h0+v0; `test-parity` all phases green (expected skips
only); [perf/scoreboard.md](perf/scoreboard.md).

---

## 2026-08-06 — Mojo hot `rpn_grids` (P2.2)

### Context
Remap stencil build spends wall time in projection `ll_to_xy` for E/Z/#/Y/U
(rotated), N/S (polar stereo), T, and `!` (Lambert). `O` already had a Mojo
path; other `rpn_grids` kernels were NumPy-only.

### Problem
Python Grid handlers must stay unchanged; Mojo must match NumPy reference
(including PS opposite-pole non-finite, T 1-based indices, distinct Earth
radii) with NumPy fallback when the extension is missing.

### Solution
Mojo kernels in `aether_kernels.mojo` + `_mojo` wrappers; try/except inside
`rpn_grids` function bodies (identity E short-circuit stays in Python).
Lambert uses `math.pow` sequentially for `**` parity (same spirit as V2
`np.log` for Cvgd).

### Proof
H0 `tests/horizontal/test_rpn_grids_mojo_parity.py` (angular/index `≤ 1e-12`;
Lambert metres `≤ 1e-8` ULP); checklist **P2.2** Done. Bench (a-compute-node,
`scripts/bench_rpn_grids_mojo.py`): kernels ~26–41× vs NumPy at 500k points;
E→L weight build ~1.9× (stencil still dominates) — [performance.md](performance.md).

---

## 2026-08-06 — Gallery G1 type-rep FST cache

### Context
Type-matrix with `--workers 8` spent ~40 s wall on parallel `G_global` FST
opens (spawn children share no parent cache).

### Problem
Each job called `_load_type_rep_*` → `open_fst`; eight G→\* jobs ≈ eight cold
opens of the same Gaussian file.

### Solution
Process-local `_TYPE_REP_CACHE` (one open fills field + grid_only). Parent
preloads `G_global` and seeds children via `_pool_init(initargs=(seed,))`.

### Proof
H0 `test_type_rep_cache_opens_once` / `test_type_rep_cache_synthetic_no_open`;
checklist **G1** Done. Re-time:
`aether-gallery --type-matrix --force --workers 8`.

---

## 2026-08-06 — UV H2 georef / U / N/S / YY field parity

### Context
MVP `apply_uv` (InterpUV + weightindex) was H0-only; checklist still open for
georef UV, N/S, and Yin-Yang panels.

### Problem
Scalar UU remap is wrong on rotated / stereo / YY. Need product-path parity
vs georef 1.6.0 without waiting on Q5 colleague answers.

### Solution
Q5 defaults: match georef `InterpUV` / `InterpYYUV`; analytic EN→grid wind.
N/S `UV2WD`/`WD2UV` via `ps_dlon` (librmn). U panels: MaskYY merge of
speed/direction then `WD2UV` (`apply_uv_interpuv_yy`). Oracle
`georef_interpuv` calls C with correct VV (stock Python binding passed UU
twice).

### Proof
H0 `test_uv.py` (14); H2 `test_georef_uv_field_parity` (14 pass, 1 skip:
`u_to_l` bilinear georef SEGV). Checklist UV H2 Done; Q5 answered in
[open-questions](parity/open-questions.md).

---

## 2026-08-06 — Lambert `!` igaxg95 gribtable decode

### Context
`!` projection math worked with explicit latin1/2/corner/dx/dy; checklist
still required `ig1`→params like librmn.

### Problem
`!` is not cigaxg packing — `igaxg95` looks up a text **gribtable** by GRIB
code (`ig1`; optional center `ig2`).

### Solution
`aether.gribtable` loads `./gribtable` / `$CMCCONST` / `$ARMNLIB/data` / package
fixture; `decode_lambert_ig_params` maps `H` rows like `ez_llflamb`.
`BangHandler.from_rpn` fills missing kwargs from the table (explicit wins).

### Proof
H0 `test_decode_lambert_ig_from_fixture` / `test_decode_lambert_unknown_ig_raises`;
checklist item Done.

---

## 2026-08-06 — M TIN H0; defer Q/W/R

### Context
Checklist bundled `M`/`Q`/`W`/`R`. Only **M** is needed now; the rest are
product questions for colleagues.

### Problem
`Y` nearest ≠ TIN; structured stencils wrong for triangle meshes.

### Solution
`MHandler` + `attrs["idx"]`; `_build_m_weights` KD seed + georef `Bary_Get`
nearest/linear COO. **Q**/**W**/**R** → open-questions **G8**.

### Proof
H0 `tests/horizontal/test_m_tin.py` (6); checklist M Done.
