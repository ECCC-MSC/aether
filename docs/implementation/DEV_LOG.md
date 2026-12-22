# Aether DEV Log

Living diary of day-to-day notes (newest first).

**Curated scientific record:** [science-progress.md](science-progress.md)
(problem → diagnosis → solution → proof, oldest first).
**Checkboxes:** [checklist.md](checklist.md).

---

## 2026-10-02 — KD nearest tie-break + src_idx lock (#39)

### Problem
After #38 (`far_gate=False`), weong2zarr G4 still had ~O(10) dest mismatches
vs xESMF `nearest_s2d` on gdps→hrdps / gdps→caps: true equidistant donors
(chord Δ ~1e-17), SciPy `k=1` pick was tree-order, not deterministic.

### Solution
`curvilinear_nearest_xy` queries `k≤4` and among neighbors within
`KD_TIE_ABS_EPS` / `KD_TIE_REL_EPS` of the nearest chord picks the **minimum
flat source index**. Escape hatch: `Weights.from_nearest_src_idx` (+
`assert_nearest_src_idx`) to lock/import an external dense `col[n_dst]` map.

### Proof
`tests/horizontal/test_kd_tie_break.py`. Docs: [flags.md](guide/flags.md),
[gotchas.md](guide/gotchas.md).

---

## 2026-10-02 — KD far-gate opt-out (#38)

### Problem
weong2zarr nearest parity vs xESMF `nearest_s2d` failed on production dest
domains: curvilinear KD far-gate set NaN for queries farther than ~1 source
cell, so stencil left those dests empty (`missing`). Nested fixtures inside
the source footprint already matched.

### Solution
Keep far-gate **on** by default (footprint-safe). Opt out via
`AETHER_KD_FAR_GATE=0`, `override_kd_far_gate(False)`, or
`Regridder`/`build_weights(..., far_gate=False)`. Residual near-tie donor
mismatches (~1e-8 chord) vs xESMF are not guaranteed identical.

### Proof
`tests/horizontal/test_kd_far_gate.py` (gate on → NaN; off → full nearest
coverage). Docs: [flags.md](guide/flags.md), [gotchas.md](guide/gotchas.md).

---

## 2026-08-05 — Vertical Mojo: spans, parallelize, wiring

### Problem
Vertical kernels were feature-complete but still used ctypes `_f64_ptr`,
serial column loops, and `np.log`/`np.exp` in hot paths. Visint cubes and
surface FindPos/cubics bypassed Mojo entirely.

### Solution
Migrated FindPos / Interp1D / Extrap1D / `levels` to `from_numpy_array` spans
+ `parallelize` over `n_ij` (serial fallback walks all worker chunks). Native
`log`/`exp`; force mask as `uint8`. `levels_visint_lnp_mb` → public `levels()`
then mb/ln shift; `_surface_extrap` uses `_mojo` for FindPos + clamped cubics.

### Proof
`pytest` vertical Mojo/surface/visint/levels: 57 + 13 passed (9 SSM skips);
conservative still green after removing unused ctypes helpers.
Notes in [performance.md#vertical-mojo](performance.md#vertical-mojo);
checklist span-migration item closed.

---

## 2026-08-05 — Live GEPS ens.pres: Mojo CSR vs SciPy

### Problem
Need an ops-shaped proof that A10 wins on real ensemble pressure cubes, not
only synthetic `global_latlon` benches.

### Solution
`tests/horizontal/test_geps_ens_pres.py` (`-m site7 -s`): open GEPS `e1/.../ens.pres`
stamp `2026080512` (trimmed 6 leads × 2 members), print dims, remap a
multi-var / multi-time / multi-level slice and a full 36-level column with
both backends; assert parity.

### Proof (compute cluster)
Dataset `Z` PRESSURE `vertical=36, lon=1440, lat=721, member=2, time=41`.
128-field cube (4 vars × 4×8): SciPy **58.7 ms** → Mojo **10.9 ms** (**5.36×**).
`AirTemp` × 36 lev: **37.9 → 2.1 ms** (**18.4×**). Gallery with Mojo enabled:
72/72 in 58.2 s (apply not the wall). Numbers in [[performance.md](performance.md)](performance.md).

---

## 2026-08-05 — Apply A10: Pure Mojo CSR SpMV

### Problem
Production apply was SciPy CSR. Mojo only had a COO walker with per-worker
`n_dst` scratch — slower than SciPy on 1-field and not competitive on cubes.

### Solution
Branch `csr`: port SciPy `csr.h` `csr_matvec` into `apply_weights_csr`
(row-parallel for 1-field; **field-parallel** SpMV for multi-RHS — no cube
transpose). `Weights.csr_buffers(dtype)` caches int64 indptr/indices + f32/f64
data. Default `AETHER_APPLY_BACKEND=mojo` with SciPy fallback. Fixed legacy
`fn _emit_bilin_ptr` → parametric-origin `def` so current Mojo compiles.

### Proof (a-compute-node, case S)
1-field f64: 0.67 vs 0.65 ms (parity). 64-field f64: **2.23 vs 82.8 ms (~37×)**.
Workload 160-field f32: **4.1 vs 108.7 ms (~26×)**. Parity tests in
`tests/horizontal/test_mojo_csr_apply.py`. Live GEPS ens.pres (compute cluster): **5.4×** /
**18×** — see entry above and [[performance.md](performance.md)](performance.md).

---

## 2026-08-05 — Apply A8: Dataset multi-var thread pool

### Problem
`Regridder(ds)` remapped variables serially. Ops cubes are many vars × levels;
BLAS already saturates one matvec, but independent vars can overlap if each
worker caps its own BLAS threads.

### Solution
`Regridder(var_workers=)` / `AETHER_APPLY_VAR_WORKERS` / auto (≤4).
`ThreadPoolExecutor` + optional `threadpool_limits` per worker. Warm
`csr`/`touched` once before dispatch.

### Proof
Synthetic 8×80f f32: 464 → **284 ms** (~1.6×). Real GDPS 7 vars × 51 lev
f32 → 1° L: 668 → **366 ms** (**1.82×**). See [performance.md](performance.md),
`scripts/bench_apply_ops_dataset.py`.

---

## 2026-08-05 — Apply A4/A7: float32 + chunked multi-RHS for Dataset cubes

### Problem
Ops Datasets are ~30 vars × 140 times × 80 levels. Naively
`mat @ flat.T` with `n_fields=11200` builds an `(n_dst, n_fields)` temporary
(tens of GB on 1M-point dests). Also float64 doubles bandwidth vs FST float32.

### Solution
- **A7** `apply_field_chunk`: single-shot when `(n_dst×n_fields×itemsize)` fits
  a 512 MiB budget; otherwise chunked CSR matvecs into a preallocated out.
  Override: `AETHER_APPLY_FIELD_CHUNK`.
- **A4** apply dtype: `Regridder(apply_dtype=...)`, `AETHER_APPLY_DTYPE`, or
  auto float32 when the input array is float32. Cached `Weights.csr(float32)`.

### Proof (`scripts/bench_apply_workload.py`, case S, 2×80 fields)
f64 217 ms / var → f32 **109 ms** (~2×). Projected 30×140×80 apply-only
~3.8 min (f32) vs ~7.6 min (f64) on this host. Details: [[performance.md](performance.md)](performance.md).

---

## 2026-08-05 — Apply A2/A3: no C-copy + cached touched mask

### Problem
Multi-field SciPy apply was ~3× slower than raw `CSR @ X` because
`(mat @ flat.T).T` is F-ordered and `np.ascontiguousarray` copied the whole
`(n_fields, n_dst)` block. Single-field also rebuilt `touched[row]` every call.

### Solution
- `apply_weights_vectorized` returns the F-view; `reshape_apply_out` rebuilds
  `(n_fields, ny, nx)` via `moveaxis` of a `(*spatial, n_fields)` view (usually
  zero-copy, value-identical to the old C path).
- `Weights.touched()` caches the destination mask (with `csr()`).

### Proof (`scripts/bench_apply.py`, a-compute-node)
Case S 64 fields: **235 → 81 ms**; 1 field: **1.41 → 0.62 ms**. Scoreboard:
[[performance.md](performance.md)](performance.md). Tests: `tests/horizontal/test_apply_layout.py`.

---

## 2026-08-05 — Type-matrix 72-job timing (open/build/apply/plot)

### Run
```
pixi run -e dev aether-gallery --type-matrix --force --workers 8
```
Wall clock **60.9s** · 72/72 ok · spawn pool, `AETHER_KD_WORKERS=1` per child.
Per-job line now reports `open · build · apply · plot`.

### What the seconds actually buy
| Stage | Typical | Notes |
|-------|---------|-------|
| build | 0.01–1.3s | U→Z_global peak ~1.3s (was ~50s before footprint-first + KD workers) |
| apply | 0.001–0.8s | SciPy CSR; negligible vs I/O and plot |
| plot | 0.3–6s | matplotlib Agg triptych; occasional spikes under load (~20s once) |
| open | 0.03–27s | **dominates wall clock for G_global** |

### Why ~42 of the 60s wall are “one” bottleneck
At **42s** elapsed the pool reported `48/72 done · 24 in flight` — the remaining
work was almost entirely **G_global** jobs. Those eight remaps each reopen the
same Gaussian FST in a fresh spawn child:

| Job | open | build | apply | plot |
|-----|------|-------|-------|------|
| G→L_global | **17.4s** | 0.05s | 0.001s | 2.8s |
| G→Z_global | **12.4s** | 2.57s | 0.55s | 10.8s |
| G→U_global | **26.0s** | 0.59s | 0.24s | 3.9s |
| G→B_global | **22.6s** | 0.11s | 0.01s | 1.5s |
| G→Z_regional | **27.3s** | 0.28s | 0.06s | 1.7s |
| G→N_regional | **7.2s** | 0.01s | 0.001s | 1.9s |
| G→L_regional | **26.2s** | 0.68s | 0.08s | 3.2s |
| G→A_global | **26.0s** | 0.09s | 0.03s | 1.6s |

Coefficient math for G is already fast (build+apply usually &lt;1s). The wall
time is FST open contention: 8 workers × large G file × spawn (no shared
parent cache) ≈ the last ~40s of the run. Non-G jobs finish early; the
heartbeat at 42s is waiting on that G open wave.

Also fixed while reading these panels:
- **N shift** — `Grid.from_dataset` preferred CF `straight_vertical_longitude_from_pole`
  over librmn `fst_dgrw` (`dgrw = −(svl+90)`). Prefer `fst_dgrw` when present.
- **Z_regional “missing data”** — remaps are full; gallery then masks with the
  dest file’s own field (e.g. SignificantWaveHeight ocean-only ≈36% finite).

### Next (optional)
Cache G_global (and other heavy) type-rep grids/fields once per worker, or
serialize G opens, so the 8×27s open tax is not paid in parallel.

---

## 2026-08-05 — U-grid / gallery geometry speedup (P2.3)

### Problem
Type-matrix gallery builds spent ~50s on `U_global→Z_global` (and 10–17s on
other large U→dst jobs). Mojo stencil/apply were already sub-second; the sink
was SciPy `cKDTree` in `curvilinear_nearest_xy` for Yin-Yang `Y` panels,
queried over the **entire** destination twice, with `workers=1`.

### Solution
1. `workers=-1` on all `cKDTree.query` calls (`grids/_common.py`, gallery helpers).
2. Footprint-first `_regrid_u_panels`: mask dest, remap only in-footprint points
   via a subset `Y` dest; vectorized lon unwrap; analytic pole path when poles
   exist.
3. `YHandler.ll_to_xy` prefers `rotated_egrid_ll_to_xy` when pole + axes are set
   (`_y_panel_from_u` derives axes from rotated panel lon/lat).
4. Gallery type-matrix `ProcessPoolExecutor` (`--workers` / `AETHER_GALLERY_WORKERS`).
5. Mojo: fixed-slot parallel `build_stencil_weights_fast`; single-field apply
   parallelizes over nnz chunks with private buffers; `Weights.csr()` cache for
   SciPy apply.

Microbench (`scripts/bench_u_geometry.py`, ~260k dest): full-panel KD ~6s vs
footprint-first U remap ~0.85s. Mojo stencil/apply benches still beat NumPy/SciPy.
Parity: `tests/horizontal/test_u_perf_parity.py` + existing mojo/cross-grid suites green.

### Follow-up: `--workers 8` hung with zero output
The first pooled run deadlocked before any job finished. Two causes, both fixed:

- `ProcessPoolExecutor` defaults to **fork** on Linux. `pick_all_type_reps`
  already loaded fst_xarray / librmn / HDF5 (17.6s) in the parent, and forking
  that state leaves children blocked on locks whose owning threads do not exist
  after the fork. Now uses a **spawn** context.
- Nested oversubscription: 8 children x `cKDTree(workers=-1)` on an 80-core box
  is ~640 threads. Added `kd_workers()` (`AETHER_KD_WORKERS`, default -1) and a
  `_pool_init` child initializer pinning KD/BLAS threads to 1, so parallelism is
  across jobs in pool mode and across cores in single-process mode.

Also added submit/heartbeat logging (30s) so pool mode reports progress instead
of looking dead. Smoke: `scripts/smoke_gallery_pool.py`.

---

## 2026-08-05 — Mojo numpy writeback unblocked; stencil build enabled (P2.1)

### Problem
Mojo weight build was pinned off because float64 data written into
preallocated numpy arrays came back as heap addresses or zeros above n≈4096,
so production used the list-accumulation kernel (~22–30× slower than NumPy)
and `build.py` kept `use_mojo = False`.

### Solution
The isolation ladder in `scripts/mojo_numpy_pointer_repro/` showed the stores
were never the problem: every failing case *reads* a numpy buffer through a
raw pointer, and every case that keeps the object alive passes
(`stencil_like_keepalive`, `stencil_like_reacquire`). Pure-store cases
(`three_write_no_read`, `two_write_*`) always passed.

Root cause: `UnsafePointer(unsafe_from_address=Int(py=arr.ctypes.data))` has
`MutUntrackedOrigin` and does not keep the numpy object alive. Mojo destroyed
the source array once its last tracked use was over, numpy freed the buffer,
the allocator wrote free-list metadata into the first bytes, and the loop read
that back. `weight[i] = fx[i] * 0.5` then produced pointer-shaped garbage in
the first few weights while `row`/`col` stayed clean — which is exactly why the
investigation had been aimed at the wrong channel.

Fix is the supported API, `std.python.numpy.from_numpy_array`: the span's
origin is tied to the numpy binding, so the array is kept alive and writes are
visible to numpy. Added `build_stencil_weights_fast` (span COO into
preallocated buffers, worst-case alloc sliced to the filled prefix) and moved
`apply_weights` onto spans. `build.py` now uses Mojo for `n_dst ≥ 65_536`
(`AETHER_BUILD_BACKEND=numpy|mojo|auto` overrides, NumPy fallback on error).

Measured (src 512×384, best of 3): bilinear 1.75× / cubic 2.23× faster than
NumPy at 250k dests, 1.8× / 1.7× at 1M; apply 1.5–1.75× faster than SciPy CSR
with `max|Δ| = 8.9e-16`. Bench: `scripts/bench_mojo_stencil.py`. Details:
[`SEGV_bug.md`](performance.md#mojo-numpy-buffer-bug).

### Gotcha
Mutability of a span follows its binding: a function argument is an immutable
borrow, so writing into a caller-provided array needs `var a = arg` first.
`from_numpy_array` also demands 1-D, C-contiguous, writable and an exact dtype
match (`_writable_1d` normalizes this; `.reshape(-1)` keeps 2-D writes
propagating). Under `parallelize`, capture `span.unsafe_ptr()` but keep the
span live past the kernel or the array can be freed underneath it.

The conservative kernels never used the raw `_f64_ptr` helpers (list
accumulation only). Vertical kernels were migrated to `from_numpy_array` spans
on 2026-08-05; the dead ctypes helpers were removed
(see [performance.md#vertical-mojo](performance.md#vertical-mojo)).

---

## 2026-08-05 — Vertical validation report for library maintainers

### Problem
Need a single evidence package that librmn / vgrid / ezinterpv / georef
maintainers can use to judge bit-identity vs product-close agreement.

### Solution
Wrote [`VERTICAL_VALIDATION.md`](parity/vertical.md): scope of claim,
architecture + dual-coordinate surface diagrams, V0–V3 layers, SSM pins,
coverage matrices (Interp×Extrap, Visint, TestVI 7–15, vcodes, ZRef), measured
tolerances, oracle wiring, and an honest gaps table (no live `N_Visint`,
surfacewind physics golden pending). Linked from `VALIDATION.md` and
`VERTICAL.md`.

---

## 2026-08-05 — M6 Surface / surfacewind extrapolation

### Problem
Port `Extrap1D_Surface` / `Extrap1D_SurfaceWind` plus the ezinterpv surface branch, and match TestVI 7–15.

### Solution
- `_surface_sl.py`: TestVI SL stubs (`sl_state_value` / `sl_flux_gradient` + wind twins). The stubs downcast to `real(4)`, so `FH`/`PHIH`/all wind outputs compute in float32 while Visint's `real(8)` arithmetic (`ft`, `dtdz`, `dzdlnp`) stays float64.
- `_surface_extrap.py`: Extrap1D bodies + `surface_remap` orchestration. Dual coordinate — FindPos and interpolation on lnP, SL physics and Extrap1D on the height cubes.
- Cubic-Lagrange join (`m_interpLagrange_OneComponent`): Lagrange everywhere, then the lowest interval is recomputed with cubic-with-derivs. Fortran slices levels `[p1, p2]` and shifts `posn`; since the slice is contiguous, `posn-1` legitimately reads the surface level, so running on the full cube with clamping restricted to the two-level window is equivalent.
- `videfset_surface(..., z_src, z_dst, z0, ilmo, hbound, lat)`; `visint(..., state_y_in=)`. Bare `interp_*` / `apply_extrap` now reject surface* (no height cube available).
- Grid fixture read from `toctoc_5005` via new `scripts/dump_toctoc_5005.py` (ctypes `Cvgd_new_read` + `VTBL`): `pref` = 1000 hPa, source VIPT 3/5/8/10, destination VIPM 2/6/7/9/13.

### Gotcha
TestVI 12/14/15 request `surfacewind` but the call site never passes `r_y_state*`, so `N_Visint` returns `MISSING_SURFACE_DATA` and leaves the zeroed output alone — those all-zero goldens are the error path, not physics. Aether raises `MethodError`.

Loading the vertical SSM stack needs the Intel compiler package first, otherwise `librmn.so` fails on `libirng.so`:
`. r.load.dot main/opt/intelcomp/master/inteloneapi-compiler_2025.3.1_amd64-64`.

### Result
11 new V0 tests green first run (state `1.6e-5`, deriv `2e-5`), including clamped baselines 8 and 13. Full vertical suite 88 passed; `test-synthetic` 148 passed. M6 boxes flipped.

---

## 2026-08-05 — M5 Georef ZRefInterp parity (V3)

### Problem
Need georef ZRefInterp surface (NEAREST/LINEAR/CUBIC* × CLAMPED/LAPSERATE) parity after M4 Visint.

### Solution
- Facade `aether.vertical.ZRefInterpolator` (`LVL_*` + `INTERP_DEGREE`/`EXTRAP_DEGREE`) → FindPos/interp on `ln(p_mb)` for `LVL_PRES`.
- Oracle ctypes on `libgeoref.so`: `ZRef_Define` / `ZRefInterp_SetOption` / `Define` / `ZRefInterp` (`tests/support/zref_oracle.py`).
- Sticky process-global options → fork per matrix cell; Mojo forced off in children.
- `pixi run test-georef-vertical` (`-m georef_vertical`); excluded from default `test`.

### Result
17 passed on georef 1.6.0 graniterapids. `METHOD_TOL`: NEAREST/LINEAR `1e-4`, CUBIC* `5e-4`. M5 boxes flipped.

---

## 2026-08-05 — M4 Visint facade (Videfset / Visetopt / Visint)

### Problem
Need ezinterpv-shaped session: src/dst grids + P0 → FindPos once → remap many fields.

### Solution
- `VerticalGrid` + `VerticalInterpolator` (`videfset` / `visetopt` / `visint`) on top of `levels_visint_lnp_mb` + existing clamp→extrap `interp`.
- Vcodes **1002** / **5002** share 1001 / 5005 formulas (vgrid BODY).
- SSM ezinterpv is static `.a` only → V1 oracle = composed Cvgd + Interp1D/Extrap1D (`rmn_pipeline_visint`); replay Example + TestVI 2–6 / 23–25 shaped cases in float64.

### Result
6 V0 + 9 V1 Visint tests passed. M4 boxes flipped.

---

## 2026-08-05 — M3b follow-on vcodes (5100/4001/21001/21002)

### Problem
Need SLEVE 2-ref, MAGL, and hybrid-height cubes matching vgrid before Visint (M4).

### Solution
- `select_abc` (m→t→w) + `levels` extended with `c` / `p0_ls`; height rejects `in_log=True`.
- Mojo `levels_column` packs opts `(pref, in_log, c, p0_ls)` — `def_function` fails above 8 PythonObject args.
- V2: `Cvgd_levels_2ref_8`; 21001/21002 builds use rcoef3/rcoef4 ≠ rcoef1/rcoef2 so encode sets `MELS` (default zeros → no-ref ignores `z_ls`).
- Editable installs: sync `src/aether_kernels.mojo` into site-packages after kernel growth (mojo.importer compiles the installed copy).

### Result
49 V0/Mojo/V2 passed (`test_vertical_levels` + `test_vertical_mojo_parity` + `test_vertical_v2_cubes`). M3b boxes flipped.

---

## 2026-08-05 — M3 vgrid level cubes (2001/1001/5005)

### Problem
Need Pa/lnP cubes matching vgrid `Cvgd_levels_8` before Videfset/Visint (M4).

### Solution
- `select_ab` + `levels` / `levels_visint_lnp_mb` (NumPy + Mojo); 5005 surface-force via `hyb`/`kind`.
- V2 ctypes: `Cvgd_new_build_vert_*` + `Cvgd_levels_8`; requires intel oneAPI runtime + rmn 20.0.8 + vgrid 6.9.6.1.

### Result
43 V0/Mojo + 32 V1/V2 passed. M3 boxes flipped.

---

## 2026-08-05 — M2 vertical extraps (non-surface)

### Problem
Need Extrap1D lapserate / fixed / abort after clamped interp (ezinterpv Visint), without surface*.

### Solution
- `apply_extrap` post-pass (NumPy + Mojo); public `extrap=` + `extrap_guide_{down,up}` on all `interp_*`.
- Abort raises existing `ExtrapAbort` (do not call Fortran `extrap1d_abort8_`).
- V1: ctypes `extrap1d_lapserate8_` / `extrap1d_fixed8_` after clamped interp; linear + cubic-lagrange × asc/desc.

### Result
29 V0/Mojo + 19 V1 passed. M2 boxes flipped.

---

## 2026-08-04 — M1 vertical nearest / cubics

### Problem
M0 only had FindPos + linear; need remaining Interp1D methods for Visint facade.

### Solution
- NumPy + Mojo: `interp_nearest`, `interp_cubic_lagrange`, `interp_cubic_with_derivs`; `interp(method=...)` dispatcher.
- Cubic Lagrange window: 0-based `first = max(min(posn, N-4), 0)` (Fortran `max(min(posn-1,N-3),1)`).
- V1 ctypes for `interp1d_nearestneighbour8_`, `cubiclagrange8_`, `cubicwithderivs8_`.
- Mojo loader prefers newest `src/__mojocache__/*.so` so M1 exports are not masked by stale site-packages cache.

### Result
32 vertical tests passed (V0 + Mojo + V1). M1 boxes flipped.

---

## 2026-08-04 — M0 vertical FindPos + linear clamped

### Problem
Vertical remapping deferred; need librmn-faithful 1-D kernels before HYBRID→PRESSURE facade.

### Solution
- `aether.vertical`: NumPy reference + Mojo `find_pos` / `interp_linear` on `(n_ij, n_lev)` float64; clamped = extrap enables false.
- V0: `tests/vertical/test_vertical.py` + Mojo↔NumPy parity.
- V1: ctypes to `interp1d_findpos8_` / `interp1d_linear8_` via `tests/support/vertical_oracle.py`; `pixi run test-vertical` after SSM `rmn_20.0.16-nvhpc-25.9.0`.
- Marker `vertical`; default `pixi run test` excludes it.

### Result
V0 11 passed; V1 5 passed (`max|Δ| ≤ 1e-12`). M0 boxes flipped in VERTICAL.md.

---

## 2026-08-04 — P2 Mojo stencil correctness (re-landed)

### Problem
DEV_LOG claimed a list-accumulation stencil + `use_mojo=False` + `test_mojo_parity.py`, but the tree still had UnsafePointer+parallelize stencils (no `periodic_lon`, cubic→bilinear) and `build.py` could enable Mojo for large non-periodic builds.

### Solution
- Rewrote `build_stencil_weights` as Python list COO (same strategy as conservative): nearest / bilinear / Keys cubic, `periodic_lon`, abort flag.
- `_mojo.build_stencil(..., periodic_lon=)` raises `ExtrapAbort` when flagged.
- `build.py`: `use_mojo = False` (P2.1 owns enablement when safe+fast).
- Added `tests/horizontal/test_mojo_parity.py`. TODO split into P2 (done) + P2.1–P2.4.

### Result
Parity green (19 tests). Production stencil build stays NumPy.

---

## 2026-08-04 — P3 cleanup / DX

### Problem
Dead stencil appenders and slow NumPy apply still in tree; gallery var pick duplicated; grid attrs untyped; apply Mojo path undocumented / always SciPy.

### Solution
- Deleted `build._append_*` / `_cubic_kernel` and `weights.apply_weights_numpy` (vectorized / SciPy CSR are canonical). Method sets already wired via `method_registry`.
- Gallery `_pick_var` → `_pick_field_var`; documented `fx`/`fy` in `vectorized.py`.
- Added `aether.grid_attrs` TypedDict helpers; E / N·S / T / `!` builders use them.
- `AETHER_APPLY_BACKEND=scipy|mojo` (default scipy); Mojo apply opt-in with SciPy fallback. GPU TileTensor left deferred → checklist.

### Result
P3 boxes flipped in `TODO.md`. Run `pixi run test-synthetic` after change.

---

## 2026-08-04 — Georef mathematical parity harness

### Problem
Method validation was mostly identity/property tests; georef parity only covered nearest/linear/cubic on HRDPS→L with loose tols (`5e-2` / `1e-1`), no DiffReport, no synthetic L↔L, no conservative.

### Solution
- `tests/support/parity_harness.py`: `DiffReport`, `compare_fields`, `assert_near`, `run_in_fork`.
- Expanded `tests/horizontal/test_georef_parity.py`: methods × `{hrdps_to_l, synth_l_identity, synth_l_coarsen}`; temp L GRID FSTs via `cxgaig_` + `rmn.fst24_file` write.
- Oracle prefers stock georef **1.6.0** import; SSM load documented.
- Measured tols (float32 path): nearest `1e-3`, linear `5e-3`, cubic `1e-1` (HRDPS) / `1.5e-2` (L coarsen), conservative `1e-2` on L identity.
- Skips: conservative on HRDPS Z (curvilinear); conservative/AGG on src≠dst L — georef 1.6.0 returns “Invalid interpolation method”.
- HRDPS mask: compare values on finite ∩ only (extrap=value footprints differ).

### Result
`pixi run test-georef` after vgrid+rmn+georef 1.6.0 graniterapids: 16 passed, 4 skipped.

Load::

```bash
. r.load.dot rpn/libs/20260316-beta/vgrid_6.9.11.1-inteloneapi-2025.1.0_rhel-9-graniterapids-64
. r.load.dot rpn/libs/20260316-beta/rmn_20.1.0-b6-inteloneapi-2025.1.0_rhel-9-graniterapids-64
. r.load.dot rpn/libs/20260316-beta/georef_1.6.0-inteloneapi-2025.1.0_rhel-9-graniterapids-64
. r.load.dot "${PIXI_SSM:-}"
pixi run test-georef
```

---

## 2026-08-04 — Rectilinear conservative (georef-faithful)

### Problem
`conservative` / `normalized_conservative` were bilinear proxies (`meta["approx"]`). Need georef `IR_CONSERVATIVE` semantics without GPC/OGR C deps.

### Solution
- NumPy reference in `aether.conservative`: cell edges (`I±0.5` midpoints), spherical rectangle overlap, `w = A_ov / A_src`; row-normalize for `normalized_conservative`.
- Registry wires real builders (`approx=None`); missing axes → `MethodError` (no silent bilinear).
- Mojo twin `build_conservative_weights` in `aether_kernels.mojo` (Python list accumulation; edge indexing via PythonObject). Enabled for `n_dst ≥ 50k` with NumPy fallback.
- `IV_*` / curvilinear still proxied until GPC-in-Mojo.

### Result
`tests/horizontal/test_conservative.py` green (identity, constant, value-sum, area-mass via overlaps, Mojo↔NumPy parity).

---

## 2026-08-04 — Mojo stencil port: correct but not enabled

### Problem
P2 wanted Mojo periodic lon, Keys cubic, abort parity, and speed ≥ NumPy at `n_dst ≥ 250k`. Float64 `UnsafePointer` stores into numpy buffers are broken on Mojo 1.0b3; Int64 bitcast stores also corrupt when `n>1` (weights become col indices / heap trash), including under serial loops and `parallelize`.

### Solution
- Port nearest / bilinear / cubic + `periodic_lon` + abort in `aether_kernels.mojo` using Python list accumulation (DEV_LOG pointer workaround).
- `_mojo.build_stencil(..., periodic_lon=)` raises `ExtrapAbort` on abort flag.
- `tests/horizontal/test_mojo_parity.py` COO-compares vs NumPy.
- **Do not enable** in `build.py` (`use_mojo = False`): list path is ~22–30× slower than NumPy at 250k.

### Result
**(Superseded / re-landed 2026-08-04 — see newer P2 entry.)** Earlier session wrote this prose without landing the kernel/tests; tree drifted until the re-land.

---

## 2026-08-04 — Parquet weight reuse vs rebuild (U→Z_global)

### Problem
Confirm that `reuse_weights=True` is worth it on a heavy pair, and put that timing in context of the full type-matrix (most builds are cheap).

### Example
Same type reps as gallery `types/U_global_to_Z_global/bilinear` (GEPS U `TT` → GDPS Z `TT`, yin/yang panelwise). Build both panel Parquets once, apply+plot; then load with `reuse_weights=True`, apply+plot again. Mojo forced off (gallery path).

| Stage | Pass 1 (build) | Pass 2 (reuse) |
|---|---:|---:|
| Weights (yin+yang) | **58.2 s** | **0.071 s** (~824×) |
| Apply + merge | 1.71 s | 1.76 s |
| Plot | 13.4 s | 6.2 s |
| Wall after open | 73.4 s | 8.0 s |

Remapped fields bit-identical (`max|Δ| = 0`). ~20 MB Parquet total (`yin` ~9.5 MB, `yang` ~10.3 MB). Gallery still writes only a panelwise *marker* for U sources (empty COO); real reuse needs `filename=` on each panel `Regridder` (as in this probe).

### Context — long builds are rare
Full `--type-matrix` run (`72/72` ok, ~318 s wall): only a few cells spend multi-second builds. The slow ones are almost all **U_global → large dst** (curvilinear yin/yang × big `n_dst`):

| Job | build |
|---|---:|
| U_global → Z_global | **50.8 s** (outlier) |
| U_global → L_regional | 17.5 s |
| U_global → G_global | 13.9 s |
| U_global → Z_regional | 10.0 s |
| U_global → A/B/L_global/N | ≲ 3 s |
| Nearly all non-U→\* cells | **≪ 1 s** (often &lt;0.3 s) |

So Parquet reuse matters most for the rare U→big-Z/L/G cases (and multi-field / multi-run workflows). For the rest of the matrix, build cost is already noise next to open+plot.

### Result
Documented: reuse is correct and ~800× cheaper on the worst cell; that cell is atypical in the type-matrix.

---

## 2026-08-04 — Type-matrix gallery: Z/L stripes + N wedges (final pass)

### Problem
Type×type gallery panels still looked wrong after earlier remap fixes:
1. **Z (and A/B/G) “horizontal stripes”** on both Native and Regridded — even when scipy remaps matched aether (`corr ≈ 1`).
2. **N→global** (L/B/G/A) filled the southern hemisphere and other out-of-footprint regions with **wedge / pie-slice** garbage.
3. **U→A/B/G** and **Z→\*** remaps looked striped when the type rep was **WH** (NaN over land/ice).

### Solution
**Viz (not remap) for geographic Z/A/B/G**
- `_lon_has_wrap_jumps` was forcing the curvilinear plot path whenever 2-D lon had a dateline discontinuity (`…179.75, −180…`). `pcolormesh` then drew cells spanning ~360° → fake horizontal stripes.
- Prefer `_geographic_xy_axes` + 1-D wrap+`argsort` **before** wrap-jump / polar skip logic (`viz._pcolormesh_geo`, `_draw_mesh` for Z/G too).
- GDPS Z axes are often **`0…360` inclusive**. After `wrap_longitude`, both endpoints become `0°`; `argsort` duplicates/shreds columns. Drop the redundant dateline column before wrap+sort.

**N polar stereo remap**
- N fell through to `_curvilinear_nearest_xy`, which always finds *some* vertex (south → corner `(0,0)`) → bilinear filled wedges.
- Read fst-xarray `polar_stereo` attrs (`fst_pi`/`fst_pj`/`fst_d60`, CF `straight_vertical_longitude_from_pole`) into `ps_*` on `Grid.from_dataset`.
- Added `ps_ll_to_xy` (inverse of `latlon_from_ps`); `Grid.ll_to_xy` for N/S uses it. Outside the stereo rectangle → out-of-range indices → `extrap=undef`.
- Fallback curvilinear nearest now gates by unit-sphere chord vs grid spacing (reject antipodes).

**Type reps**
- `U_global` / `Z_global`: prefer atmospheric **TT** over WH so land/ice NaNs are not mistaken for striping.

### Result
- Z→B (TT) native + remapped plots clean; aether vs scipy `corr = 1.0`.
- N→L_global: southern hemisphere fully undef; white “V” on PlateCarree is the true stereo footprint, not a fill bug.
- Type-matrix: `72/72` ok in ~5 min on compute node; published to the project documentation site
- Side effect: `Z_global` is now GDPS **1801×1251** (~2.25M) vs old WH **1440×721** — U→Z_global weight build ~6s → ~50s (scales with `n_dst`).

---

## 2026-08-04 — A/B wrapped lon axis → remapped stripes

### Problem
Analytic A/B axes look like `0.5…179.5, −179.5…−0.5` (non-monotonic). The non-monotonic branch of `_rectilinear_ll_to_xy` mapped western longitudes to **`fx=0`** → half-globe horizontal stripes in remapped fields (real data bug, not viz).

### Solution
Unwrap the lon axis, map queries with `lon_q = xa_u[0] + mod(lon − xa[0], 360)`, then periodic bilinear (`i % nx`). Test: `test_wrapped_ab_lon_axis_ll_to_xy`.

### Result
B→L vs scipy corr ≈ `1.0` (was ~0.96 with garbage). Cleared stale `types__A_*` / `types__B_*` panels for rebuild.

---

## 2026-08-04 — L dateline + N/S polar viz + type-matrix sequential

### Problem
- Global L remaps wrong near ±180 (seam / non-periodic stencil).
- N/S polar stereo panels: lon-sort shred topology; PlateCarree pcolormesh looks broken.
- Type-matrix `--workers` process pool hung at `0/72`.

### Solution
- Periodic `ll_to_xy` + bilinear `i % nx` wrap for lon-periodic sources (`grid.lon_periodic`, `vectorized` / `build`).
- N/S: `NorthPolarStereo` / `SouthPolarStereo`, skip lon-sort, draw in projected stereo coords.
- Type-matrix **sequential only**; `--workers` ignored; `gallery-types` no longer passes `--workers 8`.

### Result
L global remaps continuous across the dateline; N/S native panels readable; type-matrix completes reliably (no pool hang).

---

## 2026-08-04 — Double lon-sort “shift” in triptychs

### Problem
Ops U→Z (and similar) remapped panels looked **eastward-shifted** vs native. `plot_regrid_triptych` sorted lon columns, then `_pcolormesh_geo` sorted again — shredding already-ordered data.

### Solution
Sort **once** only, inside `_pcolormesh_geo`. Callers must pass data in native column order matching `grid.x_axis` / `grid.lon`.

### Result
U/Z geographic panels align with coastlines; no false longitudinal shift.

---

## 2026-08-04 — Type×type gallery feature + coverage markdown

### Problem
Ops gallery remapped a few hand-picked U/Z/L pairs. Need one **representative per grid family** (U/Z/L/B/G/A/N × global/regional) → full type×type matrix, Parquet weights, triptychs, and a checklist markdown like the unique-grid coverage matrix.

### Solution
- `ops_catalog._TYPE_REP_SPECS` + `pick_all_type_reps` / `pick_type_rep` (preferred product+nomvar, size bounds, suite hints).
- `gallery.default_type_matrix_jobs`, `gallery_type_matrix`, CLI `--type-matrix`; pixi `gallery-types`.
- Resume-safe `panels/types__*.png` + `weights/types__*.parquet` + `manifest.jsonl` + `index.html`.
- `write_type_coverage_matrix` → `out/grid_coverage_types.md` (`[x]` / `[ ]` / `[!]`).
- Progress: start/done lines per job; Mojo forced off for large remaps (SEGV).

### Result
9 types × 8 destinations = **72** bilinear jobs; checklist at `out/grid_coverage_types.md`.

---

## 2026-08-04 — Type-rep open path (B/G/A/N, Z_regional, L_regional)

### Problem
Not all nine type ids opened cleanly: B/G/A often expose only `x`/`y` index dims (no CF lon/lat); N needs polar attrs; early `Z_regional` pick landed on a tiny Ontario RDWPS tile (~348×158) that looked wrong in global panels; regional dests needed bbox zoom.

### Solution
- `Grid.from_dataset`: synthesize lon/lat for A/B/G from `grtyp`+`ni`/`nj` when coords missing; pull rotated-pole / polar_stereo attrs.
- `Z_regional`: prefer RDWPS **NWA** (and similar suite hints) over tiny regional tiles.
- Triptych: auto-extent / bbox zoom for non-global domains; land/ocean basemap under NaNs.
- Preferred product lists + `pick_open_dataset` (more vertical levels) so reps resolve to real fields.

### Result
All 9 type reps resolve; regional panels zoom to the domain instead of a tiny postage stamp on a global map.

---

## 2026-08-04 — Gallery publish + triptych provenance UI

### Problem
Local `out/regrid_gallery/` is hard to share; triptychs lacked grid provenance (family/grtyp/size/origin) for debugging bad panels.

### Solution
- `scripts/publish_regrid_gallery.sh` + pixi `publish-regrid-gallery` → `~/public_html/aether-regrid-gallery/`.
- Triptych header table (origin, family, grtyp, ni×nj, lon/lat range, method, var); timing subtitles (`open` / `build` / `apply`); drop redundant figure title.

### Result
Public URL the project documentation site with 72 panels; each PNG self-describes src/dst.

---

## 2026-08-04 — U native dual + footprint merge

### Problem
Plotting stacked U on one PlateCarree map (or averaging yin/yang nearest fills of the whole globe) produced overlaps, seams, and “shattered” remaps. Native U should look like fst-xarray yin|yang in rlon/rlat.

### Solution
- Triptych: U with pole attrs → side-by-side native yin|yang (rotated frame + land).
- ``_regrid_u_panels``: keep each panel inside its rotated footprint; overlap picks the closer panel (corr vs GEWPS Z ≈ 0.999).
- Global Z/L pcolormesh: split 0…360 axis at 180° so ±180 axes do not smear.

### Result
Native U matches fst-xarray dual panels; remapped U→global no longer fills the whole globe from one panel.

---

## 2026-08-04 — Ops remaps: lon-axis jump + land fill + stale FSTs

### Problem
GEWPS Z lon is stored ``0…180, −180…0`` after wrap → non-monotonic ``x_axis`` → striped bilinear.
WH land fill uses **two** yin/yang plateaus (and real waves can exceed the lower one) → yellow blocks if only ``max`` is masked.
Checkpoint index paths age off ``a site-local path`` → gallery silently fell back to WCPS TT instead of GEWPS WH.
U panel column-sort sheared curvilinear lon/lat → false horizontal stripes in plots.

### Solution
``_monotonic_lon_axis`` for remapping; outlier frequent-mode fill mask; ``resolve_product_path`` directory fallback + basename-aligned U/Z pairs; do not column-sort U panels when plotting.

### Result
Ops U/Z remaps use the intended GEWPS files; WH land no longer remaps as bright fill; U plots keep mesh topology.

---

## 2026-08-04 — Ops U/Z from all_unique.parquet

### Problem
Cross gallery used synthetic E/U; user wants real suite FSTs (U↔Z, U→L, Z→L) resolved from the classifier catalog.

### Solution
`aether.ops_catalog.pick_ops_pair` uses preferred GEWPS U/Z `WH` (else smallest resolvable TT/…) via fst-xarray checkpoint index. Gallery keys `ops/U_to_Z/…` etc. U src/dst remapped panel-wise (`yin_ny` from `rotated_pole_yin`). Mojo disabled for ops weight builds (SEGV on large grids).

### Result
Real-ops gallery jobs open site7 FSTs and write ops triptychs + Parquet weights.

---

## 2026-08-04 — Cross-panel viz (fst-xarray plot modes)

### Problem
Gallery `cross_*` triptychs looked invalid: E/Z mesh used rlon/rlat as geographic lon/lat; stacked U pcolormesh bridged yin|yang with streaks; U→L nearest filled the whole dest between panels.

### Solution
Match fst-xarray: mesh/pcolormesh always in geographic lon/lat; U split at `yin_ny` (two separate panels, no stitch); U→L gallery remaps yin and yang separately then merges. `_draw_mesh` only uses 1-D axes for L/A/B.

### Result
Cross-panel PNGs readable; U no longer draws a yin|yang stitch seam across the map.

---

## 2026-08-04 — Cross-grid remaps E/Z ↔ L, U ↔ L

### Problem
Gallery/parity covered GDPS Z→L and synthetic L→L; need explicit U and rotated coverage both directions.

### Solution
`tests/horizontal/test_cross_grids.py`: non-identity rotated E (and Z index round-trip) ↔ regional L; U via yin/yang stitch ↔ L and L→stacked U. Analytic smooth field + mean error bounds. 12 passed in `test-synthetic`.

### Result
Synthetic E/Z/U ↔ L remaps covered by CI-friendly tests (no site7 required).

---

## 2026-08-04 — Regrid HTML gallery

### Problem
Need fst-xarray-style visual validation: many triptych PNGs + filterable `index.html`, not a single ad-hoc `out/gdps_g1_triptych.png`.

### Solution
`aether.gallery` + `aether-gallery` CLI: resume-safe `panels/` + `manifest.jsonl` + `index.html` (ok/lacune/pending). Default = GDPS nearest/bilinear/cubic × L1°/L2° **plus** synthetic `E↔L` / `U↔L` (bilinear+nearest). Bilinear L1° also copies to `out/gdps_g1_triptych.png`. Pixi: `gallery`, `gallery-synth`, `dev-gallery`.

### Result
Browsable local gallery; later extended by ops + type-matrix modes.

---

## 2026-08-04 — Georef parity oracle + method suite

### Problem
Want optional near-parity vs libgeoref (`IR_NEAREST` / `IR_LINEAR` / `IR_CUBIC`) plus stronger always-on method tests. SSM `georef.structs` circular-imports `get_default_GeoOptions`; `NoData=NaN` can SEGV; Mojo weight build SEGVs on large `n_dst`; a second `GeoRef.interp` in the same process SEGVs even after reopen/close.

### Solution
- Shim import via `tests/support/georef_structs_fix.py` + `georef_oracle.py` (`ER_VALUE`, finite `NoData=-999`).
- Parity: CI `HRDPS.fstd` → `L.fstd` GRID; aether Z from `>>`/`^^` E-igs; each method in a **forked child** (`tests/horizontal/test_georef_parity.py`); `pixi run test-georef` after SSM vgrid+rmn+georef.
- Methods: identity + error-ordering + aliases in `tests/horizontal/test_methods.py` (Keys cubic may ring — require sanity, not strict ordering).
- Strategy note: keep nearest/bilinear/cubic (+ later agg/conservative) as the gallery bar; do not block shipping on all 17 IR_* methods.

### Result
`test-georef` and `test_methods` green; gallery can proceed without waiting for full IR_* parity.

---

## 2026-08-04 — T + Lambert `!` grids

### Problem
Checklist still open for `T` / Lambert `!` after GDPS Z→L path was solid.

### Solution
Port georef `ez8_vtxyfll`/`ez8_vtllfxy` (oblique stereo T) and `ez8_lamb*99` (Lambert `!`) to pure NumPy. `from_rpn` takes explicit projection kwargs (`clat/clon/d60`, `latin1/2`, corner, `dx_km/dy_km`); igaxg95 decode for `!` deferred. Synthetic identity + regrid smoke tests; mark GDPS Z 1801×1251 coverage `[x]`.

### Result
T and `!` identity indices + regional L remaps pass in `tests/horizontal/test_grids.py`.

---

## 2026-08-04 — Regrid stripes from 0…360 rlon vs −180…180 dest

### Problem
Triptych middle panel showed horizontal bands. GDPS Z stores `rlon` 0…360; dest is −180…180. `_rectilinear_ll_to_xy` wrapped the monotonic axis (creating a dateline jump) so many query lons mapped to `fx=0`.

### Solution
Map query lon into the axis window with `mod(lon - x0, 360) + x0` without wrapping a monotonic axis. Triptych: equal GridSpec panels + vertical colorbar; sort lon columns before `pcolormesh`.

### Result
GDPS Z→L remaps no longer collapse onto `fx=0`; later viz still needed the duplicate-column / wrap-jump fixes above for geographic Z plots.

---

## 2026-08-04 — Eager-open test strategy + triptych maps

### Problem
With `chunks=True`, profile “apply” looked slow because FST unpack was deferred into compute. xESMF-like apply is ms once data is in RAM.

### Solution
Site7 tests use `open_fst(..., chunks=False)`. Timings split as open / build / apply. Viz: `plot_regrid_triptych` — native | regridded | target mesh.

### Result
Apply timings reflect true CSR matvec, not deferred I/O.

---

## 2026-08-04 — fst-xarray from internal conda, not inspiration path

### Problem
Dev env installed `fst-xarray` editable from `inspiration/fst-xarray-dataset`.

### Solution
Match fst-xarray README: channels include `a site-local path` + `fortiers`; `fst-xarray = "*"` as a conda dep under the `dev` feature.

### Result
`pixi run -e dev` uses the published CMC fst-xarray package.

---

## 2026-08-04 — GDPS 39s → vectorize apply/build

### Problem
Site7 GDPS test took ~39s. Profile: `open_fst` ≈22s (I/O), apply ≈4.1s, build ≈0.26s. Mojo apply used per-element `PythonObject` indexing — not SIMD.

### Solution
1. **Apply**: SciPy CSR (`mat @ flat.T`) — BLAS/SIMD, milliseconds for 65k dest.
2. **Build**: fully vectorized NumPy stencils (`aether.vectorized`); Mojo `parallelize` + raw buffers for large `n_dst ≥ 250k`.
3. **Test**: `open_fst(..., nomvars=["TT"], chunks=False)` to avoid unpacking the whole FST; assert regrid `< 2s`.

### Result
Regrid build+apply under 2s once data is open (open still I/O-bound).

---

## 2026-08-04 — GDPS g1 live path

### Problem
Need site7 `g1/gridpt.usr/prog/pres` → `grids.global_latlon(-180…180)` with Parquet weights + map.

### Solution
`tests/horizontal/test_gdps_g1.py` (`-m site7`) opens via `fst_xarray.open_fst`, builds bilinear weights, writes Parquet, plots coastline+mesh. Passed in ~39s.

### Result
End-to-end GDPS Z→L path works on site7.

### Coverage matrix
`pixi run -e dev coverage-matrix` → `out/grid_coverage.md` (389 unique grids from `all_unique.parquet`).

---

## 2026-08-04 — Mojo UnsafePointer segfault

### Problem
Writing COO weights through `UnsafePointer` into numpy buffers compiled cleanly but segfaulted at runtime (even for 72-point builds) under `mojo.importer`.

### Solution
Rewrote `aether_kernels.mojo` to accumulate via Python lists / `np.asarray` (no raw pointers). GPU DeviceContext scaffold kept in `aether_mojo/gpu_apply.mojo`. Edge bilinear clamp sets `tx/ty` to 0/1 so the last gridline is selected.

### Result
Small Mojo builds no longer SEGV; large `n_dst` still forced off in gallery (separate SEGV).

---

## 2026-08-04 — Lon axis unwrap misfire

### Problem
Identity L→L remapping had max error ≈ 1. `_rectilinear_ll_to_xy` treated any lon span > 350° as needing `np.unwrap`, which mangled monotonic −180…175 axes (`fx` collapsed).

### Solution
Only unwrap when consecutive lon steps jump by > 180° (true dateline discontinuity), not merely large span.

### Result
Identity L→L error back to numerical noise.

---

## 2026-08-04 — Mojo import-in-try illegal

### Problem
`from max.gpu.host import …` inside `try` failed Mojo parse (`import` must be at module/function scope), so `aether_kernels` never compiled.

### Solution
CPU extension returns `None` from `apply_weights_gpu`; GPU scaffold lives in `src/aether_mojo/gpu_apply.mojo` with top-level imports.

### Result
Mojo CPU kernels import/compile again.

---

## 2026-08-04 — Circular import on `__version__`

### Problem
`from aether import __version__` inside `regridder.py` failed while `__init__.py` was still importing `Regridder`.

### Solution
Moved version to `aether._version` and import it from both `__init__.py` and `regridder.py`.

### Result
Clean package import.

---

## 2026-08-04 — Project bootstrap

### Problem
Virgin repo with only `LICENSE` + `inspiration/`; need an OSS Python+Mojo package with xESMF-like API, Parquet weights, no C/Fortran deps.

### Solution
Scaffolded `aether` with hatchling + pixi (max-nightly), Python API under `src/aether/`, Mojo extension `aether_kernels.mojo` via `PythonModuleBuilder` + `mojo.importer`. NumPy fallback when Mojo is unavailable so tests still run.

### Result
Installable `aether` package with Regridder + Parquet weights.

### Problem
CMC lon often stored 0…360; OSS plotting expects −180…180.

### Solution
`grids.global_latlon(lon_min=-180, lon_max=180, …)` destination helper; `wrap_longitude` on all Grid lon meshes; Regridder remaps fields onto that L-grid (not just coord wrapping).

### Result
Standard −180…180 dest grids for OSS interop.

### Problem
U-grid (yin–yang) is two subgrids.

### Solution
`Regridder.from_yin_yang(ds_yin, ds_yang, ds_out)` concatenates along `j` then builds one weight set.

### Result
Single weight matrix for stacked U sources.

### Problem
georef stores weights in FST; goal is Parquet for OSS.

### Solution
COO schema `row`, `col`, `weight` (+ optional `cosa`/`sina`) with JSON metadata in Parquet schema + `.meta.json` sidecar.

### Result
Weights portable without librmn/georef.
