# Flags and environment variables

## Environment (`AETHER_*`)

| Variable | Default | Effect |
|----------|---------|--------|
| `AETHER_APPLY_BACKEND` | `mojo` | `mojo` / `auto` → try Mojo CSR; `scipy` force SciPy; unknown → SciPy. Mojo load/run failure falls back to SciPy. |
| `AETHER_BUILD_BACKEND` | `auto` | `auto`: Mojo stencil if `n_dst ≥ 65_536`; `mojo` / `numpy` force. Fallback to NumPy on Mojo error. |
| `AETHER_EXTREMA_BACKEND` | `mojo` | `mojo` / `auto` → 8-neighbour flags + geodesic-disk uniqueness in Mojo; `numpy` force the NumPy reference. Failure falls back to NumPy. |
| `AETHER_ISOLINE_BACKEND` | `mojo` | `mojo` / `auto` → marching-squares segment emit in Mojo; stitch/simplify stay in Python. `numpy` force the NumPy emit. Failure falls back to NumPy. |
| `AETHER_BARBS_BACKEND` | `mojo` | `mojo` / `auto` → barb polygon CSR emit in Mojo; `numpy` force the NumPy reference. Failure falls back to NumPy. Wind conversion and `xy_to_ll` stay in Python. |
| `AETHER_SPATIAL_BACKEND` | `auto` | `mojo` / `auto` → SpatialWeightedAveraging neighbourhood mean in Mojo; `numpy` force the NumPy reference. Failure falls back to NumPy. |
| `AETHER_APPLY_DTYPE` | (unset) | Result dtype only: `float32` \| `float64`. Else match float32 input, else float64. SpMV always accumulates in float64 (#44). |
| `AETHER_APPLY_FIELD_CHUNK` | auto (~512 MiB) | Chunk multi-RHS SpMV to bound memory. |
| `AETHER_UV_LEVEL_CHUNK` | auto (≤8) | Leading-dim slab size for `apply_uv` / Dataset UU+VV (#42). Auto keeps Yin–Yang rotate buffers under ~2 GiB. Set an int to force (e.g. `1`). |
| `AETHER_APPLY_VAR_WORKERS` | auto ≤4 | Parallel Dataset variables in `Regridder.__call__`. |
| `AETHER_KD_WORKERS` | all cores (`-1`) | `cKDTree.query` threads. Gallery spawn children force `1`. |
| `AETHER_KD_FAR_GATE` | on (`1`) | Curvilinear KD far-gate: dests farther than ~1 source cell spacing get NaN indices (footprint-safe). Set `0` / `false` / `off` / `no` for xESMF `nearest_s2d`-style full-domain nearest coverage. Also `Regridder(..., far_gate=False)` / `build_weights(..., far_gate=False)`. Equidistant KD donors resolve to **min flat source index** (`KD_TIE_ABS_EPS` / `KD_TIE_REL_EPS`). Pin an external map with `Weights.from_nearest_src_idx`. |
| `AETHER_O_KD_STEP` | auto (`2` if mesh ≥1e5 else `1`) | 2D stride for O-grid seed KD tree. Faster build; seeds remap to full mesh. |
| `AETHER_GALLERY_WORKERS` | — | ProcessPool size when CLI `--workers` is 1. |
| `AETHER_STRICT` | off | `"1"` → strict `Weights` sanity checks (COO bounds / non-finite). Does **not** gate geometry checks on `reuse_weights`. |
| `AETHER_REUSE_TRUST_LEGACY` | off | `"1"` → allow Parquet reuse when `meta` lacks `src`/`dst` fingerprints (still checks `n_src`/`n_dst`). Default refuses: rebuild weights. |
| `AETHER_MIR_MATRIX_SOURCE` | unset | earthkit-regrid inventory root for MIR `.npz` loads (`ReducedGGRegridder.from_mir_matrix`). |
| `AETHER_CATALOG` | classifier default | Ops catalog parquet (else `FST_COVERAGE_CATALOG`). |
| `AETHER_OUT_SUITES` | classifier default | Ops suites root (else `FST_COVERAGE_OUT_SUITES`). |

Related: `OMP_NUM_THREADS` (record with benches); gallery pool pins child BLAS/OMP to 1.

### Decision sketch

```text
apply_weights
  ├─ AETHER_APPLY_BACKEND in {mojo, auto, ""} ──► Mojo CSR
  │     └─ unavailable / error ──► SciPy CSR
  └─ scipy / unknown ──► SciPy CSR

build_stencil
  ├─ AETHER_BUILD_BACKEND=numpy ──► NumPy vectorized
  ├─ =mojo ──► Mojo (fallback NumPy on error)
  └─ =auto ──► Mojo if n_dst ≥ 65_536 else NumPy

extrema
  ├─ AETHER_EXTREMA_BACKEND in {mojo, auto, ""} ──► Mojo 8-neigh flags + disk scan
  │     └─ unavailable / error ──► NumPy reference
  └─ numpy / unknown ──► NumPy reference

isolines
  ├─ AETHER_ISOLINE_BACKEND in {mojo, auto, ""} ──► Mojo segment emit
  │     └─ unavailable / error ──► NumPy marching squares
  └─ numpy / unknown ──► NumPy marching squares

barbs
  ├─ AETHER_BARBS_BACKEND in {mojo, auto, ""} ──► Mojo unit-staff CSR emit
  │     └─ unavailable / error ──► NumPy _find_tails / _make_barbs
  └─ numpy / unknown ──► NumPy reference
```

## `Regridder` kwargs

| Kwarg | Type | Notes |
|-------|------|-------|
| `method` | str | See [feature-matrix](../parity/feature-matrix.md) |
| `extrap` | str | `undef`, `value`, `abort` |
| `extrap_value` | float | Fill when `extrap="value"` |
| `filename` | Path | Parquet weights |
| `reuse_weights` | bool | Requires existing `filename`. After load, aether compares Parquet `meta["src"]`/`meta["dst"]` (from `Grid.fingerprint()`, including corner samples) plus `n_src`/`n_dst`/`method` to the current grids. Mismatch raises `WeightError` — never silent remap. Old files without fingerprints fail unless `AETHER_REUSE_TRUST_LEGACY=1`. |
| `apply_dtype` | dtype \| None | Overrides `AETHER_APPLY_DTYPE` (result dtype; SpMV stays float64) |
| `var_workers` | int \| None | Overrides `AETHER_APPLY_VAR_WORKERS` |
| `far_gate` | bool \| None | Curvilinear KD far-gate. `None` → `AETHER_KD_FAR_GATE` (default on). `False` → always return a nearest source index (xESMF `nearest_s2d`-style full coverage). |

Also: `Regridder.from_yin_yang(ds_yin, ds_yang, dst, ...)`.

## CLI flags

### `aether-regrid`

| Flag | Default | Meaning |
|------|---------|---------|
| `input` | required | Path openable by xarray |
| `-o` / `--output` | required | Output netCDF |
| `-m` / `--method` | `bilinear` | Remap method |
| `--dlon` / `--dlat` | `0.25` | Global L destination spacing |
| `--weights` | None | Parquet path |
| `--reuse-weights` | false | Load existing weights |
| `--extrap` | `undef` | Extrapolation mode |

### `aether-gallery` (dev)

Common: `--type-matrix`, `--force`, `--workers N` (also `AETHER_GALLERY_WORKERS`).
See `aether-gallery --help`.

### Ops GEPS gallery script

```bash
pixi run -e dev python scripts/geps_regrid_gallery.py --preview --workers 4 --force
pixi run -e dev python scripts/geps_regrid_gallery.py --preview --dst N \
  --levels 1000,500,250 --force
```

## Pixi tasks (quick)

| Task | Purpose |
|------|---------|
| `pixi run test` / `test-synthetic` | Always-on H0+V0 (`tests/horizontal` + `tests/vertical`, `-m "h0 or v0"`) |
| `pixi run test-all` | All collected tests, **no** marker deselect (oracles skip without SSM) |
| `pixi run test-h0` / `test-v0` | H0 or V0 alone |
| `pixi run -e dev aether-test h0 --except yymask` | Deselect via `-k` |
| `pixi run test-h` / `aether-test h` | H2→H1→H3 (three processes; SSM) |
| `pixi run test-v` / `aether-test v` | v0 → V1V2 → V3 |
| `pixi run test-horizontal` | Alias of `test-h` |
| `pixi run test-vertical` | V1–V2 SSM oracles |
| `pixi run test-georef` / `test-georef-vertical` | Georef H2 / V3 |
| `pixi run test-parity` / `aether-test all` | Compute-node full H+V (phased SSM; no site7) |
| `pixi run test-parity-site7` | Same + live `-m site7` |
| `pixi run -e dev perf` / `perf-render` | Machine-tagged scoreboard ([docs/perf/](../perf/)) |
| `pixi run -e dev gallery` | Ops HTML gallery |

Next: [usage.md](usage.md) · [gotchas.md](gotchas.md) · [performance.md](../performance.md)
