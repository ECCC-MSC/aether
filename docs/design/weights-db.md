# Aether Weights Database Design

Shared, read-only, content-addressed remapping weights store built for large
files and low inode counts on HPC sitestores, with non-blocking fallback and
CI-enforced math/weight synchronization.

## Goals

1. **Eliminate duplicate ad-hoc weight caches** across downstream tools
   (`weong2zarr-lib`, `file-server/vortex`, `polaris`, `boreal-plots`,
   `boreal-io`, `fstmeta`, etc.).
2. **Never block callers:** if the database is unset, unreachable, missing an
   entry, or carries an older algorithm epoch, `Regridder` falls back silently
   to a local writable cache or live `build_weights()` (unless
   `AETHER_WEIGHTS_MODE=readonly` is set explicitly).
3. **Strong math ↔ weight coupling:** per-family `WEIGHT_ALGO_EPOCH` integers
   plus a mandatory CI golden-hash gate prevent silent drift between `aether`
   math and precomputed weights.
4. **Low inode footprint:** pack hundreds/thousands of weight matrices into a
   small set of 64-byte-aligned Arrow IPC packfiles (`.aetherpack`) rather than
   thousands of loose files.
5. **No hardcoded site paths in source:** all paths are configured via
   environment variables or `site.local.yaml` / `~/.config/aether/site.yaml`.

## On-Disk Layout

```text
<AETHER_WEIGHTS_DB>/
├── current -> releases/<release_id>   # atomic symlink swap
└── releases/
    └── <release_id>/
        ├── manifest.json              # format version, aether_version, algo_epochs, created_at
        ├── catalog.parquet            # single searchable index of all entries & aliases
        ├── grids.pack                 # canonical Grid lon/lat/attrs (.aetherpack)
        └── packs/                     # sharded immutable packfiles (~15–30 files)
            ├── gdps_stencil_e1.aetherpack
            ├── hrdps_stencil_e1.aetherpack
            ├── u_panel_e1.aetherpack
            └── cross_model_e1.aetherpack
```

Optional sibling miss-log directory (`AETHER_WEIGHTS_MISS_DIR`):

```text
<AETHER_WEIGHTS_MISS_DIR>/
└── <user>.jsonl                       # 1 append file per user (low inode, zero contention)
```

Unchanged `.aetherpack` files are hardlinked from the previous release before
atomically flipping `current -> releases/<new_id>`, so running jobs continue
reading consistent snapshots.

## `.aetherpack` Binary Container

All entries and the footer start on 64-byte boundaries. Arrow IPC payloads are
uncompressed so `mmap` yields zero-copy contiguous NumPy buffers.

```text
[64 B Header]  struct "<8sHHQQ36s":
               magic="AETHPACK", version=1, flags=0,
               footer_offset (u64), footer_len (u64), reserved[36]
[Entry 0 @64B] Arrow IPC File (1-row RecordBatch of LargeList columns)
[Entry 1 @64B] Arrow IPC File ...
...
[Footer  @64B] Arrow IPC File table:
               (key, kind, offset, length, crc32, algo_family,
                algo_epoch, n_src, n_dst, nnz, meta_json)
```

Why 1-row `LargeList` columns? Arrow IPC requires equal-length columns within
a batch, while `indptr` (`n_dst+1`), `indices`/`weight` (`nnz`), and
`cosa`/`sina` (`n_dst`) differ in length. Wrapping each array in a 1-element
`large_list<T>` lets one standard Arrow IPC file hold all buffers and still
return zero-copy views via `col.values.to_numpy(zero_copy_only=True)`.

Entry kinds:

| Kind | Columns | Notes |
|---|---|---|
| `csr` | `indptr (i64)`, `indices (i32\|i64)`, `weight (f64)`, optional `cosa (f64)`, `sina (f64)` | `int32` indices whenever `n_src < 2^31` (halves index footprint; `float64` weights preserve bit-exact SpMV parity) |
| `nearest_idx` | `col (i32)` | Dense length `n_dst` (`-1` = untouched). ~5× smaller than CSR for nearest-neighbor |
| `u_panel` | `yin_indptr/indices/weight`, `yang_indptr/indices/weight`, `panel_flags (u8)` | Phase 2: hydrates `YyUvCache` for scalar + NaN-overlap + UV parity |
| `grid` | `lon (f64)`, `lat (f64)`, optional `x_axis (f64)`, `y_axis (f64)` | Canonical grid definition for named zero-FST lookup |

## Identity & Algorithm Epochs

- **`grid_id(grid)`** — 32-char lowercase hex `blake2b(digest_size=16)` over:
  - version tag `aether-grid-v1`, `grtyp`, `ny`, `nx`,
  - full quantized coordinates `rint(lon * 1e7)` and `rint(lat * 1e7)` as
    little-endian `int64` (`NaN`/`Inf` mapped to `INT64_MIN`), absorbing
    `float32↔float64` decode noise (~1 cm precision) while eliminating corner-only
    collisions on stretched `Z` or curvilinear `Y` grids,
  - canonical geometry-affecting attrs (`lon_convention`, `grref`,
    `xlat1..xlon2`, `panel_pole`, `yin_ny`, `yin_pole`, `yang_pole`, `ps_dlon`,
    `index_only`, ocean boundary attrs) and optional `x_axis`/`y_axis`.
- **`WEIGHT_ALGO_EPOCH`** — per-family epoch integers in
  `src/aether/store/identity.py`:
  `stencil`, `u_panel`, `conservative`, `agg`, `m_grid`, `rg_grid`, `uv_angles`.
  Bumping `conservative` invalidates only conservative entries, not stencil packs.
- **`weight_key(...)`** — 32-char hex `blake2b(digest_size=16)` over canonical
  JSON of `src_id`, `dst_id`, `method`, `extrap`, effective `far_gate`,
  `nwgt`, `naggrmax`, `celldim`, `uv_angles`, `algo_family`, and `algo_epoch`.
- **CI Golden-Hash Gate** (`tests/horizontal/test_golden_weight_hashes.py` +
  `tests/data/golden_weight_hashes.json`): hashes deterministic synthetic
  fixtures for each family and fails CI if weight output changes without bumping
  `WEIGHT_ALGO_EPOCH` and updating the golden table.

## Tiered Resolution Chain

Configured via environment variables or `site.local.yaml` /
`~/.config/aether/site.yaml`:

| Config key | Env var | Purpose |
|---|---|---|
| `weights_db` | `AETHER_WEIGHTS_DB` | Shared read-only DB root (or `0`/`off` to disable) |
| `weights_cache` | `AETHER_WEIGHTS_CACHE` | Optional writable per-user/job `.aetherpack` overlay |
| `weights_miss_dir` | `AETHER_WEIGHTS_MISS_DIR` | Optional miss-log directory (`<user>.jsonl`) |
| `weights_mode` | `AETHER_WEIGHTS_MODE` | `auto` (default), `readonly` (error on miss), `off` |
| — | `AETHER_WEIGHTS_RAM_CACHE` | In-process LRU capacity (default `32`) |

Lookup order in `Regridder(..., weights_db="auto")`:

1. In-process RAM LRU cache (keyed by `weight_key`)
2. Local writable overlay (`$AETHER_WEIGHTS_CACHE/<ab>/<weight_key>.aetherpack`)
3. Shared read-only DB (`$AETHER_WEIGHTS_DB`), checking `algo_epoch` and shapes
4. Miss: raise `WeightError` if `readonly`; otherwise run live `build_weights()`,
   append a deduplicated JSONL miss record if `weights_miss_dir` is set, and
   populate `$AETHER_WEIGHTS_CACHE` if configured.

Explicit `filename=...` or `reuse_weights=True` keeps existing Parquet
behavior untouched. Proxy methods (`MethodHandler.approx is not None`) and
masked `agg`/`mixt`/`spi_average` builds bypass the shared store.

## Sizing Estimate (Operational Catalog)

From the operational catalog (`2,764,018` rows):
- `239` unique `(grtyp, ni, nj, ig1..4)` descriptors; **110 true 2D grids**
  (`ni > 10` and `nj > 10`: `Z`: 57, `E`: 54, `L`: 54, `N`: 12, `U`: 10, etc.).
- With CSR `(indptr i64, indices i32, weight f64)` and compact `nearest_idx`:
  - `~100` grids × (`latlon_0.25`, `canada_lcc_10km`, `polar_stereo_n`) ≈ 40–50 GB
  - top `~25` grids × `latlon_0.10` ≈ 30–40 GB
  - cross-model VOF pairs + `grids.pack` ≈ 8–14 GB
  - **Total:** ~80–100 GB across ~15–30 packfiles (~35 inodes total).

## Roadmap

- **Phase 1 (this implementation):** `identity.py`, `WEIGHT_ALGO_EPOCH`,
  `.aetherpack` reader/writer, `StoreCatalog` + atomic release publish,
  CSR-only `Weights` + Mojo `int32` CSR SpMV, `WeightsStore` tiered resolver +
  miss logger, `Regridder` integration, unit tests, and CI golden-hash gate.
- **Phase 2:** `u_panel` serialization (`YyUvCache`) and bundled `cosa`/`sina`
  UV angles with full scalar/NaN-overlap/UV parity tests.
- **Phase 3:** `aether-weights` CLI (`build`, `harvest-misses`, `verify`,
  `publish`), PBS fan-out builder reading the ops catalog, GitLab CI refresh
  job on epoch bump/schedule, and opt-in site profile / conda `activate.d` hooks.
- **Phase 4:** Simplify `weong2zarr-lib`, `file-server/vortex`, and `polaris`
  to drop custom cache wrappers; optional native Rust `.aetherpack` reader in
  `fstmeta`.
