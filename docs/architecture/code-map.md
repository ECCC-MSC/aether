# Code map

What lives where, who owns what, and what depends on what.

## Layer cake

| Layer | Path | Responsibility | Runtime deps |
|-------|------|----------------|--------------|
| Public API | `src/aether/__init__.py` | Export `Regridder`, `Grid`, `grids`, errors | — |
| Session | `regridder.py`, `_regridder_apply.py` | xarray-in/out, Yin-Yang, var workers, Parquet reuse | xarray, numpy |
| Geometry | `grid.py`, `grids/*`, `rpn_grids.py`, `registry.py` | grtyp handlers, lon/lat, projections | numpy, scipy (KD) |
| Build/apply | `build.py`, `build_m.py`, `build_rg.py`, `vectorized.py`, `conservative*.py`, `weights.py`, `bary.py` | COO build, CSR apply, Parquet I/O | numpy, scipy, pyarrow |
| Methods | `methods.py`, `method_registry.py` | Enums + builder dispatch | — |
| Constants | `constants.py` | Shared thresholds (internal) | — |
| Mojo bridge | `_mojo/` (`loader`, `horizontal`, `vertical`) | Load `.so` / importer + kernel wrappers | max (Modular) |
| Kernels | `src/aether_kernels.mojo` + `aether_kernel_parts/` (+ `.so`) | Stencil, conservative, CSR SpMV, vertical | Mojo |
| Vertical | `vertical/` | Interp1D / extrap / levels / Visint / ZRef / surface | numpy (+ Mojo) |
| Non-core | `gallery/`, `ops_catalog/`, `viz/`, `*_cli.py` | Demos, ops paths, plots | matplotlib, cartopy, boreal-io (dev) |

## Module cheat sheet

| Module | One-liner |
|--------|-----------|
| `regridder.py` | xESMF-like apply API |
| `_regridder_apply.py` | ndarray / Dataset / U-panel apply helpers |
| `grid.py` | `Grid` dataclass + `grids.*` constructors |
| `grids/_from_dataset.py` | CF/FST attr harvesting for `Grid.from_dataset` |
| `build.py` | Backend gates + facade for build/apply |
| `build_m.py` / `build_rg.py` | M-TIN and reduced-GG weight builders |
| `bary.py` | Shared barycentric inside/weights helpers |
| `constants.py` | Named thresholds (lon span, landval, Mojo gate, …) |
| `vectorized.py` | NumPy stencil + SciPy CSR fallback |
| `weights.py` | COO `Weights`, CSR cache, Parquet |
| `conservative.py` / `conservative_curvilinear.py` | Rectilinear + curvilinear spherical overlap |
| `rpn_grids.py` | RPN projections (NumPy reference + Mojo try/fallback) |
| `grids/<letter>.py` | Per-`grtyp` handlers (L/A/B/G/E/Z/#/N/S/T/!/Y/U/O) |
| `vertical/_api.py` | Public vertical facade |
| `vertical/_numpy.py` | NumPy kernel reference |
| `vertical/_levels.py` | vcode → P/Z/lnP cubes |
| `vertical/_visint.py` | Videfset / Visint session |
| `vertical/_zref.py` | ZRefInterpolator |
| `vertical/_normalize.py` | `normalize_vertical_method` / `normalize_vertical_extrap` |
| `vertical/_surface_*.py` | SL stubs + Extrap1D_Surface* |
| `_mojo/` | Extension loader + horizontal/vertical wrappers |
| `errors.py` | `AetherError` hierarchy |
| `aether_mojo/gpu_apply.mojo` | GPU scaffold (stub) |
| `aether_kernel_parts/` | Mojo domain modules (`common`, `stencil`, `conservative`, `apply`, `vertical`, `o_grid`, `rpn`); entry is `aether_kernels.mojo` |

## Mojo exports (`aether_kernels`)

| Symbol | Role |
|--------|------|
| `build_stencil_weights` / `_fast` | Parallel nearest/bilinear/cubic COO |
| `build_conservative_weights` | Rectilinear overlap-area weights |
| `build_polygon_conservative_weights` | Curvilinear SH clip / area COO |
| `apply_weights` | COO apply |
| `apply_weights_csr` | **Default** CSR SpMV/SpMM |
| `apply_weights_gpu` | Stub → `None` |
| `VerticalRemapper`, `vinterp`, `to_pressure`, `Axis`, `levels` | Vertical Tier 1/2 UX |
| `find_pos`, `interp_*`, `apply_extrap`, `level_cubes` | Vertical kernels |
| `o_ll_to_xy`, `o_xy_to_ll` | ORCA/tripole (georef cell map) |

## Dependencies

**Pixi default (run):** `python`, `numpy`, `xarray`, `pyarrow`, `scipy`, `max`.
**Pixi `dev`:** adds `pytest`, matplotlib, cartopy, boreal-io, …

**Dev feature:** `matplotlib`, `cartopy`, `pandas`, `dask`, `netcdf4`, `boreal-io`.

**Packaging feature:** `hatch`, `rattler-build`, …

No C/Fortran **runtime** dependency for remapping — algorithms reimplemented from
georef / librmn / ezinterpv / vgrid inspiration. SSM libs are **test oracles only**.

## Inspiration vs shipped

| `inspiration/` tree | Used how |
|---------------------|----------|
| `georef/` | Algorithmic inspiration (BSD); H2 / V3 oracles |
| `librmn/` | Geometry + Interp1D/Extrap1D reference |
| `ezinterpv/` | Visint / TestVI surface |
| `vgrid/` | Level-cube formulas |
| `xESMF/` | Regridder API shape |
| `scipy/` / `xarray/` | Patterns only |

Shipped package does **not** import these trees.

## Tests map

| Suite | Marker / cmd | Proves |
|-------|--------------|--------|
| H0 + V0 | `test` / `test-synthetic` / `aether-test h0v0` | Always-on (`tests/horizontal`, `tests/vertical`) |
| H1–H3 | `test-h` / `aether-test h` | Three processes: H2 → H1 → H3 |
| Vertical oracles | `test-vertical` / `aether-test v1v2` | V1–V2 |
| ZRef | `test-georef-vertical` / `aether-test v3` | V3 |
| Full H+V | `test-parity` / `aether-test all` | Phased SSM on compute node |
| Ops | `aether-test site7` / `-m site7` | Live FST (GDPS/GEPS) |

Next: [overview.md](overview.md) · [parity/feature-matrix.md](../parity/feature-matrix.md)
