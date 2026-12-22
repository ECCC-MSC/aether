# Architecture overview

## Horizontal data flow

```mermaid
flowchart LR
  DS["xarray Dataset / FST"] --> Grid
  Grid --> Build["build_weights COO"]
  Build --> W["Weights + Parquet"]
  W --> Apply["apply_weights CSR"]
  Apply --> Out["xarray Dataset"]
```

```text
Dataset / Grid attrs
        │
        ▼
  Grid (lon/lat, grtyp handler)
        │
        ▼
  build_weights  ── stencil / conservative / proxy
        │            Mojo if n_dst large, else NumPy
        ▼
  Weights (COO → CSR cache)  ↔  Parquet reuse
        │
        ▼
  apply_weights  ── Mojo CSR (default) / SciPy CSR
        │
        ▼
  remapped Dataset (+ attrs provenance)
```

`Regridder` owns the session: resolve src/dst grids, build or load weights,
apply to each data variable (optional `var_workers`).

## Backend decision trees

### Apply

```mermaid
flowchart TB
  start[apply_weights] --> env{AETHER_APPLY_BACKEND}
  env -->|mojo / auto / empty| tryMojo[try Mojo CSR]
  env -->|scipy / unknown| scipy[SciPy CSR]
  tryMojo -->|ok| mojoOut[Mojo result]
  tryMojo -->|fail / missing .so| scipy
```

### Stencil build

```mermaid
flowchart TB
  start[build_stencil] --> env{AETHER_BUILD_BACKEND}
  env -->|numpy| np[NumPy vectorized]
  env -->|mojo| mojoForce[Mojo span / list]
  env -->|auto| size{n_dst >= 65536?}
  size -->|yes| mojoForce
  size -->|no| np
  mojoForce -->|error| np
```

### Method dispatch

```text
method name
  ├─ STENCIL (nearest, bilinear, cubic, sub*) ── real COO builders
  ├─ conservative / normalized_conservative ── L/A/B overlap (real)
  ├─ AGG / IV_* names ── nearest or bilinear PROXY (approx)
  └─ nop / buffer / weightindex ── no build / special apply
```

## Vertical compute flow

```mermaid
flowchart TB
  vcode[vgrid descriptors / vcodes] --> cubes["lnP or height cubes"]
  cubes --> findPos[FindPos]
  findPos --> interp[Interp1D_*]
  interp --> extrap[Extrap1D_* optional]
  extrap --> field[remapped column cube]
```

Surface path is dual-coordinate: FindPos + interp on **lnP**; SL physics +
`Extrap1D_Surface*` on **height** (see [parity/vertical.md](../parity/vertical.md)).

Facades (user-facing guide: [guide/vertical.md](../guide/vertical.md)):

| API | Role |
|-----|------|
| `VerticalRemapper` / `vinterp` / `to_pressure` / `levels.*` / `Axis` | Tier 1/2 xarray UX |
| `find_pos` / `interp_*` / `apply_extrap` / `level_cubes` | Kernels |
| `VerticalInterpolator` | Videfset / Visint analogue |
| `ZRefInterpolator` | Georef ZRefInterp subset |

## Where Mojo sits

```mermaid
flowchart TB
  py["Python: Regridder / Grid / vertical API"] --> glue["_mojo.py loader"]
  glue --> so["aether_kernels.so"]
  so --> k["build_stencil* / apply_weights_csr / find_pos / interp_* / levels / conservative"]
  py --> npFallback["NumPy vectorized + SciPy CSR"]
```

Orchestration, FST I/O, gallery, viz, Parquet stay Python. Inspiration trees
under `inspiration/` are **reference only** — not linked at runtime.

Next: [code-map.md](code-map.md) · [flags.md](../guide/flags.md)
