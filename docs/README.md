# aether docs

Reading map for maintainers and users. Start at the root
[`README.md`](../README.md) for install + hook; dive here for depth.

## Scientific Reference — Computational Geomatics

A standalone, programming-free mathematical monograph with vector diagrams, Big-$O$ complexities, and literature attributions for every algorithm formalized in `aether-spec`:

| Chapter | Role |
|---------|------|
| [geomatics/README.md](geomatics/README.md) | Preface, notation, physical constants, and taxonomy diagram |
| [geomatics/01-reference-sphere.md](geomatics/01-reference-sphere.md) | Ch. 1 — Reference sphere, three Earth radii, geodesic distance, longitude topology |
| [geomatics/02-projections-and-grids.md](geomatics/02-projections-and-grids.md) | Ch. 2 — Regular, Gaussian/octahedral, Polar Stereographic, Lambert, Rotated, Yin–Yang |
| [geomatics/03-horizontal-remapping.md](geomatics/03-horizontal-remapping.md) | Ch. 3 — Nearest ($\operatorname{nint}$), bilinear, bicubic, $\mathbb{S}^2$ $k$-d tree, conservative overlap |
| [geomatics/04-vector-fields.md](geomatics/04-vector-fields.md) | Ch. 4 — Local tangent bases, meridian convergence, meteorological azimuth, WMO barbs |
| [geomatics/05-vertical-coordinates.md](geomatics/05-vertical-coordinates.md) | Ch. 5 — Sigma, eta, isobaric, hybrid pressure, SLEVE, Gal-Chen height coordinates |
| [geomatics/06-vertical-interpolation.md](geomatics/06-vertical-interpolation.md) | Ch. 6 — Column bracketing, Lagrange & $C^1$ Hermite cubics, lapse-rate extrapolation, depth overlap |
| [geomatics/07-ocean-and-coastal.md](geomatics/07-ocean-and-coastal.md) | Ch. 7 — Tripolar Arctic folds (T/F pivots), wet masks, Chebyshev aggregation, coastal spreading |
| [geomatics/08-filtering-and-diagnostics.md](geomatics/08-filtering-and-diagnostics.md) | Ch. 8 — Separable digital stencils, spherical-cap averaging, strict extrema, marching squares |

## Skills (agents / colleagues)

| Doc | Role |
|-----|------|
| [skills/README.md](skills/README.md) | How to distribute / install Cursor skills |
| [skills/aether-api/](skills/aether-api/) | Public API recipes + user gotchas |

## Guide

| Doc | Role |
|-----|------|
| [guide/install.md](guide/install.md) | Pixi, conda/internal conda, editable `.so` rebuild |
| [guide/usage.md](guide/usage.md) | Recipe sheet: `Regridder`, weights, Yin-Yang, vertical, CLIs |
| [guide/reduced-gg.md](guide/reduced-gg.md) | ECMWF N320/O* → lat/lon (native weights + Mojo apply) |
| [guide/n320-aifs-dump.md](guide/n320-aifs-dump.md) | AIFS N320 dump recipe, MIR validity, tech stack |
| [guide/horizontal.md](guide/horizontal.md) | How horizontal remap works (weights, methods, apply) |
| [guide/vertical.md](guide/vertical.md) | Column kernels, Visint session, ZRef |
| [guide/flags.md](guide/flags.md) | `AETHER_*` env vars, kwargs, CLI flags |
| [guide/wms.md](guide/wms.md) | WMS GetMap dest meshes (`grids.wms_tile`) |
| [guide/gotchas.md](guide/gotchas.md) | Gaps, SSM mixes, proxies, Mojo spans |

## Use cases

| Doc | Role |
|-----|------|
| [use-cases/gdi-remap.md](use-cases/gdi-remap.md) | GDI-shaped ERA5 zarr remap (aether vs pipeline), compute-cluster bench |
| [use-cases/n320-mme.md](use-cases/n320-mme.md) | N320 → 0.25° MIR parity (MME), timers + full compare |
| [use-cases/gesps-wind-interp.md](use-cases/gesps-wind-interp.md) | GESPS U→eORCA12 wind mixt vs cstintrp gold (speed + parity) |
| [use-cases/gesps-interp-forcings-checklist.md](use-cases/gesps-interp-forcings-checklist.md) | GESPS 7-type `interp_forcings` interp gaps (`d.cstintrp` / `cstvintrp`) |
| [use-cases/wms-getmap.md](use-cases/wms-getmap.md) | WMS GetMap dest (`wms_tile`, nearest, Parquet fingerprint) |
| [use-cases/genphysx.md](use-cases/genphysx.md) | GenPhysX Grid APIs (`xy_to_ll`, `grids_from_fst`, celldim) |
| [use-cases/grib-to-eta.md](use-cases/grib-to-eta.md) | ECMWF GRIB2 → GDPS G0 ETA (cfgrib + aether + boreal-io write) |

## Architecture

| Doc | Role |
|-----|------|
| [architecture/overview.md](architecture/overview.md) | Data/compute flow + decision trees |
| [architecture/code-map.md](architecture/code-map.md) | Modules, Mojo vs Python, dependencies |

## Parity & fidelity

| Doc | Role |
|-----|------|
| [parity/feature-matrix.md](parity/feature-matrix.md) | Grtyp × method × library claims |
| [parity/horizontal.md](parity/horizontal.md) | H0–H3 evidence (no checkbox list) |
| [parity/vertical.md](parity/vertical.md) | M0–M6 / V0–V3 evidence (no checkbox list) |
| [validation.md](validation.md) | Short fidelity hub + command map |
| [checklist.md](implementation/checklist.md) | **Only** living todo / done checkboxes |
| [science-progress.md](implementation/science-progress.md) | Scientific problem → solution log |

## Scoreboards

| Doc | Role |
|-----|------|
| [performance.md](performance.md) | Speed defaults, benches, Mojo buffer appendix |
| [perf/scoreboard.md](perf/scoreboard.md) | Committed machine-tagged timings (`pixi run perf`) |
| [packaging.md](packaging.md) | Conda / internal conda publish |
| [DEV_LOG.md](implementation/DEV_LOG.md) | Day-to-day diary (newest first) |
