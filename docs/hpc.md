# HPC: two lanes, one conda artifact

Canonical artifact is the **linux-64** conda package on the internal conda channel:

``publish_dir` in site.local.yaml`

Pixi consumes that `.conda`. Scientists load **shared py312**, then an **SSM
overlay** of the wheel (`apps/aether`). The overlay does **not** ship Python.

```mermaid
flowchart LR
  src["aether git tag"] --> conda["linux-64 .conda on the internal conda channel"]
  conda --> pixiLane["Pixi: pixi add aether"]
  conda --> overlay["hatch wheel into SSM apps/aether"]
  py312["loadpy312 py312_2025.9.0_all"] --> overlay
  overlay --> load["r.load.dot py312 then aether"]
  pixiLane --> importPy["import aether"]
  load --> importPy
```

## One-liners

Scientist / operator:

```bash
ORDENV_SESSION_TYPE=interactive ORDENV_SETUP=0 bash -l -c '. r.load.dot "${CMC_SSM_PYTHON:-}"; # optional SSM package prefix: . r.load.dot "$PIXI_SSM"; python -c "import aether; print(aether.__version__)"'
```

Developer:

```bash
pixi add -c https://conda.modular.com/max-nightly \
  -c "${CMC_PUBLISH_DIR:-}" \
  -c fortiers -c conda-forge aether
```

Do not overlay onto intel/gnu/MPI domains. Old `0.4.x` SSM domains stay on disk;
new publishes live under CalVer dirs.

## CalVer

```toml
[tool.hatch.version]
source = "vcs"
scheme = "calver"
pattern = "v{year}.{month}.{build}"
```

- Git tag: `v2026.10.0`, then `v2026.10.1`, …
- Python / conda: `2026.10.0`
- SSM: `a site-local path`

Do not tag SemVer (`v0.4.12` is year 0 under this pattern).

## AVX2-only Mojo (`x86-64-v3`)

Shipped `aether_kernels.so` is `mojo build --target-cpu x86-64-v3`. Ice Lake CI
must not emit AVX-512. `scripts/assert_avx2.sh` rejects `zmm` / `avx512`.
`ldd` must not show unresolved libs once `CONDA_PREFIX/lib` is on
`LD_LIBRARY_PATH`. Absolute build-env RPATH is stripped so loadpy312’s python
(`$ORIGIN/../lib`) can resolve `libKGENCompilerRTShared.so`.

`mojo.importer` is editable-only, not a ship path.

## loadpy312 floors (measured `py312_2025.9.0_all`)

- Python 3.12.12
- numpy 1.26.4, xarray 2025.6.1, scipy 1.16.2, pyarrow 19.0.1
- max 26.6.0.dev2026080606 (needed at runtime for `libKGENCompilerRTShared.so`)

aether floors: `python>=3.12`, `numpy>=1.26`, `xarray>=2024.1`, `scipy>=1.11`,
`pyarrow>=14`, `max >=26.5.0.dev0,<27`. Overlay SSM uses py312’s max.

## Overlay smoke

```bash
ORDENV_SESSION_TYPE=interactive ORDENV_SETUP=0 bash -l -c 'AETHER_SMOKE_PREFIX=/path/to/aether_*_all bash scripts/smoke_no_mojo.sh'
```

See [packaging.md](packaging.md).
