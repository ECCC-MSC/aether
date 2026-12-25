# Packaging aether

`aether` is distributed as a **Conda package** (`linux-64`, Python 3.12–3.14) → `internal-conda/prod` + Anaconda.org **fortiers**.
Per-library SSM overlays are retired; downstream apps consume `aether` via Pixi/Conda (or Apptainer `.sif` SSM bundles).
HPC / AVX2 / CalVer details: [hpc.md](hpc.md).

## Conda (Pixi + rattler-build) → internal conda / fortiers

| Situation | Build/test | Publish |
|-----------|------------|---------|
| Branch / MR | `lint`, `test-unit`, `conda-build`, `conda-test` | **Manual** `conda-publish-dev` (`fortiers` only) |
| Tag `vYYYY.M.N` | `conda-build`, `conda-test` | Automatic `conda-publish-internal` + `conda-publish-fortiers` |

- Publishing is handled by `CMDS/ci-components/conda-publish@v1.1.0` (serializes writes with `resource_group` + `flock`, enforces exact tag==version artifact match, reindexes single-threaded, verifies repodata presence).
- Conda **run** deps are `numpy`, `xarray`, `scipy`, `pyarrow`, and `max` (`python>=3.12`), single-sourced from `pyproject.toml`.
- Published packages ship prebuilt `aether_kernels.so` (`x86-64-v3`, no AVX-512).

```bash
pixi add -c https://conda.modular.com/max-nightly -c fortiers -c conda-forge aether
```

## Local conda workflow

```bash
. r.load.dot "${PIXI_SSM:-}"
make conda-build          # build/channel/linux-64/aether-*.conda
make conda-test           # unit tests against local .conda (Python 3.12-3.14) + AVX2 + ldd
make test-publish-build   # consumer dress rehearsal from build/channel
make test-publish         # unit suite against the internal conda channel install
```
