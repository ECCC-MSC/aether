# Packaging

`aether` is distributed as a **Conda package** (`linux-64`, Python 3.12–3.14) via `CMDS/ci-components/conda-publish@v1.1.0`. Per-library SSM overlays are retired — downstream apps consume `aether` through Pixi/Conda (or an Apptainer `.sif` SSM bundle for CLI apps).

See [docs/packaging.md](docs/packaging.md) and [docs/hpc.md](docs/hpc.md).

## Quick reference

| Track | Command / Job | Destination |
|-------|---------------|-------------|
| Conda build/test (local) | `make conda-build` / `make conda-test` | `build/channel/` |
| Conda publish (CI tag `vYYYY.M.N`) | `conda-publish-internal` + `conda-publish-fortiers` | `internal-conda/prod` + `anaconda.org/fortiers` |
| Conda publish (CI branch, manual) | `conda-publish-dev` | `anaconda.org/fortiers` only |
| Consumer verification | `make test-publish` / `make test-publish-build` | installs & tests built/prod package |

## Channels

```toml
channels = [
  "https://conda.modular.com/max-nightly",
  "fortiers",
  "conda-forge",
]
channel-priority = "disabled"
```
