# Packaging

See [docs/packaging.md](docs/packaging.md) and [docs/hpc.md](docs/hpc.md).

## Quick reference

| Track | Command | Destination |
|-------|---------|-------------|
| Conda build/test | `make conda-build` / `make conda-test` | `build/channel/` |
| Conda publish (local) | `make publish-ssh` | the internal conda channel (+ fortiers if key set) |
| Conda publish (CI tag) | `conda-publish-stable` | prod + fortiers |
| Conda publish (CI branch) | `conda-publish-dev` (manual) | prod + fortiers |
| SSM package | `make ssm-package` | `/tmp/$USER/aether_*_all.ssm` |
| SSM deploy | `make ssm-deploy` | `a site-local path` (overlay) |

## SSM consumer load (overlay)

```bash
. r.load.dot eccc/cmd/cmds/env/python/py312_2025.9.0_all
. r.load.dot eccc/cmd/cmds/apps/aether/2026.9/2
```

Shared `py312` provides numpy / xarray / scipy / pyarrow / Modular `max`.
