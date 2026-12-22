# Install

aether is a Mojo-accelerated **xarray-in / xarray-out** remapper. Published
conda packages ship a prebuilt `aether_kernels.so` (import = `dlopen`). Editable
checkouts may compile on first import or use a local `.so`.

## Consumer (Science network)

### Conda / Pixi

```bash
pixi add -c https://conda.modular.com/max-nightly \
  -c "${CMC_PUBLISH_DIR:-}" \
  -c fortiers -c conda-forge aether
```

### SSM (overlay on loadpy312)

Shared `py312` already has numpy / xarray / scipy / pyarrow / Modular `max`.
Load py312, then the aether SSM package (do **not** install aether into py312):

```bash
. r.load.dot eccc/cmd/cmds/env/python/py312_2025.9.0_all
. r.load.dot eccc/cmd/cmds/apps/aether/2026.9/2
python -c "import aether; print(aether.__version__)"
```

HPC / CalVer / AVX2: [packaging.md](../packaging.md), [hpc.md](../hpc.md).
## Developer (editable)

```bash
. r.load.dot "${PIXI_SSM:-}"
cd /path/to/aether
pixi install
pixi install -e dev          # pytest, matplotlib, cartopy, boreal-io, …
pixi run test-synthetic      # uses -e dev (pytest)
```

Pixi config lives in `pyproject.toml` (no separate `pixi.toml`).

### Rebuild Mojo kernels (editable)

Wheels/conda already include `aether_kernels.so`. After editing
`src/aether_kernels.mojo` or `src/aether_kernel_parts/`:

```bash
pixi run -e dev bash -c 'cd src && mojo build --emit shared-lib aether_kernels.mojo -o aether_kernels.so -I .'
# optional: sync into the env site-packages
cp -f src/aether_kernels.so .pixi/envs/dev/lib/python3.12/site-packages/aether_kernels.so
```

Loader order ([`src/aether/_mojo.py`](../../src/aether/_mojo.py)): local
`aether_kernels.so` → newest `__mojocache__` → `mojo.importer`.

## Local conda build

```bash
make conda-build          # build/channel/linux-64/aether-*.conda
make conda-test           # unit tests against local .conda
make publish-ssh          # prod via $CMC_*_PUBLISH_SSH_TARGET (developers)
make test-publish         # suite against the internal conda channel install
```

## Verify

```python
import aether
from aether import Regridder, grids
print(aether.__version__)
```

```bash
pixi run test-synthetic
# optional SSM oracles (see validation.md):
pixi run test-horizontal
pixi run test-vertical
```

Next: [usage.md](usage.md) · [flags.md](flags.md) · [performance.md](../performance.md)
