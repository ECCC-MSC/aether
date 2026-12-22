# Packaging aether

Dual track:

1. **Conda** → the internal conda channel + Anaconda.org **fortiers**
2. **SSM overlay** → `a site-local path` on shared loadpy312

Do **not** install aether into shared `py312` site-packages. Load py312, then
the aether SSM package. HPC / AVX2 / CalVer: [hpc.md](hpc.md).

## Conda (Pixi + rattler-build) → internal conda / fortiers

| Situation | Build/test | Publish prod + fortiers |
|-----------|------------|-------------------------|
| Branch / MR | `make conda-build` / `make conda-test` (CI) | **Manual** `conda-publish-dev` |
| Local developer | `make conda-build` / `make conda-test` | **`make publish-ssh`** → `$CMC_*_PUBLISH_SSH_TARGET` |
| Tag `v20YY.M.N` | Automatic in CI | Automatic `conda-publish-stable` |

- Prod rsync blocked for `.dev` and non-CalVer (`scripts/conda/assert_release_version.sh`).
- Prod channel: ``publish_dir` in site.local.yaml`
- Conda **run** deps are numpy / xarray / scipy / pyarrow / max (`python>=3.12`).
  `max` is required at runtime for `libKGENCompilerRTShared.so` (also on py312).
- CI tag regex: `/^v20\d{2}\.\d+\.\d+$/`

```bash
pixi add -c https://conda.modular.com/max-nightly \
  -c "${CMC_PUBLISH_DIR:-}" \
  -c fortiers -c conda-forge aether
```

Published packages ship prebuilt `aether_kernels.so` (`x86-64-v3`).

## SSM (overlay, no interpreter)

| Situation | Action |
|-----------|--------|
| Local admin | `make ssm-package` then `SSM_DEPLOY_CI=1 make ssm-deploy` (or interactive) |
| Tag `v20YY.M.N` | CI job `ssm-deploy-release` → `$SSM_DEPLOY_SSH_TARGET` (`SSM_DEPLOY_SSH_KEY`) |

Domain: `a site-local path>/<N>/`

```bash
. r.load.dot eccc/cmd/cmds/env/python/py312_2025.9.0_all
. r.load.dot eccc/cmd/cmds/apps/aether/2026.10/0
python -c "import aether; print(aether.__version__)"
```

No `bundle/*.bndl` — py312 already provides numpy / xarray / scipy / pyarrow / max.

## Local conda workflow

```bash
. r.load.dot "${PIXI_SSM:-}"
make conda-build          # build/channel/linux-64/aether-*.conda
make conda-test           # unit tests against local .conda (not site7/georef) + AVX2
make test-publish-build   # consumer dress rehearsal from build/channel
make publish-ssh          # write prod via $CMC_*_PUBLISH_SSH_TARGET
make test-publish         # unit suite against the internal conda channel install
make ssm-package          # hatch wheel overlay → aether_<calver>_all.ssm
```

## Why `make publish` fails for some developers

Prod channel is owned by channel-owner:shared-unix-group mode `2775`. Accounts not in
the shared Unix publish group must use `make publish-ssh` (passwordless SSH to `$CMC_*_PUBLISH_SSH_TARGET`).

## Release order (CalVer, hatch-vcs)

1. Land packaging/CI on `main` (AVX2 pin, CalVer, overlay SSM).
2. `git tag -a v2026.10.0 -m "aether 2026.10.0"` on that commit (no extra commits after the tag).
3. `make conda-build && make conda-test && make test-publish-build`
4. `make publish-ssh` then `make test-publish`
5. `git push origin v2026.10.0` — CI publishes prod + fortiers + SSM overlay
   (`apps/aether/2026.10/0`) with no manual publish steps

## Pixi (dev)

```bash
. r.load.dot "${PIXI_SSM:-}"
pixi install
pixi install -e dev
pixi run test-synthetic
```
