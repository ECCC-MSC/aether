# Use case: GESPS ocean vertical (`cstvintrp`)

Depth-cell remap **after** O025→eORCA12 horizontal, matching `d.cstvintrp`.
This is **not** atmospheric [`VerticalRemapper`](../guide/vertical.md) /
`to_pressure`.

API: `aether.ocean_vinterp.apply_ocean_vinterp` (plus `cell_edges_from_centers`,
`depth_overlap_weights`, `spread_vertical`). GESPS calls are bare
(`-fs/-fd/-fr/-nr _TMA`); `nsprdh`/`nsprdv`/`ignmrf`/`corrbt` are optional.

```bash
bash scripts/fetch_gesps_interp_fixtures.sh w_temp
pixi run -e dev python scripts/compare_gesps_interp.py --type w_temp --limit 1
pixi run -e dev python scripts/compare_gesps_interp.py --type salinity --limit 1
```

H0 oracles: `tests/horizontal/test_ocean_vinterp.py`. Site gold uses
`tmask_eORCA12.fst` / `_TMA`. Default compare is **horiz vs before_vert**
(`--stage horiz`); `--stage vert` is the full cube + depth remap.
