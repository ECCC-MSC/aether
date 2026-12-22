# Use case: GESPS O025 → eORCA12 (ice, current, i_vel)

Horizontal **ORCA025 → eORCA12** for `interp_forcings` ice (`GL` scalar),
current (`UUW`/`VVW`), and ice velocity (`UUI`/`VVI`). Ops flags include
`nsprd 4`, dest `dnbdy`/`debdy`, and source `snbdy`/`sebdy`. Ice
`threshold_min=0` is **not** interp.

```bash
bash scripts/fetch_gesps_interp_fixtures.sh ice
pixi run -e dev python scripts/compare_gesps_interp.py --type ice --limit 1
pixi run -e dev python scripts/compare_gesps_interp.py --type current --limit 1
pixi run -e dev python scripts/compare_gesps_interp.py --type i_vel --limit 1
```

Default compare loads `weights_orca025_eorca12` when present (`wgt_O_*` mixt
COO; not `wgta_*`). Current/i_vel share `GespsORegridder.apply_uv`:

- Cold path: Mojo `o_ll_to_xy` with ocean folds (`nbdy`/`webdy`) samples src
  mesh bases at every eORCA12 dest (~15M).
- Warm path: `_dij_at_ll` caches sampled `di`/`dj` on the src grid so later
  hours skip locate.

Ice scalar is still the cheapest O025 harness.
