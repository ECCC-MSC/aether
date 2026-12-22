# GESPS w_temp interp fixtures (horiz + `cstvintrp`)

```bash
bash scripts/fetch_gesps_interp_fixtures.sh w_temp
pixi run -e dev python scripts/compare_gesps_interp.py --type w_temp --limit 1
```

| File | Role |
|------|------|
| `src_masked` | Source `TM` cube (O025, many `ip1`) |
| `grid_eorca12.fst` | Dest O horiz grid |
| `gold_before_vert` | After horiz, before `d.cstvintrp` (if present) |
| `gold_after_vert` / `gold_interpolated` | After depth remap |
| `tmask_eORCA12.fst` | Dest wet `_TMA` + dest depths |

Do not commit binaries. `uwgdir` files live under ops `weights_orca025_eorca12`.
