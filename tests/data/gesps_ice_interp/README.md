# GESPS ice interp fixtures (aether ↔ d.cstintrp)

```bash
bash scripts/fetch_gesps_interp_fixtures.sh ice
pixi run -e dev python scripts/compare_gesps_interp.py --type ice --limit 1
```

O025 → eORCA12 scalar `GL`, mixt + `nsprd`. Fetch prefers
`*_interpolated_pre_trsh` when present (ops `threshold_min=0` is **not** interp).
