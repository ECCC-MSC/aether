# GESPS current interp fixtures (aether ↔ d.cstintrp)

```bash
bash scripts/fetch_gesps_interp_fixtures.sh current
pixi run -e dev python scripts/compare_gesps_interp.py --type current --limit 1
```

O025 → eORCA12 UV (`UUW`/`VVW`) with `snbdy`/`sebdy` and dest `dnbdy`/`debdy`. Optional `--uwgdir` → `weights_orca025_eorca12` (`wgta_O_*`).
