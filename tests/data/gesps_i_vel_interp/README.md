# GESPS ice-velocity interp fixtures (aether ↔ d.cstintrp)

```bash
bash scripts/fetch_gesps_interp_fixtures.sh i_vel
pixi run -e dev python scripts/compare_gesps_interp.py --type i_vel --limit 1
```

Same O025 → eORCA12 UV remapper as current; nomvars `UUI`/`VVI`.
