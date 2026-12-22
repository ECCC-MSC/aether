# GESPS salinity interp fixtures (horiz + `cstvintrp`)

```bash
bash scripts/fetch_gesps_interp_fixtures.sh salinity
pixi run -e dev python scripts/compare_gesps_interp.py --type salinity --limit 1
```

Same chain as `w_temp`; nomvar `SALW`. See that README for file roles.
