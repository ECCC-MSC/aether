# GESPS pressure interp fixtures (aether ↔ d.cstintrp)

Large binaries are **not** in git. Fetch with:

```bash
bash scripts/fetch_gesps_interp_fixtures.sh pressure
pixi run -e dev python scripts/compare_gesps_interp.py --type pressure --limit 1
```

| File | Role |
|------|------|
| `src_masked` | Source `PN` (U Yin–Yang) |
| `grid_eorca12.fst` | Dest O grid (`BTMY`) |
| `gold_interpolated` | `d.cstintrp` scalar U→O gold |

Same dest geometry / `nsprd 4` / `dnbdy`/`debdy` as wind. Default compare loads
`weights_yy25_eorca12` when present (`--no-uwgdir` for mixt). Do not commit the
1 GB weight files. PN is Pa: mixt≈uwgdir; residual vs gold is ~45 Pa abs with
r≈1 (see `docs/use-cases/gesps-pressure-interp.md`).
