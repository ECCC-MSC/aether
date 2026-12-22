# GESPS wind interp fixtures (aether ↔ d.cstintrp)

Large binaries are **not** in git. Fetch with:

```bash
bash scripts/fetch_gesps_wind_interp_fixtures.sh
```

## Provenance

| File | Role | Production source |
|------|------|-------------------|
| `src_wind_0_masked` | Source UU/VV (U Yin–Yang, unit-converted) | `interp_forcings+0+48+wind/work/2026081200_wind_0_masked` |
| `grid_eorca12.fst` | Dest O grid (`BTMY`) | `.../gesps/v1.0.0/bathy69.nc.fst` |
| `gold_interpolated` | `d.cstintrp` prog output | `.../work/2026081200_wind_eorca12_interpolated` |

- Suite date: `20260812000000`
- Loop: `loop_ensemble=0`, `loop_hours=48`, `interp_forcings=wind`

Compare in memory (no FST write):

```bash
pixi run -e dev python scripts/compare_gesps_wind_interp.py --limit 1
pixi run -e dev python scripts/compare_gesps_wind_interp.py --limit 2 --tol 1e6
```

Notes:

- Default compare loads ops `weights_yy25_eorca12` when present (`--no-uwgdir` for
  in-process mixt). Do not commit the ~1 GB files.
- Aether U-panel `apply_uv` remaps yin/yang separately (`apply_uv_interpuv_yy`).
- Panel remappers are cached after the first time step; `bench_gesps_interp_all.py`
  reuses the warmed `YyUvCache` for pressure.
- U-source `nsprd` runs **per Yin/Yang panel** before SpMV. Ops wind often has no land mask (all finite) — then `nsprd` is a no-op.
- Compare is **ocean-only** (BTMY) with interior halo (default `--halo 2`).
