# Use case: GESPS pressure interp

Scalar **U Yin–Yang → eORCA12** (`PN`) for `interp_forcings` **pressure**.
Same dest O grid, mixt, `nsprd` (per panel), and `dnbdy`/`debdy` as wind;
`apply` not `apply_uv`.

```bash
bash scripts/fetch_gesps_interp_fixtures.sh pressure
pixi run -e dev python scripts/compare_gesps_interp.py --type pressure --limit 1
pixi run -e dev python scripts/bench_gesps_listing.py --types pressure
pixi run -e dev python scripts/audit_gesps_pressure_rmse.py
```

Helpers: [`tests/support/gesps_interp.py`](../../tests/support/gesps_interp.py)
(`GespsScalarYyRegridder`). Default validation loads ops
`weights_yy25_eorca12` when present (`--no-uwgdir` forces in-process mixt).
Site test: `tests/horizontal/test_gesps_interp.py` (skips without fixtures).

## Validity gates

| Gate | Value | Role |
|------|-------|------|
| **RMSE** | `DEFAULT_RMSE_TOL["pressure"]=1.0` | **Primary validity** (listing / compare) |
| Abs max\|Δ\| | `DEFAULT_TOL["pressure"]=46` | Early-lead peak; late gold notches exceed — **do not raise** |
| Pearson r | ≈1 | Skill accompaniment |

Listing PASS for pressure means RMSE ≤ 1.0 Pa. Abs exceedance prints a note
(gold notches) but does not fail validity when RMSE is in budget.

## Parity notes (Pa scale)

`PN` is already **Pa (~1e5)**. No `@@` wet masks on fixtures (all-finite src).

### Knob bisect (`scripts/audit_gesps_pressure_rmse.py`)

On `ip2 ∈ {3,24,47}`:

| Variant | Δ vs default |
|---------|----------------|
| uwgdir ↔ mixt | ≤ ~0.0001 Pa (RMSE identical at print precision) |
| `nsprd=4` ↔ `0` | **no change** (all-wet PN) |
| MaskYY | active on cached `YyUvCache` |

**Conclusion:** apply knobs are already ops-aligned; remaining RMSE is residual
vs ops gold, not mixt slack / missing nsprd / wrong ownership.

### RMSE structure (ocean + halo=2)

| ip2 | RMSE all | RMSE core (\|Δ\|≤40) | coastal | deep | max\|Δ\| | n>\|40\| |
|-----|----------|----------------------|---------|------|---------|---------|
| 3 | 0.651 | 0.650 | 1.32 | 0.60 | 45.3 | 3 |
| 24 | 0.898 | 0.895 | 1.54 | 0.86 | 46.9 | 22 |
| 47 | 0.973 | 0.963 | 1.52 | 0.94 | 61.5 | 82 |

- Sparse abs peaks do **not** drive RMSE (core ≈ all).
- Coastal fringe RMSE ~1.5× deep; both contribute to field-wide skill.
- Lead growth: early ~0.65 → late ~0.97 Pa; mean bias ≈ 0.
- \|Δ\| percentiles (`ip2=47`): p50≈0.07, p99≈4.3, p99.99≈22, max≈61.5 —
  fat moderate tail, plus rare gold notches.

### Peak audit (worst hour `ip2=47`)

- Worst cell (~61.5 Pa): deep South Atlantic ≈ **49.3°S, 15.6°W**.
- Gold has a **local notch** vs neighbors; aether/`uwgdir` SpMV is smooth.
- FST float32 round-trip does not explain peaks or RMSE.

So abs-tol FAIL on late leads = gold notches vs smooth apply. Validity is
**RMSE ≤ 1 Pa** with r≈1 — not “raise abs tol to 62.”
