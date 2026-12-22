# Use case: GESPS wind interp_forcings

Replace ops `d.cstintrp` / legacy `cstintrp` / `d.cstvintrp` **interpolation**
inside Maestro `interp_forcings` with aether. One suite job, seven field types.
Validation checklist: [gesps-interp-forcings-checklist.md](gesps-interp-forcings-checklist.md).

Out of scope for aether: unit convert (`fstop`), IAU time blend, `editfst`
packaging, `csttrsmax` / `cststampoce`, `avg_neighbours`.

## Ops job

| Item | Value |
|------|--------|
| Suite | `gesps_20260317/forecast` |
| Suite date (fixtures / listing) | `20260812000000` |
| Task | `…/loop_hours/forcings/interp_forcings` |
| Module | `components/forecast/surge_prog/modules/forcings/interp_forcings.tsk` |

Ops Maestro `WallTime` is the **full job** (IAU + prog + blend + I/O). Aether
owns **cold build once + warm apply per hour** for the prog (and IAU) remap
streams.

## Aether UX (what Maestro would call)

Session model matches xESMF / ops weight reuse: **construct remappers once per
grid pair**, then **apply every lead**. Three sessions cover all seven types:

| Session | Grids | Types |
|---------|-------|-------|
| **YY → eORCA12** | U Yin–Yang → O | wind (UV), pressure (scalar) |
| **O025 → eORCA12** | O → O | ice (scalar), current / i_vel (UV), T/S horiz |
| **Ocean vertical** | same O mesh, depth cells | w_temp / salinity after horiz |

### Flag map (`d.cstintrp` → `Regridder`)

| Ops | Aether |
|-----|--------|
| `intyp=mixt` | `method="mixt"` |
| `-nsprd 4` | `nsprd=4` |
| `-mtrsh 0.5` | `mtrsh=0.5` |
| `-nr BTMY` / dest wet | `dst_mask=` (BTMY ≥ mtrsh) |
| `-dnbdy T -debdy T` | `dnbdy="T", debdy=True` (or dest `Grid.attrs`) |
| `-snbdy T -sebdy T` | `snbdy="T", sebdy=True` (ORCA025 source) |
| `-uwgdir <dir>` | inject COO (below) instead of mixt build |
| `-glbsrc` | geometry / mask handling on `Grid` + masks |

Weights are geometry-only. Prefer ops `-uwgdir` for bit-level parity with the
suite; mixt rebuild is the no-weight fallback (`AETHER_GESPS_NO_UWGDIR` in
harnesses only).

### Build the two horizontal remappers

```python
from aether import Regridder
from aether.cstintrp_weights import (
    load_yy_uv_cache_from_uwgdir,
    regridder_from_uwgdir,
)
from aether.fst_io import grid_from_o_fst
from aether.uv import YyUvCache

# Dest eORCA12 + BTMY wet mask (once per job)
dst = grid_from_o_fst(eorca12_fst)
dst.attrs.update(nbdy="T", webdy=True, nrepeat=1, werepeat=2)
btmy = ...  # load BTMY from same FST; bool wet

# --- Session A: GEPS Yin–Yang → eORCA12 (wind, pressure) ---
rg_yy = Regridder.from_yin_yang(
    yin, yang, dst,
    method="mixt",
    dst_mask=btmy, mtrsh=0.5, nsprd=4,
    dnbdy="T", debdy=True,
    extrap="undef",
)
# Ops parity: inject panel COO (footprint-restricted on load)
cache = YyUvCache()
load_yy_uv_cache_from_uwgdir(cache, rg_yy.grid_in, dst, "weights_yy25_eorca12")
rg_yy._yy_uv_cache = cache

# --- Session B: ORCA025 → eORCA12 (ice, current, i_vel, T/S horiz) ---
src_o = grid_from_o_fst(orca025_fst)  # or Grid from src FST
rg_o = regridder_from_uwgdir(src_o, dst, "weights_orca025_eorca12", method="mixt")
# If building mixt instead of uwgdir:
# rg_o = Regridder(
#     src_o, dst, method="mixt",
#     dst_mask=btmy, mtrsh=0.5, nsprd=4,
#     snbdy="T", sebdy=True, dnbdy="T", debdy=True,
#     extrap="undef",
# )
```

Reuse `rg_yy` / `rg_o` for every hour and both IAU/prog streams. Cold cost is
weight load (or mixt build) + first-hour geometry caches; warm hours are SpMV
(+ UV rotate).

---

### The seven interpolations

#### 1. Wind — UU/VV (U → O, UV)

Scalar remap of UU alone is wrong on rotated panels. Use `apply_uv`:

```python
uu_o, vv_o = rg_yy.apply_uv(uu_s, vv_s)  # interpuv: panel uv2wd → MaskYY → O wd2uv
```

Stacked source shape is U (`yin` then `yang` along j). Warm path: footprint
SpMV (UU\|VV together), Mojo compact rotate.

#### 2. Pressure — PN (U → O, scalar)

Same remapper, scalar apply:

```python
pn_o = rg_yy(pn_s)  # ndarray or DataArray; not apply_uv
```

Validity vs ops gold is **RMSE-led** (≤ ~1 Pa); abs peaks can exceed 46 Pa on
gold notches — see [gesps-pressure-interp.md](gesps-pressure-interp.md).

#### 3. Ice — GL (O → O, scalar)

```python
gl_o = rg_o(gl_s)
```

Ops `threshold_min=0` is a **post** step, not interp.

#### 4–5. Current / i_vel — UUW/VVW, UUI/VVI (O → O, UV)

```python
uu_o, vv_o = rg_o.apply_uv(uu_s, vv_s)  # O mesh di/dj; Mojo compact rotate when available
```

Same `rg_o` for both nomvar pairs. First hour warms `_dij_at_ll` on the dest
mesh; later hours reuse it.

#### 6–7. w_temp / salinity — horiz then depth

Horizontal (reuse `rg_o` per level or stacked leading dim):

```python
# field_s: (nz, ny, nx) on ORCA025 — remap each level or leading-dim stack
field_h = rg_o(field_s)  # → eORCA12 horizontal
```

Vertical (`d.cstvintrp` companion — **not** atmospheric `to_pressure`):

```python
from aether import apply_ocean_vinterp

field_v, wet_v = apply_ocean_vinterp(
    field_h,           # (nzs, ny, nx) already on eORCA12
    src_depths_m,      # cell centers (m); from ip1 via ocean_vinterp.ip1_to_depth
    dst_depths_m,      # eORCA12 _TMA / tmask depths
    src_wet=tmask_src,
    dst_wet=tmask_dst,
    # GESPS bare call: nsprdh=0, nsprdv=0
)
```

Details: [gesps-ocean-vinterp.md](gesps-ocean-vinterp.md).

---

### Apply cheat-sheet

| Type | Call |
|------|------|
| wind | `rg_yy.apply_uv(uu, vv)` |
| pressure | `rg_yy(pn)` |
| ice | `rg_o(gl)` |
| current | `rg_o.apply_uv(uuw, vvw)` |
| i_vel | `rg_o.apply_uv(uui, vvi)` |
| w_temp / salinity | `rg_o(cube)` then `apply_ocean_vinterp(...)` |

### Env knobs (optional)

| Env | Role |
|-----|------|
| `AETHER_APPLY_BACKEND=mojo` | default Mojo CSR SpMV (incl. 2-RHS UV) |
| `AETHER_UV_PROFILE=1` | stage timers on UV warm path |
| `AETHER_BUILD_BACKEND` | mixt weight build backend |

See [guide/flags.md](../guide/flags.md), [guide/horizontal.md](../guide/horizontal.md).

## Listing results (site8, full horizon, ~2026-08-13)

Prog **apply + compare** vs ops **full-job** WallTime. **7/7 PASS.**

| type | n | warmμ (s/h) | ops job (s) | max\|Δ\| | rmse | status |
|------|---|-------------|-------------|---------|------|--------|
| wind | 46 | **2.32** | 236 (~5.1/h) | 3.55 | 0.014 | PASS |
| pressure | 46 | 0.46 | 143 | 61.5 | **0.87** | PASS (RMSE≤1; abs notches) |
| ice | 16 | 0.49 | 92 | 0.74 | 0.004 | PASS |
| current | 16 | **2.89** | 108 (~6.8/h) | 1.54 | 0.008 | PASS |
| i_vel | 16 | **2.90** | 106 (~6.6/h) | 0.93 | 0.004 | PASS |
| w_temp | 2 | 0.40 | 166 | 0.11 | 0.0004 | PASS (horiz vs before_vert) |
| salinity | 2 | 0.40 | 164 | 0.03 | 0.0003 | PASS (horiz vs before_vert) |

UV warmμ is under ops hour-normalized WallTime. Speed path: footprint-restricted
uwgdir SpMV, Mojo row-parallel 2-RHS CSR, yin‖yang parallel SpMV, Mojo compact
E/O rotate.

## Intentional gaps vs ops

- Compare harnesses score **ocean-only** (BTMY) with an interior halo; suite
  packaging still owns land fill / editfst.
- U `nsprd` is per-panel; all-wet wind/PN sources → no-op.
- Pressure: do **not** raise abs tol for gold notches; gate on RMSE.
- `niter_max_weight_solver` / `sdfrm` deferred while mixt + `uwgdir` parity holds.
- Ice `threshold_min=0` stays outside aether.

## Validation (site / CI — not the suite call path)

```bash
pixi run -e dev python scripts/bench_gesps_listing.py
pixi run -e dev python scripts/compare_gesps_wind_interp.py --tol 20
pixi run -e dev python scripts/compare_gesps_interp.py --type pressure --limit 1
```

Fixtures: `scripts/fetch_gesps_wind_interp_fixtures.sh`,
`scripts/fetch_gesps_interp_fixtures.sh <type>`. Do not commit ~1 GB `uwgdir`
trees.

## Related

- [gesps-interp-forcings-checklist.md](gesps-interp-forcings-checklist.md) — parity gates
- [gesps-pressure-interp.md](gesps-pressure-interp.md) — PN RMSE notes
- [gesps-o025-interp.md](gesps-o025-interp.md) — O025 horiz details
- [gesps-ocean-vinterp.md](gesps-ocean-vinterp.md) — depth remap API
- [guide/horizontal.md](../guide/horizontal.md) — `Regridder` / `apply_uv` / masks
- [guide/gotchas.md](../guide/gotchas.md) — U panels, UV, `uwgdir`, ocean folds
