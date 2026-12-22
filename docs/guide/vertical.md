# Vertical remapping

How aether remaps a field from one set of vertical levels onto another.
Short recipes: [usage.md](usage.md). Evidence / SSM pins:
[parity/vertical.md](../parity/vertical.md). Pitfalls: [gotchas.md](gotchas.md).

## Recommended API (Tier 1 / Tier 2)

xarray Dataset / DataArray in and out. Engines underneath are unchanged
(ZRef for pressure→pressure; Visint for hybrid/sigma→pressure).

| Tier | Entry points | When |
|------|--------------|------|
| 1 | `vinterp`, `to_pressure`, `levels.*`, `VerticalRemapper(dst)` | Everyday |
| 2 | `Axis`, `VerticalRemapper(src, dst, companions=…)` | Explicit axes / P0 |
| 3 | Visint / ZRef / kernels (below) | surface* / remaining ports |

```python
from aether import Axis, VerticalRemapper, levels, to_pressure, vinterp

out = to_pressure(ds, [1000, 850, 500, 250])
out = vinterp(tt, to=levels.pressure_hpa([850, 500]), method="linear", extrap="clamp")
out = to_pressure(ds, [850, 500], surface="P0")  # hybrid/sigma src

vr = VerticalRemapper(
    Axis.from_dataarray(ds["TT"]),
    levels.pressure_hpa([850, 500]),
    method="linear",
    extrap="clamp",
    companions={"p0": ds["P0"]},
)
out = vr(ds[["TT", "HU"]])

# Height ASL / AGL (linear or nearest). GZ is required for pressure/hybrid/sigma
# sources — aether does not invent hydrostatic heights. surface* stays Tier 3.
out = VerticalRemapper(
    levels.height_asl_m([0, 500, 1500]),
    method="linear",
    extrap="fixed",
    extrap_value_above=-300,
    extrap_value_below=-300,
    surface="GZ",
)(ds)
```

`levels` constructors (all return an `Axis`): `pressure_hpa`, `pressure_pa`,
`sigma`, `height_agl_m`, `height_asl_m`, `hybrid`, `from_dataarray`,
`from_dataset`.

**Wired today:** pressure→pressure (ZRef); any other pressure/hybrid/sigma
pair via Visint lnP (needs `surface` / `companions` P0, or a `P0` data_var);
same-kind height ASL/AGL; pressure/hybrid/sigma→height via a 3-D GZ cube
(`companions["gz"]`, `surface="GZ"`, or a `GZ` data_var). GZ in decametres is
scaled to metres when `units` is `dam`/`decametre(s)`, or when values look like
dam (max < 5000) and dest levels are metres (> 1000). Height AGL = GZ − GZ_sfc
when a surface GZ is also supplied. `extrap="fixed"` / `"abort"` apply on this
path (`extrap_value_above` / `below`; one value copies to both; `None` → NaN).
`extrap="nearest"` aliases clamp. Pressure ZRef stays clamp/lapse only.
**surface/surfacewind stay Tier 3.**

Defaults: `method="linear"`, `extrap="clamp"` (aliases accept `LINEAR` /
`CLAMPED` / `nearestneighbour` / …).

Compose with horizontal by hand: remap P0 onto the new columns before
hybrid→pressure if you horizontal-remap first.

## What it changes

Vertical remap **interpolates the state** (TT, UU, …) onto destination levels.
The vertical axis length and coordinates change as a result — it is not a
relabel of an unchanged DataArray. Identical levels short-circuit to a copy.

## Compute pipeline

```mermaid
flowchart TB
  vcode[vgrid descriptors / vcodes] --> cubes["lnP or height cubes"]
  cubes --> findPos[FindPos]
  findPos --> interp[Interp1D]
  interp --> extrap[Extrap1D optional]
  extrap --> field[remapped column cube]
```

Surface / surfacewind are dual-coordinate: FindPos + interp on **lnP**, then
surface-layer physics + `Extrap1D_Surface*` on **height**.

---

## Legacy / parity (Tier 3)

| Layer | API | When to use |
|-------|-----|-------------|
| Kernels | `find_pos`, `interp_*` / `interp`, `level_cubes`, `apply_extrap` | `(n_ij, n_lev)` cubes |
| Visint-shaped session | `VerticalGrid` + `VerticalInterpolator` | vcode + A/B[/C] + P0 |
| ZRef facade | `ZRefInterpolator` | `LVL_PRES` mb; CLAMPED / LAPSERATE |

Kernels take **float64** C-contiguous `(n_ij, n_lev)`. Prefer Tier 1/2 for xarray.

---

## Visint-shaped session

**“Visint-shaped”** means the Python API mirrors ezinterpv’s
`Videfset` → `Visetopt` → `Visint` calling pattern. Aether does **not** link
live `N_Visint` at runtime (SSM ships a static archive used as an oracle only);
kernels are reimplemented and validated against composed Cvgd + Interp1D.

### Steps

1. Describe source and destination levels as `VerticalGrid` (vcode + A/B[/C]).
2. `videfset(dst, src, p0_mb)` — build lnP cubes from P0 (mb) and run FindPos once.
3. `visetopt("interptype"|"extraptype", …)` — choose method / extrap.
4. `visint(state)` — remap `(n_ij, n_src)` → `(n_ij, n_dst)`.

```python
from aether.vertical import VerticalGrid, VerticalInterpolator
import numpy as np

src = VerticalGrid.from_ab(2001, np.array([30000.0, 60000.0, 90000.0]))
dst = VerticalGrid.from_ab(2001, np.array([40000.0, 70000.0]))
p0_mb = np.array([1000.0])  # one column; shape (n_ij,)

vi = VerticalInterpolator()
vi.videfset(dst, src, p0_mb)
vi.visetopt("interptype", "linear")
vi.visetopt("extraptype", "clamped")
state = np.array([[1.0, 2.0, 3.0]])  # (n_ij, n_src)
out = vi.visint(state)              # (1, 2)
```

Use `VerticalGrid.from_abc` when the vcode needs A, B, and C tables.
`videfset` is **pressure-only** (supported pressure vcodes); height vcodes
belong on the surface path or via kernels + height cubes.

### Surface / surfacewind

For `extraptype` `surface` or `surfacewind`, call `videfset_surface` instead of
plain `videfset`. You must supply height cubes (`z_src`, `z_dst`) and
surface-layer fields (`z0`, `ilmo`, `hbound`; optional `lat`). Then `visint` as
usual. See [parity/vertical.md](../parity/vertical.md) and TestVI notes in
[gotchas.md](gotchas.md).

### Options

**`interptype`** (ezinterpv-style strings; aliases accepted):

| Value | Meaning |
|-------|---------|
| `linear` | Linear in the vertical coordinate |
| `nearestneighbour` (`nearest`) | Nearest source level |
| `cubiclagrange` | Cubic Lagrange (≥4 source levels) |
| `cubicwithderivs` | Cubic with derivatives; needs `state_deriv_in` on `visint` |

**`extraptype`:**

| Value | Meaning |
|-------|---------|
| `clamped` | Hold edge source value (default) |
| `lapserate` | Guide-slope extrap |
| `fixed` | Fixed guide values |
| `abort` | Raise (`ExtrapAbort`) outside range |
| `surface` / `surfacewind` | Surface-layer path (`videfset_surface`) |

---

## ZRef facade (`ZRefInterpolator`)

Georef `ZRefInterp`-shaped subset: set options → define grids → `interp`.

```python
from aether.vertical import ZRefInterpolator, LVL_PRES

zr = ZRefInterpolator()
zr.set_option("INTERP_DEGREE", "LINEAR")
zr.set_option("EXTRAP_DEGREE", "CLAMPED")
zr.define(
    dst_type=LVL_PRES, dst_levels=np.array([850.0, 500.0]),  # mb
    src_type=LVL_PRES, src_levels=np.array([1000.0, 850.0, 500.0]),
    ni=nx, nj=ny,
)
out = zr.interp(state)  # state (ni*nj, n_src)
```

| Supported | Not in this facade |
|-----------|--------------------|
| `LVL_PRES` only (levels in mb → lnP) | Hybrid / sigma / height — use `VerticalInterpolator` + vcodes |
| `INTERP_DEGREE`: NEAREST, LINEAR, CUBIC, CUBICWITHDERIVS | — |
| `EXTRAP_DEGREE`: CLAMPED, LAPSERATE | fixed / abort / surface* (use Visint or kernels) |

Horizontally uniform pressure: FindPos is done on one column and broadcast.

---

## Column kernels

Lowest layer: you pass coordinate cubes and state explicitly.

```python
from aether.vertical import find_pos, interp_linear, levels_visint_lnp_mb

v_src = levels_visint_lnp_mb(2001, a=a_src, in_log=True, p0_mb=p0_mb, n_ij=n_ij)
v_dst = levels_visint_lnp_mb(2001, a=a_dst, in_log=True, p0_mb=p0_mb, n_ij=n_ij)
posn = find_pos(v_src, v_dst)
out = interp_linear(v_src, state, v_dst, posn=posn, extrap="clamped")
```

| Function | Role |
|----------|------|
| `level_cubes` / `levels_visint_lnp_mb` | Build P / Z / lnP cubes from vcode + tables (+ P0) |
| `find_pos` | Lower source index per dest level |
| `interp_linear`, `interp_nearest`, `interp_cubic_lagrange`, `interp_cubic_with_derivs` | Interp1D family |
| `interp(..., method=…)` | Dispatcher over the four methods |
| `apply_extrap` | Post-pass lapserate / fixed / abort |

Kernel `extrap=` does **not** accept `surface` / `surfacewind` (those need height
cubes via the Visint surface path).

Mojo implementations are used when `aether_kernels` is available; NumPy is the
fallback and reference.

---

## Choosing an entry point

```text
xarray Dataset / DataArray (pressure or hybrid/sigma → pressure)?
  └─ to_pressure / vinterp / VerticalRemapper (Tier 1/2)

Need height, surface*, or Fortran-shaped session?
  ├─ vcode hybrid / sigma / pressure with P0 → VerticalInterpolator
  ├─ pressure mb + georef option names → ZRefInterpolator
  └─ already have v_src / v_dst cubes → find_pos + interp_* / interp
```

## Ocean depth (`cstvintrp`) — not this module

Horizontal grids already match. Use `from aether import apply_ocean_vinterp`
(cell-center depths in metres, overlap `wwgt`, optional `nsprdh`/`nsprdv`).
See [use-cases/gesps-ocean-vinterp.md](../use-cases/gesps-ocean-vinterp.md).
Do not call `to_pressure` for GESPS `w_temp` / `salinity`.

## Related

- Recipes / imports: [usage.md](usage.md)
- Horizontal (Dataset in/out): [horizontal.md](horizontal.md)
- Architecture facades: [architecture/overview.md](../architecture/overview.md)
- Validation: [parity/vertical.md](../parity/vertical.md)

Next: [usage.md](usage.md) · [gotchas.md](gotchas.md)
