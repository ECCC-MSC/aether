# Open questions for georef / horizontal remap colleagues

Colleague-facing list of **blockers and go-aheads** we hit while building aether’s
horizontal remapper (esp. conservative + UV). Intended for georef authors,
librmn/ezscint maintainers, or anyone who knows intended product semantics.

**aether context (2026-08):** float64 self-checks (H0) are green for curvilinear
polygon conservative and UV MVP. Field product parity vs georef 1.6.0 (H2) is
blocked or skipped on several cells below. Details:
[parity/horizontal.md](parity/horizontal.md), [guide/gotchas.md](guide/gotchas.md).

**Pinned stack we probe against:**

```text
georef_1.6.0 + rmn_20.1.0-b6 + vgrid_6.9.11.1  (SSM 20260316-beta)
CI grids: "${AETHER_GEOREF_GRIDS:-}/{HRDPS",L,U,O,PSN,…}.fstd
```

---

## 1. Needs georef author / upstream knowledge

### Q1 — Curvilinear / Z conservative: intentional reject or bug?

**Observed (2026-08-06):** CI `HRDPS.fstd` → `L.fstd`, analytic ones field,
`IR_CONSERVATIVE` and `IR_NORMALIZED_CONSERVATIVE` both fail:

```text
(ERROR) GEOREF|GeoRef_InterpFinally: Invalid interpolation method
GeoRefError: Failed to interpolate
```

Same pair with `IR_LINEAR` succeeds (full finite coverage).

**aether today:** real polygon overlap (Sutherland–Hodgman + spherical area,
`w = A_ov / A_src`) for Z/E/#/O/X → L; H2 keeps `hrdps_to_l` × conservative
**skipped**.

**Please clarify:**

1. Is conservative supported on **Z / E / # / deformed** sources in 1.6.0, or
   only on L/A/B (and maybe N)?
2. If unsupported: is that documented / permanent, or planned for 1.7+?
3. If it *should* work: what grid attributes / options are required (GPC,
   WithinCell, Vertex_Map, AGG flags, `GeoOptions`)?
4. Same error on **src≠dst L** coarsen — is that the same gate (AGG) or a
   separate reject?

**Minimal repro sketch:** open HRDPS+L via `GeoRef` / FST24, `GeoOptions(Interp=IR_CONSERVATIVE, Extrap=ER_VALUE, NoData=-999)`, `refout.interp(refin, zin)`.

---

### Q2 — AGG methods (`IR_AVERAGE`, `IR_MAXIMUM`, …) on non-identity L

**Observed earlier:** georef 1.6.0 returns “Invalid interpolation method” for
several AGG / conservative cells when **src ≠ dst** L (and on Z→L).

**aether today:** AGG names are **nearest/bilinear proxies** (`meta["approx"]`);
**not** in the H2 oracle matrix.

**Please clarify:**

1. Which `(grtyp_src, grtyp_dst, IR_*)` pairs are officially supported in 1.6.0?
2. Is there a matrix or test suite we should mirror instead of probing CI FSTs?
3. Should aether implement real AGG (area-weighted mean/max/…) independently, or
   wait for georef as the product oracle?

---

### Q3 — Portable weight / GPC export?

For bit-level or ULP-class weight parity we would need georef’s overlap COO
(or GPC polygons), not only remapped float32 fields.

**Please clarify:**

1. Is there (or will there be) a public API to dump weights / clip polygons?
2. If not: is float32 field `METHOD_TOL` (e.g. conservative `1e-2`) the intended
   comparison forever?

---

### Q4 — Synth G GRID → `getll` NaN

**Observed:** synthetic G `GRID` through georef `getll` yields NaN lon/lat;
H1 via librmn `c_gdll` is fine.

**Please clarify:** known limitation of FST/GRID encoding for G, or georef bug?
Workaround we should document for ops?

---

### Q5 — `InterpUV` / wind rotation product path

**Status:** answered for aether (no wait on colleagues).

**Defaults we ship:** match georef 1.6.0 `InterpUV` / `InterpYYUV` options
(Symmetric UU remap, then UV2WD@dst lon/lat → WD2UV; `PolarCorrect` off in
H2 oracle to match aether). Compare **analytic** UU/VV (`wd2uv` of smooth EN
wind on src). Scalar UU remap remains wrong on rotated / stereo / YY — keep
the gotcha warning.

**Evidence:** H0 `test_uv.py` (L/E/N/S/U panels); H2
`test_georef_uv_field_parity` (synth L, HRDPS Z#E, PSN N, U nearest/linear).
Weightindex H2 vs `IR_WEIGHTINDEX` still deferred. **G5** remains a product
call (H2 evidence exists either way).

---

### Q6 — Length / point / within `IV_*` (M10)

See **[M10 — deferred](#m10--deferred-iv_-geometry-family)** below. Short ask:
which of these are product-critical, and what oracle should we match?

---

### Q7 — ZRef / vertical options (secondary)

Georef ZRef exposes CLAMPED / LAPSERATE only (no fixed/abort through that API).
Horizontal SSM ≠ vertical SSM pins — we already reload between phases.

**Please clarify:** is expanding ZRef extrap modes planned, or should clients
always use Interp1D/Extrap1D for those cases?

---

## M10 — deferred `IV_*` geometry family

**Status:** **not started** (blocked). Documented so we do not confuse it with
field `conservative` / area `IV_CONSERVATIVE` (done in M0–M9).

### What M10 is

In georef (`TRef_Interp` / `Def.c`), the remaining `IV_*` modes burn **vector
geometry** (OGR polygon / contour / point) onto a **destination grid** — they
are **not** grid→grid field remaps:

| Name (aether / georef) | Intended semantics (from `GeoRef.h` / `Def.c`) |
|------------------------|-----------------------------------------------|
| `IV_FAST` | Rasterize (cell-center inclusion) |
| `IV_WITHIN` | Cell fully inside polygon |
| `IV_INTERSECT` | Cell intersects polygon |
| `IV_CENTROID` | Geometry centroid → owning cell |
| `IV_ALIASED` | Cell ← area fraction of polygon ∩ cell |
| `IV_POINT_CONSERVATIVE` | Distribute point mass into cells (`type='P'`) |
| `IV_LENGTH_CONSERVATIVE` | Contour length ∩ cell, mass-conserving (`type='L'`) |
| `IV_LENGTH_NORMALIZED_CONSERVATIVE` | Contour length fraction per cell |
| `IV_LENGTH_ALIASED` | Cell ← length fraction of contour ∩ cell |

Area `IV_CONSERVATIVE` / `IV_NORMALIZED_CONSERVATIVE` in georef also take an
OGR polygon; aether **aliases those two names** to the **field** polygon-overlap
builder (M6). That is a deliberate grid-remapper convenience, not a full GPC
geometry API.

### What aether has today

- Names exist on `Method` and in `GEOM_METHODS`.
- Length / point / within / intersect / centroid / aliased / fast still go through
  the **bilinear proxy** (`meta["approx"]="bilinear_proxy"`).
- No public “geometry → grid” entry point (only `Regridder` / `build_weights`
  for fields).

### What blocks implementation

1. **Different product surface** — Needs a geometry→grid API (features + values
   → field), not more `Regridder(src_grid, dst_grid)` work. Scope and UX are
   undecided.
2. **Oracle / semantics** — True parity means matching georef’s OGR/GPC path
   (`GeoRef_InterpQuad`, `OGM_Length`, area modes). We lack a portable weight
   dump and colleague confirmation of which modes matter (Q6). Do **not** invent
   a fake H2 cell.
3. **No GPC vendoring** — Project rule: do not ship Alan Murta GPC. Convex cell
   clip (SH) is enough for *grid cells*; arbitrary multi-ring / non-convex
   *input geometries* may need Clipper2 or an external OGR stack — another
   go-ahead.
4. **H2 already rejects related AGG/curvilinear** — Even field `IR_CONSERVATIVE`
   on HRDPS Z→L fails on georef 1.6.0 (Q1). Geometry `IV_*` product tests are
   farther from a green oracle than stencil H2.
5. **Team go-ahead** — Until product says “geometry burn is in-scope for aether”
   (and which subset), M10 stays deferred. Related: go-aheads **G3** / **G4**.

### Sensible next steps (when unblocked)

1. Colleague answers on Q6 + product go-ahead for a geometry API.
2. MVP without GPC: synthetic points / polylines / convex polygons → L
   (`point-in-quad`, segment∩quad length, SH area for within/intersect).
3. H0 property tests only; H2 only if georef exposes a comparable path we can
   call from Python.

---

## 2. Product go-aheads (aether design — need team decision)

These are **not** georef bugs; we need a product call before investing.

| # | Topic | Options / question |
|---|--------|-------------------|
| **G1** | **U/Y conservative** | Skip forever (non-convex / dual panel), or implement with masks / panel-wise overlap? |
| **G2** | **Real AGG builders** | Implement without georef oracle, or stay proxy until Q2 answered? |
| **G3** | **Clipper2 / GPC** | Stay convex SH (current) vs vendor Clipper2 for non-convex cells / M10 input geoms? |
| **G4** | **M10 geometry burn** | In-scope for aether (new API), or leave to georef/SPI and keep proxies / drop names? |
| **G5** | **UV H2 priority** | H2 analytic-wind evidence exists (Q5); release gate still a product call |
| **G6** | **Weight dump format** | Public Parquet COO enough, or need georef-compatible stream (Q3)? |
| **G7** | **Default gallery methods** | Keep GDPS nearest/bilinear/cubic, or add conservative panels by default? |
| **G8** | **Grid types Q / W / R** | Do we need cubed sphere (**Q**), WKT/PROJ (**W**), or radar radial (**R**) in aether, or leave them to georef/SPI? (**M** TIN H0 is done.) |

<a id="g8--grid-types-q-w-r"></a>

### G8 — grid types Q / W / R

**Context:** Checklist formerly bundled `M`/`Q`/`W`/`R`. **M** (TIN) now has
H0 construct + barycentric nearest/linear/cubic(≡bary) + M→structured
conservative. The other three are large, mostly orthogonal tracks (PROJ
dependency for W; cubed-sphere for Q; radial for R).

**Please decide:** which of **Q**, **W**, **R** are product-critical for
aether clients vs “use georef / SPI instead”?

---

## 3. What aether already covers (so we don’t re-ask)

| Area | Status |
|------|--------|
| L/A/B rectilinear conservative + Mojo | H0 green; H2 L identity only |
| Z/E/#/O/X polygon conservative + Mojo @ `n_dst≥50k` | H0 green; **no** H2 (Q1) |
| Nearest / linear / cubic HRDPS→L, U→L, O→L, PSN→L, synth A/B | H2 green (method tols) |
| UV InterpUV + weightindex | H0 + GDPS quiver gallery; H2 analytic wind (Q5) |
| O tripole WithinCell + Mojo `ll_to_xy` | H0/H2 stencil |
| YinYang field remap | `from_yin_yang` + **MaskYY** merge (poles/axes); KD fallback without poles |
| UV on U / N/S | H0 + H2 (`psn_to_l`, `u_to_l` nearest/linear) |
| M TIN bary + cons M→struct | H0 (`test_m_tin.py`); H2 optional `##` FST (`test_georef_m_parity`, skip-ok); SCRIP gated (only if polygon/TIN cons insufficient) |

---

## 4. Suggested ask (short email / chat)

> We’re matching aether remaps to georef 1.6.0. Two hard stops:
>
> 1. **Conservative on HRDPS (Z) → L** fails with “Invalid interpolation
>    method” while linear works. Is that intentional for curvilinear sources?
>    Same for src≠dst L AGG/conservative?
> 2. Is there a **supported (src,dst,IR_*) matrix** and/or weight-dump API we
>    should use as oracle instead of probing CI FSTs?
>
> Separately for product: should aether treat **U/Y conservative** and **real
> AGG** as in-scope without a georef oracle, or wait on upstream?

---

## 5. Probe commands (for us / them)

```bash
# SSM + pixi (amd64 or graniterapids pins as available)
. r.load.dot rpn/libs/20260316-beta/vgrid_6.9.11.1-inteloneapi-2025.1.0_rhel-9-amd64-64
. r.load.dot rpn/libs/20260316-beta/rmn_20.1.0-b6-inteloneapi-2025.1.0_rhel-9-amd64-64
. r.load.dot rpn/libs/20260316-beta/georef_1.6.0-inteloneapi-2025.1.0_rhel-9-amd64-64
. r.load.dot "${PIXI_SSM:-}"

cd /path/to/aether
# H2 matrix (skips document Q1 cells)
pixi run -e dev test-georef

# Synthetic conservative / UV (no georef)
pixi run -e dev test-synthetic
pixi run -e dev gallery-conservative
pixi run -e dev gallery-uv
```

---

*Living list — update answers here when colleagues reply; flip H2 skips only
when an oracle path is confirmed.*
