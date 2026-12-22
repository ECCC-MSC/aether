# Aether and PGSM — scientific comparison

Capabilities and algorithms only. Implementation language, APIs, packaging, and
naming are ignored.

**Verdict.** Both live in NWP post-processing *geometry*: remapping model fields
between map projections and grids, with special treatment of wind vectors.
Neither does assimilation, bias correction, ensemble calibration, or forecast
verification scores. They share the classical stencil remapping core, then
diverge: PGSM is an operational *product* remapper with built-in meteorological
diagnostics; aether is a broader *remapping* library with vertical remapping,
area-overlap conservation, and ocean / Yin–Yang / ORCA geometry that PGSM does
not provide.

---

## 1. Problem domains

| | PGSM | Aether |
|---|---|---|
| Role | General-purpose model *output* program: horizontal remap + field algebra + a few derived products | Remapping library: horizontal + vertical transfer of fields onto target grids/levels |
| Typical use | FST forecast archives → destination grid products (pressure surfaces, stations, standard CMC grids) | Multi-level cubes between CMC / CF grids (including hybrid→pressure, conservative transfer, ocean meshes) |
| Not | Forecast model, DA, ML postprocessing, skill scores | Same — plus no built-in thickness / precip-increment / zonal-mean product suite |

PGSM’s stated scope (from its own description): horizontal interpolations and
basic arithmetic on RPN standard files; wind components with scale and
orientation; hemispheric symmetry; thicknesses; precip amounts; clouds; field
math; lat/lon from grid coordinates.

Aether’s stated scope: remapping for CMC and CF grids — horizontal
(georef-style methods) and vertical (Interp1D / vgrid / Visint-lineage).

---

## 2. Shared scientific ground

Both can:

1. **Remap scalar atmospheric fields horizontally** between common CMC-style
   map projections (regular lat–lon, Gaussian, polar stereographic, rotated
   lat–lon, and related variants).
2. **Remap wind as a vector field**, accounting for local grid orientation —
   remapping *U* alone as a scalar is scientifically wrong on rotated or
   stereographic meshes for both tools.
3. Offer the classical **stencil family**: nearest neighbour, bilinear /
   linear, and cubic interpolation.
4. **Extrapolate** off the source domain (fill / nearest-class behaviour /
   abort — exact mode sets differ).
5. Treat **time / forecast hour** as selection of existing slices, not as
   continuous temporal interpolation.
6. Provide **no probabilistic science**: no CRPS, no calibrated PDFs, no
   ensemble member fusion beyond “apply the same remap many times.”

On that shared core, defaults and depth differ (PGSM’s historical default is
**cubic**; aether users choose method explicitly and often use bilinear for
smooth fields). Cubic can overshoot discontinuous fields in either system.

---

## 3. Capability matrix

| Scientific capability | PGSM | Aether |
|---|---|---|
| Nearest / linear / cubic horizontal remap | yes | yes |
| Grid-box / spherical average (ezscint-style) | yes | related via `average`/`aggr` (different construction) |
| Area-overlap **conservative** remapping | no | yes (rectilinear + curvilinear polygon) |
| Normalized conservative (row-sum → mean) | no | yes |
| Aggregation / mixed stencil–aggr blends | no (as first-class science) | yes (`aggr`, `mixt`, `mixtbc`) |
| Vector wind remap with rotation | yes | yes (InterpUV-style + weight-angle path; Yin–Yang panel merge) |
| Hemispheric even/odd symmetry extension | yes | no |
| Vertical column remapping | **no** (select IP1 levels only; NK>1 rejected) | **yes** |
| Hybrid / sigma → pressure | no (as remapping) | yes (needs surface pressure) |
| Height / surface-layer vertical path | no | yes (limited; SL stubs) |
| Thickness (ΔGZ between levels) | yes | no (user-derived) |
| Precip / convective increments between hours | yes | no |
| Low / mid / high cloud extraction | yes | no (remap whatever fields you pass) |
| Absolute → relative vorticity (Coriolis) | yes | no |
| Pointwise field algebra (+ − × ÷ √ ln …) | yes | no |
| Spatial smoothing filter | yes | no |
| Area-weighted zonal / meridional means | yes | no |
| Station / point-list destinations | yes | yes (irregular / point grids) |
| Yin–Yang dual-panel grids | not first-class | yes |
| ORCA / tripole ocean meshes | no | yes |
| TIN / unstructured triangular mesh | no | yes (barycentric + TIN conservative) |
| Land/ocean masks, coast fill, NEMO-like folds | masked interp only (basic) | yes (wet/dry, land fill, near-coast, folds/halos) |
| Geometry-only weight reuse across fields | implicit in ops workflow | explicit (weights depend on geometry + method only) |
| Multi-level 3-D cubes as one remappable object | no (2-D slices) | yes (leading dims preserved) |
| Ensemble / probabilistic products | no | no |
| Observation verification scores | no | no |

---

## 4. Horizontal remapping algorithms

### 4.1 PGSM

Horizontal science is delegated to the institutional interpolator stack
(**ezscint** / librmn lineage; historically fscint). Scientifically that means:

| Mode | Idea |
|---|---|
| Cubic (default) | Higher-order local polynomial stencil |
| Linear | Bilinear in grid index space |
| Nearest | Closest source sample |
| Grid average | Average over a grid box |
| Spherical average | Average with spherical geometry |

**Extrapolation** off the source footprint: nearest, linear, cubic, min, max,
fixed value, or abort.

**Winds:** interpolate with destination-grid scale and orientation; optional
speed/direction path; reconstruct *U*/*V* from speed and direction when needed.

**Hemisphere symmetry:** when extending a hemispheric field to the globe,
fields are treated as even (symmetric: height, temperature, …) or odd
(antisymmetric: absolute vorticity → relative vorticity after Coriolis
subtraction). Unknown variables default to symmetric — a scientific assumption
the user must respect.

PGSM does **not** implement modern area-overlap / flux-conservative remapping
(Jones-style \(w = A_\mathrm{overlap}/A_\mathrm{source}\)). Averaging modes are
not a substitute for mass-conserving polygon remapping on arbitrary src/dst
meshes.

### 4.2 Aether

Horizontal science follows the **georef / d.cstintrp** method family, with
weights built once from geometry and applied many times:

| Family | Scientific idea |
|---|---|
| Stencil (`nearest`, `linear`/`bilinear`, `cubic`, sub-*) | Neighbour weights in grid index space |
| Conservative / normalized conservative | Spherical rectangle or polygon overlap area ratios; optional row normalization for means |
| Aggregation (`average` / `aggr`) | Reverse-locate sources onto destination cells; Chebyshev neighbourhood; equal donor weights (capped) |
| Mixed (`mixt` / `mixtbc`) | Per destination: use aggregation when enough donors (≥5 / ≥13), else fall back to bilinear / bicubic |
| Proxies (max, sum, some length/point modes) | Stand-ins via nearest/bilinear — **not** full geometric conservation for those modes |

**Curvilinear conservative** uses polygon clipping (Sutherland–Hodgman) and
spherical polygon area on rotated / ocean-style meshes.

**Winds:** remap with direction relative to geographic or mesh-local bases
(rotated EN↔XYZ, polar stereo, ORCA mesh tangents, Yin–Yang panel merge). Same
scientific requirement as PGSM: treat (*U*,*V*) as a vector.

**Ocean / land (opt-in):** drop dry donors and renorm; destination mask
thresholds; land fill; near-coast spreading; NEMO-like fold/halo rim
behaviour. This is remapping *under masks*, not ocean model physics.

**Weights vs fields:** weight matrices depend only on source/destination
geometry and method. That is a scientific (and operational) separation: one
geometry solve, many variables / times / members.

---

## 5. Vertical remapping

This is the largest algorithmic gap.

### PGSM

- Vertical coordinate appears as **level selection** (IP1 encodings: pressure,
  sigma, hybrid, height AGL/MSL, theta, Gal-Chen, …).
- There is **no** column interpolator that builds a continuous remapping from
  one vertical axis onto another.
- Fields with NK > 1 are rejected: science is **2-D horizontal slices**.
- Hybrid descriptors may be copied through; that is bookkeeping, not vertical
  remapping.

### Aether

Pipeline:

```text
vcode / levels → pressure or height (or lnP) cubes
              → FindPos (bracket dest levels in source)
              → Interp1D (nearest / linear / cubic Lagrange / cubic+derivs)
              → Extrap1D (clamp / lapserate / fixed / abort)
              → remapped column
```

Supported vertical constructions (lineage: vgrid `Cvgd_levels*`):

| Kind | Examples |
|---|---|
| Pressure | dedicated pressure vcode |
| Sigma | sigma coordinates |
| Hybrid staggered | common NWP hybrid sets |
| SLEVE / hybrid height | terrain-following height families |
| MAGL height | metres above ground |

Everyday science: pressure↔pressure; hybrid/sigma→pressure (requires surface
pressure as companion). Height↔height and surface-layer paths exist but are
narrower / lower-maturity scientifically (surface-layer uses Delage /
Blezius-style TestVI stubs, not a full production SL library).

**Assumption:** vertical remap is 1-D column interpolation in lnP or height —
not a 3-D PDE, not hydrostatic reintegration beyond what the level formulas
already encode.

---

## 6. Meteorological products and derived fields

### PGSM — product science built in

| Product | Algorithmic idea |
|---|---|
| Thickness | Difference of geopotential height between two pressure levels, then interpolate |
| Precipitation amount | Difference of accumulated precip between two forecast hours |
| Convective adjustment increment | Difference of ST between two hours |
| Clouds | Remap low / mid / high cloud fraction fields as a set |
| Wind speed | \(\sqrt{U^2+V^2}\) after vector interpolation |
| Relative vorticity | Absolute vorticity minus \(2\Omega\sin\phi\) (\(\Omega = 7.292\times10^{-5}\,\mathrm{s}^{-1}\)) |
| Zonal / meridional means | Area-weighted E–W or N–S means (Gaussian grids use latitude weights) |
| Field algebra | Pointwise + − × ÷, mean, √, exp, ln, abs, square, affine transform + clip |
| Spatial filter | Multi-pass separable weighted smoother (odd-length weights) |

These are **diagnostic / product** algorithms sitting on top of horizontal
remap. Thickness is a simple ΔGZ, not a separate hypsometric solver.
Precip/MAC assume consistent accumulator semantics between hours.

### Aether — remapping only

Aether is **variable-agnostic** for scalars: temperature, humidity,
geopotential, ocean tracers, etc. are remapped the same way. Scientifically
special cases are:

- **Vector winds** (rotation path).
- **Surface pressure** as companion for hybrid/sigma→pressure.
- **Surface-layer companions** (roughness, stability length scales, …) for
  the limited surface / surface-wind vertical path.

There is **no** built-in thickness, precip-increment, cloud-pack, vorticity,
zonal-mean, or pocket-calculator product layer. Those remain the user’s
responsibility after remapping.

---

## 7. Grids, projections, and scales

### Overlap

Both understand the classical CMC projection zoo used in operational NWP:
global and regional lat–lon, Gaussian, polar stereo, rotated equidistant
lat–lon (GEM-style), and grids described by navigational lat/lon or
coordinate records.

Both can target **point lists** (stations / irregular points) as destinations.

Scales in practice for both: station points → regional NWP grids → global
grids (user-defined NI×NJ / resolution). Neither invents a fixed “product
suite” of resolutions; the destination geometry is an input.

### PGSM-only emphasis

- Standard CMC A/B-style destinations and “clone grid from a tape record”
  workflows are first-class in the directive language.
- Hemispheric → global extension with symmetry is a dedicated scientific mode.
- Source science is tied to **2-D FST slices** and forecast-hour lists across
  linked files.

### Aether-only emphasis

| Geometry | Scientific role |
|---|---|
| Yin–Yang dual panels | Global coverage without polar singularity; winds merged across panels |
| ORCA / tripole ocean meshes | Ocean model grids with mesh-local wind bases |
| Positional 2-D lon/lat meshes | Same family as tripole-style navigation |
| TIN | Unstructured triangular mesh; barycentric interp; triangle–cell conservative to structured dest |
| Lambert conformal | Map projection support for that family |

Deferred / absent in aether relative to some modern NWP grids: cube-sphere /
certain PROJ-class types (product-gated). Conservative remapping is not claimed
for every grid pair (e.g. some Yin–Yang / irregular destinations remain
unsupported for area overlap).

**Time:** both preserve forecast times as discrete labels. Aether additionally
treats vertical and ensemble-like leading dimensions as **batch axes** of the
same spatial remapper — still not probabilistic fusion.

---

## 8. Inputs, outputs, and “verification”

| | PGSM | Aether |
|---|---|---|
| Conceptual input | RPN standard-file atmospheric fields (analyses / forecasts) | Gridded fields on CMC or CF-like lon/lat grids (ops often from FST via an external reader) |
| Conceptual output | Remapped fields + derived products on the target grid | Remapped fields on target horizontal grid and/or vertical levels; optional reusable weight archives |
| Fidelity claims | Operational correctness vs institutional interpolator behaviour | Property tests + float-class parity vs georef / librmn / Interp1D / vgrid oracles |
| Forecast skill vs observations | none | none |

Aether’s “verification” is **algorithmic fidelity** (does the remap match the
reference interpolators within stated tolerances?), not meteorological skill.
PGSM likewise does not score forecasts against observations.

---

## 9. Scientific assumptions and limitations

### PGSM

1. Horizontal-only remapping; vertical is selection, not interpolation.
2. One horizontal slice at a time (no true 3-D field objects).
3. Cubic default can overshoot; discontinuous fields need nearest/linear.
4. Hemisphere extension assumes known even/odd parity; unknown → symmetric.
5. Thickness = ΔGZ; precip/MAC = accumulator differences.
6. No mass/flux conservation guarantee under remapping.
7. Science is bound to CMC FST conventions and ezscint behaviour.

### Aether

1. Remapping ≠ physics: weighted neighbour / overlap transfer horizontally;
   1-D column interp vertically.
2. Float64 weight construction vs classical float32 operational oracles →
   product tolerances, not bit identity.
3. Conservative path is spherical geometry with stated grid-pair limits;
   some AGG / length-point modes are **proxies**, not full geometric
   conservation.
4. Surface-layer vertical physics is stub-level relative to a production SL
   package.
5. Gallery / ops smoke fields are not scientific truth oracles.
6. No built-in diagnostic product suite (by design relative to PGSM).

---

## 10. Algorithmic lineage (named methods, not papers)

Neither tree is a journal paper implementation. Named scientific ancestry:

| Family | PGSM | Aether |
|---|---|---|
| Horizontal stencils / UV | ezscint / librmn | georef `IR_*`, InterpUV, MaskYY; librmn geometry for parity |
| Vertical kernels | — | Interp1D / Extrap1D, vgrid level formulas, Visint / TestVI surface stubs |
| Ocean aggr / mixt / masks | — | d.cstintrp-style |
| Conservative overlap | — | spherical area weights; Sutherland–Hodgman clip on curvilinear |
| TIN | — | barycentric location / weights |

Absent in both as science: Kalman / 4D-Var / EnKF, EMOS, QRNN, ML
postprocessors, SCRIP deformation solvers (mentioned around aether only as
deferred / gated).

---

## 11. When each is the right scientific tool

**Prefer PGSM-class capabilities when you need:**

- Classical horizontal remap of FST forecast products with **institutional**
  ezscint behaviour.
- Built-in **product diagnostics**: thickness, precip/MAC increments, cloud
  packs, relative vorticity, zonal/meridional means.
- **Field algebra** and mild spatial filtering in the same pass.
- Hemispheric → global **symmetry** extension.
- Station extraction and standard CMC destination recipes as the main job.

**Prefer aether-class capabilities when you need:**

- **Vertical remapping** (especially hybrid/sigma → pressure on multi-level
  cubes).
- **Mass-like / area-overlap conservative** transfer between grids.
- **Yin–Yang, ORCA/tripole, TIN**, or ocean mask / aggregation / mixed
  methods.
- Geometry weights built once and applied across many variables / times /
  members.
- Remapping as a library step inside a larger CF / xarray scientific
  workflow — with diagnostics assembled outside.

**Either suffices when:** you only need nearest / linear / cubic horizontal
remap of scalars (and proper vector winds) between ordinary lat–lon /
stereo / rotated grids, without vertical remap or conservation.

---

## 12. One-page summary

```text
                    SHARED
         stencil H remap + vector winds
         common CMC projections
         no DA / ML / verification scores
                         │
          ┌──────────────┴──────────────┐
          ▼                             ▼
       PGSM                          AETHER
  product remapper              remapping library
  · averages (box/sphere)       · area-overlap conservative
  · hemisphere symmetry         · aggr / mixt (ocean-ish)
  · ΔGZ, PCP, MAC, QR           · Yin–Yang / ORCA / TIN
  · algebra, filter, zonal μ    · land/ocean mask paths
  · 2-D IP1 slices only         · full vertical column remap
                                · multi-level cubes
```

**Bottom line:** PGSM is richer in *meteorological product algorithms* on top
of classical horizontal interpolation. Aether is richer in *remapping
algorithms* (vertical, conservative, ocean/Yin–Yang geometry) and deliberately
leaves product diagnostics to the caller.
