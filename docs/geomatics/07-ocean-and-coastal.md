# Chapter 7 — Ocean Grids, Masks, Tripolar Folds & Coastal Spreading

> *“Unlike the atmosphere, the ocean is bounded by fractal coastlines and bathymetry, and its North Pole sits in the middle of an ocean basin—forcing oceanographers to fold the northern seam onto land.”*

![Figure 6 — Tripolar Ocean North-Fold Reflection & Coastal Spreading](assets/ocean-topology.svg)

---

## 7.1 Tripolar Ocean Grids & North-Fold Topology

On a standard latitude–longitude grid, the North Pole lies directly inside the Arctic Ocean, creating an unacceptable coordinate singularity and vanishing zonal cell widths right in the middle of the fluid domain.

Murray (1996) resolved this by introducing the **tripolar grid** (adopted globally in the NEMO / ORCA ocean model family): south of a transition latitude (typically 20°N), the mesh is a standard Mercator grid; north of it, the grid smoothly deforms into a bipolar curvilinear mesh whose two northern poles are placed **over land** (one in northern Canada, one in Siberia).

Along the northernmost boundary row (j = N_y), the grid folds back onto itself like a stitched pillowcase. Crossing the northern edge reflects both the meridional step and the longitudinal index across a **pivot symmetry**:

- **East–West Periodicity**: Standard cyclic wrapping along i (with period Nₓ or Nₓ − 1 if two halo columns repeat the seam).
- **North-Fold T-Pivot** (fold line passes through tracer T-points on row $j_{\mathrm{pe}}$):
  $$j' = j_{\mathrm{pe}} - (j_{\mathrm{next}} - j_{\mathrm{pe}}), \qquad i' = N_x - i + 2 \qquad (\text{1-based indexing}).$$
- **North-Fold F-Pivot** (fold line passes along the vorticity $F$-edge between rows):
  $$j' = j_{\mathrm{pe}} - (j_{\mathrm{next}} - j_{\mathrm{pe}} - 1), \qquad i' = N_x - i + 1 \qquad (\text{1-based indexing}).$$
- **Singular North-Pole Wrap**: On non-tripolar global grids with a polar singularity, stepping past the pole shifts longitude by 180°, i.e., $i' = i + N_x / 2 \pmod{N_x}$.

> **Topological Note**: Any neighborhood search (interpolation stencil, aggregation box, or coastal spreading ring) on a tripolar ocean grid must apply these fold reflections so that water masses and sea-ice fields remain seamlessly continuous across the Arctic seam.

---

## 7.2 Wet/Land Fractional Masks & Thresholding

Every ocean grid carries a binary land–sea mask M ∈ {0, 1}, where M = 1 denotes **wet (ocean)** and M = 0 denotes **dry (land)**. When remapping from a source grid to a destination ocean grid with raw linear weights W_ds, only wet source donors may contribute.

Define the **wet-weight fraction** arriving at destination cell d:

$$F_{\mathrm{wet}}(d) = \sum_{s : M_s = 1} W_{ds} \in [0, 1].$$

A destination cell is accepted as resolved if F_wet(d) meets or exceeds a **mask threshold** τ_m (canonically $\tau_m = 0.5$):

$$y_d = \begin{cases} \dfrac{\sum_{s : M_s = 1} W_{ds}\, x_s}{F_{\mathrm{wet}}(d)}, & F_{\mathrm{wet}}(d) \ge \tau_m, \\[10pt] \text{unresolved (coastal gap or land)}, & F_{\mathrm{wet}}(d) < \tau_m. \end{cases}$$

Renormalizing by F_wet(d) prevents coastal dilution (bleeding zero land values into adjacent ocean cells).

---

## 7.3 Chebyshev-Neighborhood Aggregation

When mapping a **fine** source grid (e.g., high-resolution atmospheric forcing or satellite bathymetry) onto a **coarser** ocean grid, standard 2×2 bilinear interpolation samples only four source points inside a much larger destination cell—aliasing sub-cell variability.

**Index-space aggregation** instead gathers every source point (i_s, j_s) whose continuous destination coordinate (x_d, y_d) falls within a **Chebyshev (L∞) neighborhood** of radius R around the destination cell (i_d, j_d):

$$d_\infty\big((\operatorname{nint}(x_d), \operatorname{nint}(y_d)),\, (i_d, j_d)\big) = \max\!\big(|\operatorname{nint}(x_d) - i_d|,\, |\operatorname{nint}(y_d) - j_d|\big) \le R.$$

In operational ocean remapping, the Chebyshev radius is determined from the window parameter n_w as:

$$R = \max(n_w - 1,\, 0),$$

so n_w = 0 and n_w = 1 both correspond to R = 0 (exact nearest-cell accumulation), while n_w = 2 gathers the 3×3 Chebyshev block (R = 1). All wet source donors landing in the footprint (capped at a maximum donor count N_max) receive equal weight 1 / K_d.

- **Asymptotic Complexity**: O((2R + 1)² N_s) to accumulate all source-to-destination donor pairs.

---

## 7.4 Hybrid Mixed Remapping

In variable-resolution or coupled global-to-regional grids (such as an atmospheric grid remapped onto a tripolar ocean grid whose physical resolution changes with latitude), the source grid may be **finer** than the destination in some regions and **coarser** in others.

**Hybrid mixed remapping** automatically selects the physically appropriate operator at every individual destination cell d based on the number of aggregated source donors K_d:

- **Mixed-Bilinear**:
  - If K_d ≥ 5: use **aggregation** (source is locally finer than destination).
  - If K_d < 5: use **bilinear interpolation** (source is locally comparable to or coarser than destination).
- **Mixed-Bicubic**:
  - If K_d ≥ 13: use **aggregation**.
  - If K_d < 13: use **bicubic interpolation**.

The thresholds 5 and 13 are chosen just above the 2×2 (4-point) and 4×4 ($16$-point) stencil footprints, ensuring a clean transition between coarsening and refinement regimes.

---

## 7.5 Iterative Coastal Wet-Donor Spreading

Because source and destination land–sea masks rarely align along intricate coastlines, fjords, and archipelagos, some wet destination cells inevitably have F_wet(d) < τ_m (no valid wet source donors within their interpolation stencil).

**Iterative coastal spreading** resolves these coastal gaps by propagating wet values outward from resolved ocean cells over n_sprd concentric passes. In each pass p = 1, …, n_sprd:

1. Identify every unresolved cell (i, j) that has at least one currently wet neighbor in its local 4- or 8-connected neighborhood (respecting east–west periodicity and tripolar north-fold topology).
2. Assign (i, j) either:
   - the **mean** of its wet neighbors (diffusive coastal fill), or
   - the value of its **nearest** wet neighbor (for categorical or nearest-neighbor fields).
3. Promote all newly filled cells to wet simultaneously (Jacobi-style synchronous update) before pass p + 1, so the coastal front advances isotropically by one cell per pass.

- **Asymptotic Complexity**: $O(n_{\mathrm{sprd}} \cdot N_x N_y)$ worst-case across the grid, or $O(n_{\mathrm{sprd}} \cdot |\partial \Omega_{\mathrm{coast}}|)$ when restricted to the active coastal frontier.

---

## References & Further Reading

- Murray, R. J. (1996). "Explicit generation of orthogonal grids for ocean models." *Journal of Computational Physics*, 126(2), 251–273.
- Madec, G., & the NEMO System Team (2023). *NEMO Ocean Engine Reference Manual*. Zenodo. (ORCA Tripolar Grid & North-Fold Symmetries.)
- Madec, G., & Imbard, M. (1996). "A global ocean mesh to overcome the North Pole singularity." *Climate Dynamics*, 12(6), 381–388.
