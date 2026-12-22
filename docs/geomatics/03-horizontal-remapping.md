# Chapter 3 — Horizontal Interpolation & Conservative Remapping

> *“Pointwise interpolation asks what a smooth field equals at a location; conservative remapping asks how much of an extensive quantity crosses a boundary. Confusing the two violates conservation of mass and energy.”*

![Figure 2 — Horizontal Interpolation Stencils & Conservative Overlap](assets/horizontal-stencils.svg)

---

## 3.1 Remapping as a Sparse Linear Operator

Every fixed-geometry horizontal remapping from a source grid of N_s points (or cells) to a destination grid of N_d points defines a **sparse linear operator** $\mathbf{W} \in \mathbb{R}^{N_d \times N_s}$:

$$y_i = \sum_{j \in \mathcal{N}(i)} W_{ij} \, x_j, \qquad \sum_{j \in \mathcal{N}(i)} W_{ij} = 1,$$

where $\mathcal{N}(i)$ is the local donor stencil for destination i. Separating the **weight-construction phase** (geometry, searching, polygon clipping) from the **application phase** (sparse matrix–vector product $\mathbf{y} = \mathbf{W}\mathbf{x}$) amortizes geometric cost over hundreds of vertical levels, time steps, and ensemble members.

- **Application Complexity**: $O(\mathrm{nnz}(\mathbf{W})) = O(\bar{k}\, N_d)$, where $\bar{k}$ is the average stencil size (1 for nearest, 4 for bilinear, $16$ for bicubic, or the average overlap count for conservative remapping).

---

## 3.2 Nearest-Neighbor & Tie-Breaking Arithmetic

For a structured source grid with continuous target coordinates (x, y), nearest-neighbor remapping assigns weight 1 to the closest grid node $(i, j) = (\operatorname{nint}(x), \operatorname{nint}(y))$.

### Half-Away-From-Zero Rounding (nint)

When a target lands on an exact midpoint (x = k + 1/2), two rounding conventions exist in numerical analysis:

1. **Half-away-from-zero** (classical meteorological / nint convention):
   $$\operatorname{nint}(x) = \begin{cases} \lfloor x + \tfrac{1}{2} \rfloor, & x \ge 0, \\ \lceil x - \tfrac{1}{2} \rceil, & x < 0. \end{cases}$$
   Thus nint(0.5) = 1 and nint(1.5) = 2.
2. **Round-half-to-even** (IEEE 754 banker's rounding): rounds 0.5 → 0 and 1.5 → 2.

On regular grids aligned at half-grid-spacing offsets (such as nesting a 2× finer grid inside a coarse grid), every second target point falls on an exact midpoint, so using round-to-even instead of nint shifts 50% of midpoint samples by one full cell.

- **Complexity**: O(N_d) construction and O(N_d) application.

---

## 3.3 Bilinear Interpolation

Given continuous coordinates (x, y) inside cell [i, i+1] × [j, j+1] with fractional offsets $u = x - i \in [0, 1]$ and $v = y - j \in [0, 1]$, **bilinear interpolation** is the tensor product of 1D linear Lagrange polynomials:

$$f(x, y) = (1 - u)(1 - v)\,f_{i,j} + u(1 - v)\,f_{i+1,j} + (1 - u)v\,f_{i,j+1} + uv\,f_{i+1,j+1}.$$

Bilinear interpolation is:
- **Exact** for all bilinear polynomials $a + bx + cy + dxy$,
- **Monotone and convex** ($W_{ij} \ge 0$, $\sum W_{ij} = 1$), guaranteeing no new overshoots or undershoots ($\min f \le f(x, y) \le \max f$), and
- **C⁰ continuous** across cell boundaries (with discontinuous first derivatives across grid lines).

- **Complexity**: O(4 N_d) construction and application.

---

## 3.4 Bicubic Lagrange Interpolation

For smoother atmospheric fields (such as geopotential height or temperature), **bicubic interpolation** uses a 4×4 stencil centered on cell [i, i+1] × [j, j+1] with local coordinates u, v ∈ [0, 1]. Along each 1D axis, the four cubic Lagrange basis polynomials (Lagrange, 1795) on nodes {−1, 0, 1, 2} are:

$$\begin{aligned}
\ell_{-1}(t) &= -\frac{1}{6}\,t(t - 1)(t - 2), & \ell_0(t) &= \frac{1}{2}\,(t + 1)(t - 1)(t - 2), \\
\ell_1(t) &= -\frac{1}{2}\,(t + 1)t(t - 2), & \ell_2(t) &= \frac{1}{6}\,(t + 1)t(t - 1).
\end{aligned}$$

The 2D interpolant is their separable tensor product:

$$f(x, y) = \sum_{m=-1}^{2} \sum_{n=-1}^{2} \ell_m(u)\,\ell_n(v)\, f_{i+m,\, j+n}.$$

Properties of bicubic Lagrange interpolation:
- **Fourth-order accuracy**: O(h⁴) truncation error on smooth fields (versus O(h²) for bilinear).
- **Non-monotone**: Because $\ell_{-1}(t)$ and $\ell_2(t)$ take negative values on (0, 1), bicubic interpolation can introduce small Gibbs-like overshoots near sharp fronts or humidity gradients.
- **Boundary degradation**: Within one cell of a non-periodic domain boundary (or on grids narrower than 4 points along an axis), the 4×4 stencil cannot be formed and degrades smoothly to bilinear interpolation.
- **Related literature**: Keys (1981) analyzed the broader one-parameter family of cubic convolution kernels (including Catmull–Rom splines, which enforce C¹ continuity at the cost of O(h³) rather than O(h⁴) accuracy).

- **Complexity**: O(16 N_d) construction and application.

---

## 3.5 Curvilinear & Unstructured Spatial Search (k-d Trees on S²)

When the source grid is curvilinear, reduced, or unstructured (so no closed-form inverse $(\lambda, \phi) \mapsto (x, y)$ exists), nearest-neighbor donors are found by embedding all N_s source coordinates onto the unit sphere S² ⊂ ℝ³ and indexing them in a **3D k-d tree** (Bentley, 1975).

Because chordal Euclidean distance $c = \|\mathbf{r}_1 - \mathbf{r}_2\|_2 = 2\sin(\Delta\sigma / 2)$ is strictly increasing with central angle $\Delta\sigma \in [0, \pi]$, minimizing squared 3D Euclidean distance c² finds the exact geodesic nearest neighbor without evaluating any trigonometric functions during tree traversal.

Two boundary rules govern spatial-tree queries:
1. **Equidistant tie-breaking**: On a general 2D/3D spatial tree, equidistant donors have no canonical 1D rounding direction; deterministic minimum-index selection ensures orientation-independent, reproducible results.
2. **Distance-gate masking**: To prevent a target point far outside a regional source domain from silently copying a distant boundary cell, an optional distance gate marks any query exceeding a local spacing threshold (e.g., one source cell width) as undefined rather than clamping.

- **Asymptotic Complexity**:
  - Tree construction: O(N_s log N_s).
  - Expected query time per target point: O(log N_s), giving O(N_d log N_s) overall (worst-case O(N_s^(2/3)) in 3D, rarely approached on smooth manifolds).

---

## 3.6 First-Order Conservative Area-Overlap Remapping

When remapping **extensive fluxes** (precipitation, radiation, runoff, tracer mass) between grids of different resolutions, pointwise interpolation fails to conserve the global integral $\int_{\mathbb{S}^2} f \, dA$.

Jones (1999) formalized **first-order conservative remapping** (SCRIP): each source cell Ω_s is treated as piecewise constant with value f_s, and the destination cell average $\bar{f}_d$ is the exact area-weighted average over all intersecting source cells:

$$\bar{f}_d = \frac{1}{A(\Omega_d)} \sum_{s} f_s \, A(\Omega_d \cap \Omega_s), \qquad W_{ds} = \frac{A(\Omega_d \cap \Omega_s)}{A(\Omega_d)}.$$

Summing $\bar{f}_d A(\Omega_d)$ over all destination cells recovers the exact global integral:

$$\sum_{d} \bar{f}_d \, A(\Omega_d) = \sum_{s} f_s \sum_{d} A(\Omega_d \cap \Omega_s) = \sum_{s} f_s \, A(\Omega_s).$$

### Spherical Polygon Area & Clipping

For a spherical n-gon bounded by great-circle arcs with interior angles $\alpha_1, \dots, \alpha_n$, **Girard's Theorem (1629)** states that the solid-angle area equals the **spherical excess**:

$$A(\Omega) = \left(\sum_{k=1}^{n} \alpha_k - (n - 2)\pi\right) R^2.$$

On latitude–longitude rectangles $[\lambda_1, \lambda_2] \times [\phi_1, \phi_2]$, the exact spherical area simplifies to the closed form:

$$A = R^2 (\lambda_2 - \lambda_1)(\sin\phi_2 - \sin\phi_1).$$

For general curvilinear quadrilaterals, intersections Ω_d ∩ Ω_s are computed by spherical Sutherland–Hodgman (1974) polygon clipping against great-circle half-spaces, and evaluated via Girard's excess or Green's theorem line integrals around cell edges (Jones, 1999).

### Fraction-Normalized Conservative Remapping

When a destination cell Ω_d is only partially covered by valid (unmasked) source cells—for example along a coastline or regional boundary—let the covered fraction be $F_d = \frac{1}{A(\Omega_d)} \sum_{s \in \mathcal{V}} A(\Omega_d \cap \Omega_s)$. Dividing by F_d yields **fraction-normalized weights**:

$$\widetilde{W}_{ds} = \frac{A(\Omega_d \cap \Omega_s)}{\sum_{s' \in \mathcal{V}} A(\Omega_d \cap \Omega_{s'})}, \qquad \sum_{s \in \mathcal{V}} \widetilde{W}_{ds} = 1,$$

which preserves constant fields along coastlines while remaining locally conservative over the wet/valid subdomain.

- **Asymptotic Complexity**:
  - Rectilinear separable overlap (1D intervals along λ and φ): $O(N_x^s + N_x^d + N_y^s + N_y^d + \mathrm{nnz})$.
  - General spherical polygon overlap with spatial bounding-box indexing: $O(N_d \log N_s + \mathrm{nnz} \cdot \bar{v})$, where $\bar{v}$ is the vertex count per clipped polygon.

---

## References & Further Reading

- Lagrange, J.-L. (1795). *Leçons élémentaires sur les mathématiques*. École Normale.
- Keys, R. G. (1981). "Cubic convolution interpolation for digital image processing." *IEEE Transactions on Acoustics, Speech, and Signal Processing*, 29(6), 1153–1160.
- Bentley, J. L. (1975). "Multidimensional binary search trees used for associative searching." *Communications of the ACM*, 18(9), 509–517.
- Jones, P. W. (1999). "First- and second-order conservative remapping schemes for grids in spherical coordinates." *Monthly Weather Review*, 127(9), 2204–2210.
- Girard, A. (1629). *Invention nouvelle en l'algèbre*. Amsterdam.
- Sutherland, I. E., & Hodgman, G. W. (1974). "Reentrant polygon clipping." *Communications of the ACM*, 17(1), 32–42.
