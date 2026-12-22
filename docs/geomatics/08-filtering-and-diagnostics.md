# Chapter 8 — Spatial Filtering, Spherical Averaging & Synoptic Geometry

> *“Once fields are remapped to a common mesh, synoptic meteorology extracts structure: smoothing grid-scale noise without phase distortion, averaging over spherical neighborhoods, locating pressure centers, and tracing isolines.”*

![Figure 7 — Spatial Filtering, Spherical-Cap Kernels & Isoline Topology](assets/spatial-diagnostics.svg)

---

## 8.1 Separable Digital Stencil Filtering

Numerical models generate high-wavenumber grid-scale noise (notably 2Δx checkerboarding). **Separable digital stencil filtering** (Shapiro, 1970, 1975) damps short wavelengths while preserving synoptic-scale amplitude and phase by applying a symmetric, odd-length 1D weight stencil $\mathbf{w} = (w_{-h}, \dots, w_0, \dots, w_{+h})$ (length L = 2h + 1, w_{−k} = w_k) sequentially along the zonal (x) axis and then the meridional (y) axis, repeated over N_pass ≥ 1 passes.

### Truncated-Edge Renormalization
For an interior point i at distance $h_{\mathrm{eff}} = \min(h,\, i,\, N_x - 1 - i)$ from the nearest boundary, the stencil is symmetrically truncated to [−h_eff, +h_eff] and renormalized so constant fields remain invariant:

$$\tilde{w}_k^{(h_{\mathrm{eff}})} = \frac{w_k}{\sum_{m = -h_{\mathrm{eff}}}^{h_{\mathrm{eff}}} w_m}, \qquad f^{\mathrm{new}}_i = \sum_{k = -h_{\mathrm{eff}}}^{h_{\mathrm{eff}}} \tilde{w}_k^{(h_{\mathrm{eff}})} \, f_{i+k}.$$

Boundary points (i = 0 or i = Nₓ − 1) are left unmodified along that pass, and the four domain corners remain strictly invariant across all passes. A zero-sum weight window ($\sum w_m = 0$) is singular and mathematically undefined.

### Spectral Response
For a plane wave e^(iκx) with dimensionless wavenumber κΔx ∈ [0, π], a single symmetric 1D pass with normalized weights w̃_k multiplies the wave amplitude by the real, zero-phase **response function**:

$$R(\kappa \Delta x) = \tilde{w}_0 + 2 \sum_{k=1}^{h} \tilde{w}_k \cos(k \kappa \Delta x).$$

For the classic 3-point binomial filter (1, 2, 1)/4 (Shapiro, 1970), $R(\kappa \Delta x) = \cos^2(\tfrac{\kappa \Delta x}{2})$, which annihilates 2Δx noise (R(π) = 0) with zero phase shift, while N_pass passes yield R(κΔx)^(N_pass).

- **Asymptotic Complexity**: Exploiting separability reduces 2D convolution from $O((2h + 1)^2 N_x N_y)$ to **$O(2(2h + 1) N_{\mathrm{pass}} N_x N_y)$**—a massive speedup for wide stencils.

---

## 8.2 Spherical-Cap & Grid-Radius Weighted Averaging

Spatial objective analysis and neighborhood post-processing replace each grid value f_i with a locally weighted average over all neighbors j within a search radius r (Nadaraya, 1964; Watson, 1964; Cressman, 1959; Barnes, 1964):

$$\bar{f}_i = \frac{\sum_{j \in \mathcal{B}_r(i)} K(d_{ij})\, \mathbb{I}_{ij}\, f_j}{\sum_{j \in \mathcal{B}_r(i)} K(d_{ij})\, \mathbb{I}_{ij}},$$

where $\mathcal{B}_r(i) = \{j : d_{ij} \le r\}$ is the neighborhood ball under either:
- **Great-circle geodesic distance** $d_{ij} = R_{\mathrm{DIST}}\,\Delta\sigma_{ij}$ on $R_{\mathrm{DIST}} = 6{,}370{,}997\text{ m}$ (spherical cap), or
- **Grid-index Euclidean distance** $d_{ij} = \sqrt{(i_j - i_i)^2 + (j_j - j_i)^2}$ (in grid-point units, respecting zonal periodicity on global domains).

Two canonical radial kernels K(d) are used:
1. **Uniform disk kernel**: $K(d) = 1$ for d ≤ r, 0 otherwise.
2. **Gaussian (Barnes) kernel**:
   $$K(d) = \exp\!\left(-\frac{d^2}{2\sigma^2}\right), \qquad d \le r,$$
   where σ > 0 is the smoothing length scale.

Optional physical similarity gates I_ij ∈ {0, 1} restrict averaging to meteorologically comparable neighbors—for example, requiring elevation difference |z_j − z_i| ≤ Δz_max (so valley stations do not average with mountaintops) and land-fraction difference |L_j − L_i| ≤ ΔL_max (preventing ocean–land thermal smearing).

- **Asymptotic Complexity**: $O(N_x N_y \cdot \bar{k})$ where the mean neighborhood size scales as $\bar{k} = O\big((r / \Delta s)^2\big)$.

---

## 8.3 Synoptic Extrema Detection (Highs & Lows)

Identifying synoptic-scale cyclones (**Lows**) and anticyclones (**Highs**) on a scalar field (such as mean sea-level pressure or 500 hPa geopotential height) relies on **strict 8-neighbor local extrema**.

A point (i, j) is classified as a strict local maximum (H) or minimum (L) if and only if:
1. All 8 surrounding Moore-neighborhood points $\mathcal{N}_8(i, j) = \{(i + \delta_i, j + \delta_j) : \delta_i, \delta_j \in \{-1, 0, 1\},\, (\delta_i, \delta_j) \neq (0, 0)\}$ exist and are finite (excluding non-periodic domain borders, while wrapping $i \pmod{N_x}$ across the antimeridian on longitudinally periodic global grids);
2. The center strictly dominates every neighbor:
   $$H:\quad f_{i,j} > f_{i',j'} \;\;\forall (i',j') \in \mathcal{N}_8(i,j), \qquad L:\quad f_{i,j} < f_{i',j'} \;\;\forall (i',j') \in \mathcal{N}_8(i,j).$$

Strict inequalities (>, <) exclude flat plateaus from generating spurious clusters of extrema.

- **Asymptotic Complexity**: O(8 Nₓ N_y) = O(Nₓ N_y) single pass over the grid.

---

## 8.4 Marching-Squares Isoline Extraction

Tracing contours (isobars, isotherms, isohypses) of a continuous scalar field f(x, y) = c on a structured quadrilateral mesh uses the **Marching Squares** algorithm (the 2D specialization of Lorensen & Cline, 1987).

Each grid cell [i, i+1] × [j, j+1] has four corner values (f₀₀, f₁₀, f₁₁, f₀₁), yielding 2⁴ = 16 topological sign configurations depending on whether each corner exceeds the isovalue c.

### Edge-Crossing Interpolation
Whenever two adjacent corners A, B straddle the contour value (f_A < c ≤ f_B or vice versa), the crossing point along edge AB is determined by linear interpolation:

$$t = \frac{c - f_A}{f_B - f_A} \in [0, 1], \qquad \mathbf{p} = (1 - t)\,\mathbf{p}_A + t\,\mathbf{p}_B.$$

### Saddle-Point Ambiguity & Decider
In the two **checkerboard (saddle) configurations**—where diagonally opposite corners are above c and the other two are below c—all four edges have crossings, admitting two topologically distinct pairings of the four edge points.

The ambiguity is resolved by evaluating the **bilinear cell-center mean** (the asymptotic decider of Nielson & Hamann, 1991, for bilinear saddles):

$$\bar{f} = \frac{1}{4}\,(f_{00} + f_{10} + f_{11} + f_{01}).$$

If f̄ ≥ c, the two high corners are connected across the cell center; if f̄ < c, the two low corners are connected. Connecting adjacent edge segments across shared cell faces assembles complete open and closed contour polylines.

- **Asymptotic Complexity**: O(Nₓ N_y) cell classification plus O(E) segment chaining, where E is the total number of contour edge crossings.

---

## References & Further Reading

- Shapiro, R. (1970). "Smoothing, filtering, and boundary effects." *Reviews of Geophysics*, 8(2), 359–387.
- Shapiro, R. (1975). "Linear filtering." *Mathematics of Computation*, 29(132), 1094–1097.
- Cressman, G. P. (1959). "An operational objective analysis system." *Monthly Weather Review*, 87(10), 367–374.
- Barnes, S. L. (1964). "A technique for maximizing details in numerical weather map analysis." *Journal of Applied Meteorology*, 3(4), 396–409.
- Nadaraya, E. A. (1964). "On estimating regression." *Theory of Probability and Its Applications*, 9(1), 141–142.
- Watson, G. S. (1964). "Smooth regression analysis." *Sankhyā*, Series A, 26(4), 359–372.
- Lorensen, W. E., & Cline, H. E. (1987). "Marching cubes: A high resolution 3D surface construction algorithm." *ACM SIGGRAPH Computer Graphics*, 21(4), 163–169.
- Nielson, G. M., & Hamann, B. (1991). "The asymptotic decider: Resolving the ambiguity in marching cubes." *Proceedings of IEEE Visualization '91*, 83–91.
