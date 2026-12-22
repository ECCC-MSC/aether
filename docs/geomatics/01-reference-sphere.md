# Chapter 1 — The Reference Sphere, Radii, and Geodesic Distance

> *“The Earth is not a sphere, yet almost the entire edifice of global atmospheric dynamics treats it as one—and disagrees by three meters on its radius.”*

---

## 1.1 The Spherical Earth Approximation in Atmospheric Geomatics

While physical geodesy models the Earth as an oblate reference ellipsoid (such as WGS 84, with equatorial semi-major axis $a = 6{,}378{,}137.0\text{ m}$ and flattening $f = 1/298.257223563$), operational atmospheric and oceanic circulation models overwhelmingly adopt a **mean spherical Earth** of constant radius R. This choice eliminates meridional metric distortion from the primitive equations while introducing a maximum geometric eccentricity error of roughly 0.33%.

A subtle but consequential fact of operational meteorology is that **no single spherical radius is universal across all legacy geometric traditions**. Across the formal specifications unified here, three distinct radius contracts coexist:

| Constant | Value | True-Latitude Scale | Domain of Authority |
|---|---|---|---|
| R_PS | 6,371,000 m | $k_{60} = 1.866025$ | Polar stereographic projections (Northern & Southern hemispheres) |
| R_DIST | 6,370,997 m | — | Great-circle distance, Lambert conformal conic, spherical-cap averaging |
| R_GEO | 6,371,000 m | — | General cartographic grid spacing on non-stereographic projections |

> **Historical Note — Why 6,370,997 m?**
> The value 6,370,997 m derives from the older Hayford / International 1924 ellipsoid equal-area spherical radius, which entered North American meteorological software in the 1960s and 1970s (including early NMC and CMC forecast systems). The modern IUGG mean radius of the WGS 84 ellipsoid is $R_1 = \tfrac{1}{3}(2a + b) = 6{,}371{,}008.7714\text{ m}$. Treating R_PS and R_DIST as interchangeable introduces a systematic 0.47 ppm scale discrepancy—small in relative terms, yet measurable at the centimeter level on synoptic arcs.

---

## 1.2 Geodesic Arc Length on S²

Let two points on the sphere have geographic coordinates (φ₁, λ₁) and (φ₂, λ₂), where φ ∈ [−π/2, π/2] is latitude and λ is longitude. Embedding each point on the unit sphere S² ⊂ ℝ³ gives the unit position vector:

$$\mathbf{r}(\phi, \lambda) = \begin{pmatrix} \cos\phi \cos\lambda \\ \cos\phi \sin\lambda \\ \sin\phi \end{pmatrix}, \qquad \|\mathbf{r}\|_2 = 1.$$

The shortest path between r₁ and r₂ on the sphere is the **great-circle arc** subtending central angle $\Delta \sigma \in [0, \pi]$, with geodesic length:

$$d = R \, \Delta \sigma.$$

### Spherical Law of Cosines

Taking the Euclidean inner product $\mathbf{r}_1 \cdot \mathbf{r}_2 = \cos\Delta\sigma$ yields the classical **Spherical Law of Cosines** (known in various forms since Hipparchus and al-Battānī):

$$\Delta \sigma = \arccos\!\Big(\sin\phi_1 \sin\phi_2 + \cos\phi_1 \cos\phi_2 \cos(\lambda_2 - \lambda_1)\Big).$$

In finite-precision arithmetic, when $\Delta \sigma \ll 1$, $\cos\Delta\sigma \approx 1 - \tfrac{1}{2}\Delta\sigma^2$ loses half of its significant digits near 1 (catastrophic cancellation). Moreover, rounding can push the argument slightly outside [−1, 1], requiring clamping to [−1, 1] before applying arccos.

### Haversine Formulation

To preserve numerical accuracy at arbitrarily short distances, Sinnott (1984) popularized the **Haversine** identity using $\operatorname{hav}(\theta) = \sin^2(\theta / 2) = \tfrac{1 - \cos\theta}{2}$:

$$\operatorname{hav}(\Delta \sigma) = \sin^2\!\left(\frac{\phi_2 - \phi_1}{2}\right) + \cos\phi_1 \cos\phi_2 \sin^2\!\left(\frac{\lambda_2 - \lambda_1}{2}\right),$$

$$\Delta \sigma = 2 \arcsin\!\Big(\min\!\big(1, \sqrt{\operatorname{hav}(\Delta\sigma)}\big)\Big) = 2 \operatorname{atan2}\!\Big(\sqrt{a},\, \sqrt{1 - a}\Big), \quad a = \operatorname{hav}(\Delta\sigma).$$

Equivalently, in ℝ³ chordal geometry, the Euclidean chord length $c = \|\mathbf{r}_2 - \mathbf{r}_1\|_2$ satisfies:

$$c = 2 \sin\!\left(\frac{\Delta\sigma}{2}\right) \implies \Delta\sigma = 2 \arcsin\!\left(\frac{c}{2}\right).$$

Because $c(\Delta\sigma)$ is strictly monotonically increasing on $\Delta\sigma \in [0, \pi]$, **nearest-neighbor ordering on the sphere is invariant** under replacing great-circle distance with squared 3D Euclidean chord distance c²—a foundational fact exploited by spatial search trees (Chapter 3).

### Sensitivity to the 3 m Radius Difference

Consider a 1° meridional arc from $(45^\circ\text{N}, 70^\circ\text{W})$ to $(46^\circ\text{N}, 70^\circ\text{W})$, where $\Delta\sigma = \tfrac{\pi}{180}\text{ rad}$:

$$d_{\mathrm{PS}} = 6{,}371{,}000 \cdot \frac{\pi}{180} \approx 111{,}194.9266\text{ m}, \qquad d_{\mathrm{DIST}} = 6{,}370{,}997 \cdot \frac{\pi}{180} \approx 111{,}194.8743\text{ m}.$$

The difference is $\Delta d = 3 \cdot \tfrac{\pi}{180} \approx 0.05236\text{ m}$ (5.24 cm per degree of arc). Preserving the exact radius assigned to each projection and distance operator prevents silent drift across subsystems.

- **Asymptotic Complexity**: Evaluating a single geodesic distance requires a constant number of transcendental operations, O(1) per point pair, or O(N) for N pairs.

---

## 1.3 Longitude Topology, Branch Cuts, and Periodicity

The sphere S² has no intrinsic longitudinal boundary, yet every planar coordinate chart must cut the circle S¹ at a meridian. Two canonical branch-cut conventions are in operational use:

1. **East-positive convention** [0°, 360°): Standard in WMO GRIB tables, ECMWF Gaussian grids, and global spectral models.
2. **Signed Greenwich convention** [−180°, 180°): Standard in GIS, web cartography, and regional North American domains.

The two conventions are related by the modular projection:

$$\lambda_{[-180, 180)} = \big((\lambda + 180^\circ) \bmod 360^\circ\big) - 180^\circ, \qquad \lambda_{[0, 360)} = \lambda \bmod 360^\circ.$$

A critical geometric rule is that **longitude convention is an explicit property of the coordinate domain, never an implicit rewrite**: e.g., 270°E on a [0°, 360°) grid and −90° on a [−180°, 180°) grid represent the same meridian, but must remain consistent with the domain's branch cut to avoid discontinuities across the prime meridian or antimeridian.

### Zonal Periodicity and the Repeated Seam

A global grid with Nₓ longitudinal columns satisfies one of two cyclic topologies:

- **Unique-meridian periodicity (period Nₓ)**: Columns span $\lambda_i = \lambda_0 + i\,\Delta\lambda$ for $i = 0, \dots, N_x - 1$ with $N_x\,\Delta\lambda = 360^\circ$. Column Nₓ identifies with column 0:
  $$i \equiv i \pmod{N_x}.$$
- **Repeated-seam periodicity (period Nₓ − 1)**: Both $\lambda_0 = 0^\circ$ and $\lambda_{N_x - 1} = 360^\circ$ are stored as distinct columns representing the same physical meridian. Wrapping across the seam must step modulo Nₓ − 1:
  $$i \equiv i \pmod{N_x - 1}.$$
  Wrapping modulo Nₓ on a repeated-seam grid introduces a zero-width ghost interval at the seam and double-counts the Greenwich meridian in area integrals and stencils.

Similarly, pole-inclusive meridional grids place grid points directly on φ = ±90° with $\Delta\lambda = 360^\circ / (N_x - 1)$, whereas pole-exclusive (cell-centered) grids offset latitudes by $\pm \tfrac{1}{2}\Delta\phi$ so no point lies on the polar coordinate singularity.

---

## References & Further Reading

- Snyder, J. P. (1987). *Map Projections—A Working Manual*. U.S. Geological Survey Professional Paper 1395.
- Sinnott, R. W. (1984). "Virtues of the Haversine." *Sky and Telescope*, 68(2), 159.
- Moritz, H. (2000). "Geodetic Reference System 1980." *Journal of Geodesy*, 74(1), 128–133.
