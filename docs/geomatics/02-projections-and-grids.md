# Chapter 2 — Map Projections & Spherical Grid Systems

> *“By Gauss's Theorema Egregium, the sphere cannot be mapped to the plane without distortion. Every meteorological grid is therefore a calculated trade-off between conformality, area fidelity, polar regularity, and computational simplicity.”*

![Figure 1 — Spherical Map Projections & Global Grid Families](assets/projections-and-grids.svg)

---

## 2.1 Regular Latitude–Longitude Meshes

The simplest discretization of S² places nodes on a Cartesian product of uniform longitude and latitude axes:

$$\lambda_i = \lambda_0 + i\,\Delta\lambda, \qquad \phi_j = \phi_0 + j\,\Delta\phi, \qquad 0 \le i < N_x,\; 0 \le j < N_y.$$

Three global and regional variants arise in operational meteorology:

1. **Pole-exclusive global grid (Type A)**: Δλ = 360° / Nₓ, Δφ = 180° / N_y, with latitudes centered in each band: $\phi_j = -90^\circ + (j + \tfrac{1}{2})\Delta\phi$. No node sits on a pole.
2. **Pole-inclusive global grid (Type B)**: Includes both poles and both seam endpoints, so Δλ = 360° / (Nₓ − 1) and Δφ = 180° / (N_y − 1), with φ₀ = −90° and φ_{N_y−1} = +90°.
3. **Regional latitude–longitude grid (Type L)**: Arbitrary origin (λ₀, φ₀) and uniform increments (Δλ, Δφ).

Forward and inverse coordinate mappings are affine (O(1) per point):

$$x(\lambda) = \frac{\lambda - \lambda_0}{\Delta\lambda}, \qquad y(\phi) = \frac{\phi - \phi_0}{\Delta\phi}.$$

---

## 2.2 Gaussian and Reduced Gaussian Grids

Global spectral atmospheric models expand fields in spherical harmonics $Y_n^m(\lambda, \phi) = P_n^m(\sin\phi)\,e^{im\lambda}$. To evaluate the meridional Legendre transform with exact polynomial quadrature up to degree $2N - 1$, latitudes are placed at the **Gauss–Legendre quadrature nodes** (Gauss, 1814):

$$\phi_j = \arcsin(\mu_j), \qquad P_N(\mu_j) = 0, \qquad j = 1, \dots, N,$$

where P_N(μ) is the ordinary Legendre polynomial of degree N on [−1, 1]. The corresponding quadrature weights are:

$$w_j = \frac{2}{(1 - \mu_j^2)\,[P_N'(\mu_j)]^2}, \qquad \sum_{j=1}^{N} w_j = 2.$$

Because the roots of P_N lie strictly inside (−1, 1), Gaussian grids never place points on the poles.

### Reduced & Octahedral Gaussian Grids

On a full Gaussian grid, circles of latitude shrink as cos φ, causing severe zonal overcrowding near the poles and imposing a restrictive Courant–Friedrichs–Lewy (CFL) time-step limit. Hortal & Simmons (1991) introduced the **reduced Gaussian grid**, decreasing the number of longitudinal points N_λ(j) toward the poles so the physical zonal spacing $\Delta s_\lambda = R \cos\phi_j \cdot \tfrac{2\pi}{N_\lambda(j)}$ remains quasi-uniform.

At ECMWF, Malardel et al. (2016) introduced the **octahedral reduced Gaussian grid** (ON), where the number of points on latitude ring j (counted from the nearest pole, j = 1, …, N) follows the exact arithmetic progression:

$$N_\lambda(j) = 4j + 16, \qquad \lambda_{j,k} = k \cdot \frac{360^\circ}{N_\lambda(j)}, \qquad k = 0, \dots, N_\lambda(j) - 1.$$

> **Interesting Fact — Why "Octahedral"?**
> If you triangulate a regular octahedron inscribed in the sphere with N subdivisions per triangular face edge, the number of vertices on each latitude ring grows linearly by 4 per ring from pole to equator—giving $N_\lambda(j) = 4j + 16$ (with a 4-point offset per quadrant for polar stability) and four times as many points at the equator as a classic cubic-truncation grid of the same spectral resolution.

- **Asymptotic Complexity**: Computing all N Gauss–Legendre roots via Newton–Raphson with Tricomi initial approximations takes O(N²) using the three-term Legendre recurrence, or O(N) using Bogaert's (2014) asymptotic formulas. Generating coordinates for all M = ∑ N_λ(j) points is O(M).

---

## 2.3 Polar Stereographic Projection

First described by Hipparchus in the 2nd century BCE for the astrolabe, the **Polar Stereographic projection** projects points on the sphere from the opposite pole onto a plane perpendicular to the polar axis. It is **conformal** (preserving local angles and infinitesimal shapes) and maps circles on the sphere to circles or straight lines on the plane.

In operational meteorology, the projection plane is **secant** at true latitude φ₀ = ±60°, yielding the scale factor:

$$k_{60} = 1 + \sin 60^\circ \approx 1.866025.$$

For a Northern Hemisphere projection on sphere $R_{\mathrm{PS}} = 6{,}371{,}000\text{ m}$ with grid spacing Δs (at 60°N), orientation angle dgrw (degrees west of Greenwich along the positive x-axis), and pole coordinates (x_p, y_p):

$$r(\phi) = \frac{k_{60} R_{\mathrm{PS}}}{\Delta s} \tan\!\left(\frac{\pi}{4} - \frac{\phi}{2}\right), \qquad \theta(\lambda) = \lambda + \mathrm{dgrw},$$

$$x = x_p + r\cos\theta, \qquad y = y_p + r\sin\theta.$$

The **inverse projection** recovers (φ, λ) in closed form from Δx = x − x_p, Δy = y − y_p, r = √(Δx² + Δy²):

$$\phi = \frac{\pi}{2} - 2 \arctan\!\left(\frac{r\,\Delta s}{k_{60} R_{\mathrm{PS}}}\right), \qquad \lambda = \operatorname{atan2}(\Delta y, \Delta x) - \mathrm{dgrw}.$$

For the Southern Hemisphere, the signs of φ and the orientation azimuth reverse symmetrically. The local map scale factor varies with latitude as:

$$m(\phi) = \frac{1 + \sin 60^\circ}{1 + \sin\phi},$$

which equals 1 at 60°N, 0.933 at the North Pole, and 1.866 at the Equator.

- **Asymptotic Complexity**: O(1) per point forward and inverse.

---

## 2.4 Lambert Conformal Conic Projection

Introduced by Johann Heinrich Lambert in 1772, the **Lambert Conformal Conic** projection maps the sphere onto a cone coaxial with the Earth's rotation axis, secant at two standard parallels φ₁ and φ₂ (or tangent when φ₁ = φ₂). It is ideal for mid-latitude regional domains because scale distortion remains minimal across a wide east–west band.

Using the geodesic radius $R_{\mathrm{DIST}} = 6{,}370{,}997\text{ m}$, define the **cone constant** n:

$$n = \begin{cases} \sin\phi_1, & \phi_1 = \phi_2, \\[6pt] \dfrac{\ln(\cos\phi_1 / \cos\phi_2)}{\ln\!\Big(\tan(\tfrac{\pi}{4} + \tfrac{\phi_2}{2}) \big/ \tan(\tfrac{\pi}{4} + \tfrac{\phi_1}{2})\Big)}, & \phi_1 \neq \phi_2, \end{cases}$$

and the reference constant $F = \dfrac{\cos\phi_1 \tan^n(\tfrac{\pi}{4} + \tfrac{\phi_1}{2})}{n}$. A point (φ, λ) maps to polar-conic coordinates (ρ, θ) relative to central meridian λ₀ and origin latitude φ₀:

$$\rho(\phi) = \frac{R_{\mathrm{DIST}} F}{\tan^n(\tfrac{\pi}{4} + \tfrac{\phi}{2})}, \qquad \theta = n(\lambda - \lambda_0),$$

$$x = \rho \sin\theta, \qquad y = \rho(\phi_0) - \rho \cos\theta.$$

The inverse recovers $\rho = \operatorname{sgn}(n)\sqrt{x^2 + (\rho_0 - y)^2}$ and $\theta = \operatorname{atan2}(x, \rho_0 - y)$:

$$\phi = 2\arctan\!\left(\left(\frac{R_{\mathrm{DIST}} F}{\rho}\right)^{1/n}\right) - \frac{\pi}{2}, \qquad \lambda = \lambda_0 + \frac{\theta}{n}.$$

- **Asymptotic Complexity**: O(1) per point forward and inverse.

---

## 2.5 Rotated Spherical Coordinates

Rather than projecting onto a flat plane (which inevitably introduces map-scale distortion away from true parallels), limited-area and stretched global models often remain directly on S² while rotating the coordinate pole away from the domain of interest.

Given two geographical reference points (φ₁, λ₁) (the rotated equator's center) and (φ₂, λ₂) (a point along the rotated equator to its east), construct an orthonormal right-handed triad $(\hat{\mathbf{e}}_1, \hat{\mathbf{e}}_2, \hat{\mathbf{e}}_3) \in SO(3)$:

$$\hat{\mathbf{e}}_1 = \mathbf{r}(\phi_1, \lambda_1), \qquad \hat{\mathbf{e}}_3 = \frac{\hat{\mathbf{e}}_1 \times \mathbf{r}(\phi_2, \lambda_2)}{\|\hat{\mathbf{e}}_1 \times \mathbf{r}(\phi_2, \lambda_2)\|_2}, \qquad \hat{\mathbf{e}}_2 = \hat{\mathbf{e}}_3 \times \hat{\mathbf{e}}_1.$$

The rotation matrix $\mathbf{Q} = [\hat{\mathbf{e}}_1 \;\; \hat{\mathbf{e}}_2 \;\; \hat{\mathbf{e}}_3]^\top \in SO(3)$ transforms any geographic unit vector $\mathbf{r} \in \mathbb{S}^2$ to its rotated-sphere counterpart r′ = Qr, with inverse r = Qᵀ r′. Rotated coordinates (φ′, λ′) follow immediately from $\mathbf{r}' = (\cos\phi'\cos\lambda', \cos\phi'\sin\lambda', \sin\phi')^\top$.

> **Geometric Insight**: Because $\mathbf{Q} \in SO(3)$ is an exact isometry of S², distances, areas, and angles are preserved with **zero distortion**—the grid simply experiences the mild $\cos\phi'$ convergence of an equatorial belt, which stays within $1 - \cos\phi' \le 29\%$ even for a ±45° band.

On a stretched rotated grid (Type Z), non-uniform 1D coordinate axes λ′(i) and φ′(j) are inverted by monotonic binary search in O(log Nₓ + log N_y) per point.

---

## 2.6 The Yin–Yang Overset Spherical Grid

To cover the entire sphere with quasi-uniform, orthogonal cells while avoiding both polar singularities and unstructured-mesh overhead, Kageyama & Sato (2004) proposed the **Yin–Yang grid** (adopted operationally in the Canadian GEM model by Qaddouri & Lee, 2011).

The Yin–Yang grid consists of two identical, low-latitude rotated latitude–longitude patches:
- **Yin patch**: |φ′| ≤ 45°, |λ′| ≤ 135° (with a small overlap halo).
- **Yang patch**: Identical geometry, rotated by the involution matrix:
  $$\mathbf{Q}_{\mathrm{YY}} = \begin{pmatrix} -1 & 0 & 0 \\ 0 & 0 & 1 \\ 0 & 1 & 0 \end{pmatrix}, \qquad \mathbf{Q}_{\mathrm{YY}}^2 = \mathbf{I}, \quad \det\mathbf{Q}_{\mathrm{YY}} = +1.$$

Note that Q_YY maps the Yin equator to the Yang prime meridian and vice versa (a 180° rotation about the axis $(0, \tfrac{1}{\sqrt{2}}, \tfrac{1}{\sqrt{2}})$). Together, Yin and Yang cover 100% of S² with an overlap area of roughly 6%, a maximum cell-area ratio of √2 ≈ 1.414, and completely orthogonal local coordinate lines on each panel.

- **Asymptotic Complexity**: O(1) per point to test panel ownership and transform via Q_YY.

---

## References & Further Reading

- Gauss, C. F. (1814). *Methodus nova integralium valores per approximationem inveniendi*. Commentationes Societatis Regiae Scientiarum Gottingensis.
- Lambert, J. H. (1772). *Anmerkungen und Zusätze zur Entwerfung der Land- und Himmelscharten*. Beiträge zum Gebrauche der Mathematik.
- Hortal, M., & Simmons, A. J. (1991). "Use of reduced Gaussian grids in spectral models." *Monthly Weather Review*, 119(4), 1057–1074.
- Kageyama, A., & Sato, T. (2004). "The 'Yin-Yang grid': An overset grid in spherical geometry." *Geochemistry, Geophysics, Geosystems*, 5(9), Q09005.
- Qaddouri, A., & Lee, V. (2011). "The Canadian Global Environmental Multiscale model on the Yin-Yang grid system." *Quarterly Journal of the Royal Meteorological Society*, 137(660), 1913–1926.
- Malardel, S., et al. (2016). "A new grid for the IFS." *ECMWF Newsletter*, 146, 23–28.
- Bogaert, I. (2014). "Iteration-free computation of Gauss–Legendre quadrature nodes and weights." *SIAM Journal on Scientific Computing*, 36(3), A1008–A1026.
