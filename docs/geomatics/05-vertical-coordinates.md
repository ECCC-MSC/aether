# Chapter 5 — Atmospheric & Oceanic Vertical Coordinate Systems

> *“In the vertical, the atmosphere is a thin, strongly stratified shell draped over steep mountains. Every vertical coordinate system is an attempt to reconcile the lower boundary condition at the terrain with horizontal smoothness aloft.”*

![Figure 4 — Atmospheric Vertical Coordinate Surfaces over Orography](assets/vertical-coordinates.svg)

---

## 5.1 Unified Family of Operational Vertical Coordinates

Across atmospheric circulation models, vertical levels are defined as surfaces of pressure p, logarithmic pressure ln p, or geometric height z, parameterized by level coefficients (A_k, B_k, C_k) and one or two surface reference fields. Ten canonical coordinate families span the evolution of numerical weather prediction from 1957 to the present:

| Family | Code | Vertical Space | Reference Surfaces | Governing Equation |
|---|---|---|---|---|
| Sigma | 1001 | Linear pressure | p₀ | $p_k = \sigma_k \, p_0$ |
| Eta | 1002 | Linear pressure | p₀ | $p_k = p_{\mathrm{top}} + \eta_k (p_0 - p_{\mathrm{top}})$ |
| Isobaric | 2001 | Linear pressure | None | $p_k = A_k$ |
| Geometric height | 4001 | Height | None | $z_k = A_k$ |
| Linear hybrid pressure | 5001 | Linear pressure | p₀ | $p_k = A_k + B_k p_0$ |
| Log hybrid pressure (unstaggered) | 5002 | Log pressure | p₀ | $\ln p_k = A_k + B_k \ln(p_0 / p_{\mathrm{ref}})$ |
| Log hybrid pressure (staggered) | 5005 | Log pressure | p₀ | $\ln p_k = A_k + B_k \ln(p_0 / p_{\mathrm{ref}})$ |
| SLEVE log hybrid pressure | 5100 | Log pressure | p₀, p₀,ls | $\ln p_k = A_k + B_k \ln(p_0 / p_{\mathrm{ref}}) + C_k \ln(p_{0,\mathrm{ls}} / p_{\mathrm{ref}})$ |
| Gal-Chen / Hybrid height | 21001 | Height | z_s, z_s,ls | $z_k = A_k + B_k z_s + C_k z_{s,\mathrm{ls}}$ |
| Staggered hybrid height ($m/t/w$) | 21002 | Height | z_s, z_s,ls | $z_k = A_k + B_k z_s + C_k z_{s,\mathrm{ls}}$ |

---

## 5.2 Classical Coordinates: Sigma, Eta, Isobaric, and Height

### Terrain-Following Sigma Coordinate (Phillips, 1957)
Norman Phillips (1957) eliminated the intersection of coordinate surfaces with mountains by normalizing pressure by the local surface pressure $p_0(\lambda, \phi)$:

$$\sigma = \frac{p}{p_0} \in [0, 1] \implies p_k = \sigma_k \, p_0.$$

While the Earth's surface is cleanly the single coordinate surface σ = 1, terrain undulations imprint all the way into the stratosphere, generating horizontal pressure-gradient truncation errors over steep orography.

### Eta Coordinate (Mesinger, 1984)
Introducing a finite model top p_top > 0 gives the affine form:

$$p_k = (1 - \eta_k) p_{\mathrm{top}} + \eta_k p_0 = A_k + B_k p_0, \qquad A_k = (1 - \eta_k) p_{\mathrm{top}},\; B_k = \eta_k.$$

### Isobaric (2001) and Constant-Height (4001) Coordinates
Purely horizontal reference surfaces $p_k = A_k$ (constant pressure) or $z_k = A_k$ (constant geometric altitude above mean sea level) are independent of surface topography (B_k = 0) and serve as standard synoptic analysis levels.

---

## 5.3 Hybrid Pressure Coordinates (Simmons & Burridge, 1981; Laprise, 1992)

To follow terrain near the ground while transitioning smoothly to flat isobaric surfaces in the upper troposphere and stratosphere, Simmons & Burridge (1981) introduced the **linear hybrid σ–p coordinate** (5001):

$$p_k = A_k + B_k p_0,$$

where B_k → 1, A_k → 0 at the surface and B_k → 0 aloft. Note that dimensional consistency requires explicit units: A_k and p₀ must share the same pressure unit (typically Pa, never guessed from magnitude).

### Logarithmic Hydrostatic-Pressure Coordinates (5002, 5005)
In hydrostatic balance, geometric height scales linearly with −ln p (since $dz = -\tfrac{R_d T}{g}\,d\ln p$). Following Laprise (1992) and Girard et al. (2014), the Canadian GEM model formulates hybrid levels directly in **logarithmic pressure** relative to a reference pressure p_ref (typically 10⁵ Pa):

$$\ln p_k = A_k + B_k \ln\!\left(\frac{p_0}{p_{\mathrm{ref}}}\right) \iff p_k = \exp(A_k)\left(\frac{p_0}{p_{\mathrm{ref}}}\right)^{B_k}.$$

In Charney–Phillips staggered models (5005), momentum levels (m) and thermodynamic levels (t) carry distinct (A_k, B_k) tables interleaved in the vertical, with the vertical metric decay controlled by shaping exponents (r₁, r₂):

$$B(\zeta) = \left(\frac{\zeta - \zeta_{\mathrm{top}}}{\zeta_{\mathrm{sfc}} - \zeta_{\mathrm{top}}}\right)^{r(\zeta)},$$

where r(ζ) varies smoothly between r₁ at the surface and r₂ aloft.

---

## 5.4 Two-Scale Terrain-Following Coordinates: SLEVE (5100) & Hybrid Height (21001, 21002)

Even with a single hybrid decay function B_k, small-scale mountain ridges (wavelengths of a few kilometers) decay at the same vertical rate as continental-scale plateaus (like the Rockies or Himalayas). To suppress short-wavelength terrain distortion rapidly with height while allowing broad planetary slopes to decay gently, Schär et al. (2002) introduced the **Smooth Level Vertical (SLEVE)** coordinate.

Surface orography is split into a **large-scale smoothed component** z_s,ls (with corresponding large-scale surface pressure p₀,ls) and a **small-scale residual** $z_s - z_{s,\mathrm{ls}}$.

### Logarithmic SLEVE Pressure Coordinate (5100)

$$\ln p_k = A_k + B_k \ln\!\left(\frac{p_0}{p_{\mathrm{ref}}}\right) + C_k \ln\!\left(\frac{p_{0,\mathrm{ls}}}{p_{\mathrm{ref}}}\right),$$

where B_k decays rapidly with altitude (damping small-scale mountain waves) and C_k decays slowly (retaining broad-scale terrain following). Because the coordinate inherently depends on two distinct surface fields, omitting p₀,ls is mathematically ill-posed unless an explicit single-surface fallback (p₀,ls ≡ p₀) is deliberately declared.

### Hybrid Height / Gal-Chen Coordinates (21001, 21002)
Generalizing Gal-Chen & Somerville (1975) to two terrain scales in geometric height yields:

$$z_k = A_k + B_k z_s + C_k z_{s,\mathrm{ls}},$$

with momentum (m), thermodynamic (t), and—in coordinate 21002—vertical-velocity (w) staggered tables. When the large-scale and small-scale decay exponents coincide (r₃ = r₁ and r₄ = r₂), the two-scale split degenerates cleanly to a single-surface coordinate (z_s,ls = z_s); when they differ, both surfaces are strictly required.

---

## 5.5 Hydrostatic Diagnostic Derivatives

In semi-implicit dynamical cores and thermodynamic post-processing, the local sensitivity of level pressure $\pi_k$ to surface pressure $\pi_s = p_0$ is required:

$$\frac{\partial \pi_k}{\partial \pi_s} = \begin{cases} B_k, & \text{linear hybrid } (5001), \\[6pt] B_k \, \dfrac{p_k}{p_0}, & \text{logarithmic hybrid } (5002, 5005). \end{cases}$$

For coordinate 1002 (η) or pure pressure/height coordinates, the corresponding hydrostatic sensitivity is either trivial or undefined.

- **Asymptotic Complexity**: Evaluating a 3D vertical coordinate cube of $N_{\mathrm{horiz}} = N_x N_y$ columns by N_k levels takes O(N_horiz N_k) arithmetic operations (embarrassingly parallel across columns).

---

## References & Further Reading

- Phillips, N. A. (1957). "A coordinate system having some special advantages for numerical forecasting." *Journal of Meteorology*, 14(2), 184–185.
- Gal-Chen, T., & Somerville, R. C. J. (1975). "On the use of a coordinate transformation for the solution of the Navier–Stokes equations." *Journal of Computational Physics*, 17(2), 209–228.
- Simmons, A. J., & Burridge, D. M. (1981). "An energy and angular-momentum conserving vertical finite-difference scheme and hybrid vertical coordinates." *Monthly Weather Review*, 109(4), 758–766.
- Mesinger, F. (1984). "A blocking technique for representation of mountains in atmospheric models." *Rivista di Meteorologia Aeronautica*, 44, 195–202.
- Laprise, R. (1992). "The Euler equations of motion with hydrostatic pressure as an independent variable." *Monthly Weather Review*, 120(1), 197–207.
- Schär, C., Leuenberger, D., Fuhrer, O., Lüthi, D., & Girard, C. (2002). "A new terrain-following vertical coordinate formulation for atmospheric prediction models." *Monthly Weather Review*, 130(10), 2459–2480.
- Girard, C., et al. (2014). "Staggered vertical discretization of the Canadian Environmental Multiscale (GEM) model using a coordinate of the log-hydrostatic-pressure type." *Monthly Weather Review*, 142(3), 1183–1196.
