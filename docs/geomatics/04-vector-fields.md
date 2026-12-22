# Chapter 4 — Vector Fields & Spherical Wind Rotation

> *“Scalar interpolation is coordinate-free, but a horizontal wind vector lives in the local tangent plane T_p S². Moving a vector between two projections without rotating its basis is a geometric error.”*

![Figure 3 — Local Tangent-Plane Wind Rotation & Meteorological Azimuth](assets/wind-rotation.svg)

---

## 4.1 Local Tangent Bases on the Sphere

At any non-polar point $p = (\phi, \lambda) \in \mathbb{S}^2$, the geographic **east–north orthonormal tangent basis** is obtained by normalizing the partial derivatives of $\mathbf{r}(\phi, \lambda)$:

$$\hat{\mathbf{e}}_\lambda = \begin{pmatrix} -\sin\lambda \\ \cos\lambda \\ 0 \end{pmatrix}, \qquad \hat{\mathbf{e}}_\phi = \begin{pmatrix} -\sin\phi\cos\lambda \\ -\sin\phi\sin\lambda \\ \cos\phi \end{pmatrix}.$$

A horizontal wind vector $\mathbf{V} \in T_p\mathbb{S}^2$ decomposes in the geographic basis as $\mathbf{V} = u_{\mathrm{geo}}\hat{\mathbf{e}}_\lambda + v_{\mathrm{geo}}\hat{\mathbf{e}}_\phi$, where u_geo is eastward (zonal) velocity and v_geo is northward (meridional) velocity.

On a projected or rotated grid, however, model dynamics store components (u_g, v_g) along the local grid coordinate directions (û_g, v̂_g). Because both bases are orthonormal in the same tangent plane T_p S², they are related by a pure 2D orthogonal rotation through the **meridian convergence angle** θ:

$$\begin{pmatrix} u_{\mathrm{geo}} \\ v_{\mathrm{geo}} \end{pmatrix} = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix} \begin{pmatrix} u_g \\ v_g \end{pmatrix}, \qquad \begin{pmatrix} u_g \\ v_g \end{pmatrix} = \begin{pmatrix} \cos\theta & \sin\theta \\ -\sin\theta & \cos\theta \end{pmatrix} \begin{pmatrix} u_{\mathrm{geo}} \\ v_{\mathrm{geo}} \end{pmatrix}.$$

Because the rotation matrix lies in SO(2), wind speed is strictly invariant: $\|\mathbf{V}_{\mathrm{geo}}\|_2 = \sqrt{u_{\mathrm{geo}}^2 + v_{\mathrm{geo}}^2} = \sqrt{u_g^2 + v_g^2}$.

---

## 4.2 Meridian Convergence Across Projections

### Regular Latitude–Longitude & Gaussian Grids
Grid lines coincide everywhere with meridians and parallels, so θ ≡ 0 and (u_geo, v_geo) = (u_g, v_g).

### Polar Stereographic Grids
On a Northern Hemisphere polar stereographic grid with orientation angle dgrw (degrees west of Greenwich along the positive x-axis), the angle between the grid x-axis and local geographic east at longitude λ is:

$$\theta_{\mathrm{N}}(\lambda) = \lambda + \mathrm{dgrw} \qquad (\text{with sign convention matching } x\text{-axis azimuth}).$$

For a wind vector with grid components (u_g, v_g) at longitude λ, the geographic meteorological direction shifts linearly with longitude as meridians converge toward the pole: e.g., a pure grid-x flow (u_g, v_g) = (1, 0) at λ = 20°E with dgrw = 10° has meteorological direction 30° (not 270°).

### Rotated Spherical & Yin–Yang Grids
For a rotated sphere with SO(3) rotation matrix Q (Chapter 2.5), the local rotated tangent basis $(\hat{\mathbf{e}}_{\lambda'}, \hat{\mathbf{e}}_{\phi'})$ embedded in geographic ℝ³ is simply $\mathbf{Q}^\top \hat{\mathbf{e}}_{\lambda'}'$ and $\mathbf{Q}^\top \hat{\mathbf{e}}_{\phi'}'$. Taking inner products with the geographic tangent basis gives the exact rotation cosines without any polar ambiguity:

$$\cos\theta = \hat{\mathbf{e}}_\lambda \cdot (\mathbf{Q}^\top \hat{\mathbf{e}}_{\lambda'}'), \qquad \sin\theta = \hat{\mathbf{e}}_\phi \cdot (\mathbf{Q}^\top \hat{\mathbf{e}}_{\lambda'}').$$

For **Yin–Yang** remapping, interpolating vector components directly across the Yin–Yang overlap or near the geographic poles suffers from the coordinate singularity of (ê_λ, ê_φ) at φ = ±90°. The geometrically sound procedure lifts the wind vector into 3D Cartesian space:

$$\mathbf{V}_{3\mathrm{D}} = u_{\mathrm{geo}}\hat{\mathbf{e}}_\lambda + v_{\mathrm{geo}}\hat{\mathbf{e}}_\phi \in \mathbb{R}^3,$$

interpolates the three smooth Cartesian components (V_X, V_Y, V_Z) on the sphere, and projects back onto the destination tangent basis (û_d, v̂_d).

- **Asymptotic Complexity**: O(1) per grid point for both 2D convergence rotation and 3D tangent-space transport.

---

## 4.3 Meteorological Speed & Azimuth Convention

In physics and mathematics, vector angles are measured counter-clockwise from the positive x-axis (east) in the direction the vector *points*. In meteorology, by centuries-old maritime convention codified in **WMO No. 306**, wind direction α is the **azimuth from which the wind blows**, measured clockwise from geographic North (0° / 360°):

$$V = \sqrt{u_{\mathrm{geo}}^2 + v_{\mathrm{geo}}^2}, \qquad \alpha = \Big(270^\circ - \operatorname{atan2}(v_{\mathrm{geo}},\, u_{\mathrm{geo}})\Big) \bmod 360^\circ.$$

| Wind Vector (u_geo, v_geo) | Physical Flow | Meteorological Azimuth α |
|---|---|---|
| (+1, 0) | Blowing eastward (from the West) | 270° (Westerly) |
| (−1, 0) | Blowing westward (from the East) | 90° (Easterly) |
| (0, +1) | Blowing northward (from the South) | 180° (Southerly) |
| (0, −1) | Blowing southward (from the North) | 0° / 360° (Northerly) |

The inverse transformation from speed V and meteorological direction α is:

$$u_{\mathrm{geo}} = -V \sin\alpha, \qquad v_{\mathrm{geo}} = -V \cos\alpha.$$

---

## 4.4 WMO Wind-Barb Quantization

Synoptic weather charts encode wind speed and direction via **wind barbs** pointing into the wind. Speeds are expressed in **knots** (kt, nautical miles per hour). By the 1929 International Extraordinary Hydrographic Conference definition of the international nautical mile (1 nmi ≡ 1,852 m exactly), the exact conversion from SI m s⁻¹ to knots is:

$$V_{\mathrm{kt}} = \frac{3600}{1852}\, V_{\mathrm{m\,s^{-1}}} \approx 1.94384449244\,\, V_{\mathrm{m\,s^{-1}}}.$$

> **Numerical Caution**: Using the truncated decimal approximation $1 / 0.514444 \approx 1.94384617$ shifts speeds near 3.85833 m s⁻¹ across the 7.5 kt quantization boundary, flipping a 5 kt half-barb into a 10 kt full barb.

Under WMO quantization, V_kt is rounded to the nearest multiple of 5 kt:

$$V_5 = 5 \cdot \operatorname{round}\!\left(\frac{V_{\mathrm{kt}}}{5}\right),$$

and decomposed greedily into:
- **Calm** (V₅ = 0 kt, i.e., V_kt < 2.5 kt): concentric circle, no shaft,
- **Pennants (flags)**: $n_{50} = \lfloor V_5 / 50 \rfloor$ triangles (50 kt each),
- **Full barbs**: $n_{10} = \lfloor (V_5 \bmod 50) / 10 \rfloor$ long ticks (10 kt each),
- **Half barb**: $n_{5} = \lfloor (V_5 \bmod 10) / 5 \rfloor \in \{0, 1\}$ short tick (5 kt).

- **Asymptotic Complexity**: O(1) per wind observation.

---

## References & Further Reading

- World Meteorological Organization (2019). *Manual on Codes (WMO-No. 306)*, Vol. I.1, Part A — Alphanumeric Codes (FM 12 SYNOP).
- Snyder, J. P. (1987). *Map Projections—A Working Manual*. USGS Professional Paper 1395 (Meridian Convergence).
- Qaddouri, A., & Lee, V. (2011). "The Canadian Global Environmental Multiscale model on the Yin-Yang grid system." *QJRMS*, 137(660), 1913–1926.
