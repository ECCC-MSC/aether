# Chapter 6 — One-Dimensional Column Interpolation & Extrapolation

> *“Horizontally, the atmosphere is quasi-isotropic; vertically, pressure drops exponentially by three orders of magnitude across the troposphere and stratosphere, demanding non-uniform column kernels and physically grounded extrapolation.”*

![Figure 5 — Vertical Column Interpolation, Extrapolation & Depth Overlap](assets/vertical-interpolation.svg)

---

## 6.1 Monotonic Bracketing & Coordinate Space

Consider a single vertical column with N_s strictly monotonic source levels v₀, v₁, …, v_{N_s−1} (either increasing, as in geometric height z or ocean depth, or decreasing, as in pressure p and ln p) and corresponding state values f₀, …, f_{N_s−1}.

For any target level v*, the first step is **monotonic bracketing**: finding the unique interval index k ∈ {0, …, N_s − 2} such that v* lies between v_k and $v_{k+1}$.

- **Asymptotic Complexity**: Binary search locates each target bracket in O(log N_s) per target level, or O(N_d log N_s) per column. When target levels are also monotonic, a two-pointer merge scan reduces column bracketing to O(N_s + N_d).

> **Physical Choice of Vertical Abscissa**: Because temperature varies nearly linearly with height z and $dz \propto -d\ln p$ under hydrostatic balance, interpolating atmospheric profiles in **ln p** (rather than linear p) yields exact profiles for an isothermal or constant-lapse-rate atmosphere and dramatically reduces interpolation error across the upper troposphere.

---

## 6.2 One-Dimensional Interpolation Kernels

Let v* lie in the bracket [v_k, v_{k+1}] (assuming increasing order without loss of generality; decreasing columns are handled symmetrically by sign reversal), with interval width $\Delta v_k = v_{k+1} - v_k$ and normalized coordinate:

$$t = \frac{v^* - v_k}{\Delta v_k} \in [0, 1].$$

### 1. Nearest-Neighbor Interpolation
Selects the endpoint closer to v*:

$$f(v^*) = \begin{cases} f_k, & |v^* - v_k| < |v_{k+1} - v^*|, \\ f_{k+1}, & |v^* - v_k| \ge |v_{k+1} - v^*|. \end{cases}$$

The strict inequality < guarantees that an exact midpoint tie (t = 1/2) deterministically selects the upper-index sample f_{k+1} in full double precision.

### 2. Piecewise Linear Interpolation
$$f(v^*) = (1 - t)\,f_k + t\,f_{k+1} = f_k + \frac{v^* - v_k}{v_{k+1} - v_k}\,(f_{k+1} - f_k).$$

Piecewise linear interpolation is C⁰, strictly shape-preserving (monotone), and exact for linear profiles (O(Δv²) error).

### 3. Cubic Lagrange Interpolation (Non-Uniform Grid)
On an interior bracket (1 ≤ k ≤ N_s − 3) with four surrounding nodes {v_{k−1}, v_k, v_{k+1}, v_{k+2}}, the unique degree-3 interpolating polynomial (Lagrange, 1795) is:

$$f(v^*) = \sum_{m = k-1}^{k+2} f_m \prod_{\substack{j = k-1 \\ j \neq m}}^{k+2} \frac{v^* - v_j}{v_m - v_j}.$$

On the two boundary intervals (k = 0 or k = N_s − 2), where four symmetric neighbors do not exist, operational column schemes either degrade cleanly to piecewise linear interpolation or use a one-sided 4-point stencil.

### 4. Cubic Hermite Interpolation (C¹ Smooth)
Cubic Lagrange interpolation has discontinuous first derivatives across nodes. **Cubic Hermite interpolation** (Hermite, 1878) enforces both value and slope continuity (C¹) across every level interface using the four Hermite basis polynomials on t ∈ [0, 1]:

$$\begin{aligned}
h_{00}(t) &= 2t^3 - 3t^2 + 1, & h_{10}(t) &= t^3 - 2t^2 + t, \\
h_{01}(t) &= -2t^3 + 3t^2, & h_{11}(t) &= t^3 - t^2,
\end{aligned}$$

$$f(v^*) = h_{00}(t)\,f_k + h_{10}(t)\,\Delta v_k\, d_k + h_{01}(t)\,f_{k+1} + h_{11}(t)\,\Delta v_k\, d_{k+1},$$

where $d_k \approx \left.\frac{\partial f}{\partial v}\right|_{v_k}$ is the estimated local vertical derivative at node k. On non-uniform grids, d_k is computed from weighted secant slopes $s_k = \frac{f_{k+1} - f_k}{v_{k+1} - v_k}$ (such as the parabolic three-point derivative):

$$d_k = \frac{\Delta v_k\, s_{k-1} + \Delta v_{k-1}\, s_k}{\Delta v_{k-1} + \Delta v_k}.$$

> **Literature Connection**: Monotone variants such as Fritsch & Carlson (1980) (PCHIP) or Akima (1970) modify the slope estimate d_k to suppress overshoots near sharp inversions (like the tropopause or oceanic thermocline) while preserving C¹ smoothness.

- **Asymptotic Complexity**: O(1) per target level after bracketing (O(N_d) per column).

---

## 6.3 Boundary Extrapolation Regimes

When a target pressure or height falls outside the source column range—most commonly when an isobaric level (e.g., 1000 hPa) lies **underground** beneath elevated terrain—four physical extrapolation policies apply:

1. **Clamped (constant boundary)**: $f(v^*) = f_{\mathrm{bdy}}$ (standard for winds, humidity, and tracers to prevent unphysical runaway values).
2. **Linear extension**: $f(v^*) = f_{\mathrm{bdy}} + s_{\mathrm{bdy}}(v^* - v_{\mathrm{bdy}})$ using the boundary interval secant slope.
3. **Constant Lapse Rate (Γ)**: Used for subterranean temperature reduction under hydrostatic equilibrium. Given a prescribed lapse rate $\Gamma = -\frac{\partial T}{\partial z}$ (conventionally the ICAO Standard Atmosphere value $\Gamma = 6.5 \times 10^{-3}\text{ K\,m}^{-1}$):
   $$T(z^*) = T_0 - \Gamma (z^* - z_0),$$
   or in pressure coordinates via the hydrostatic/hypsometric relation $d\ln T = \frac{R_d \Gamma}{g}\,d\ln p$:
   $$T(p^*) = T_0 \left(\frac{p^*}{p_0}\right)^{R_d \Gamma / g}.$$
4. **Domain Abort / Masking**: Marks out-of-range target levels as undefined or invalid rather than inventing values.

---

## 6.4 Oceanic Conservative Depth-Layer Overlap

Ocean circulation models discretize depth into vertical layers bounded by interfaces [z_s^top, z_s^bot] (with thickness Δz_s = z_s^bot − z_s^top > 0). When remapping ocean temperature, salinity, or biogeochemical tracers between two vertical z-grids, **column heat and salt conservation** requires exact 1D interval-overlap integration:

$$\bar{f}_d = \sum_{s} w_{d,s}\, f_s, \qquad w_{d,s} = \frac{\max\!\Big(0,\; \min(z^{\mathrm{bot}}_d, z^{\mathrm{bot}}_s) - \max(z^{\mathrm{top}}_d, z^{\mathrm{top}}_s)\Big)}{z^{\mathrm{bot}}_d - z^{\mathrm{top}}_d}.$$

If a destination layer extends below the deepest wet source layer (bathymetry edge), the weights are normalized over the overlapping wet thickness or clamped to the bottom-most wet source layer, preserving the vertical integral $\int f(z)\,dz$ over the water column.

- **Asymptotic Complexity**: Because both source and destination layer edges are sorted by depth, a two-pointer sweep computes all non-zero overlap weights in **O(N_s + N_d)** time per water column.

---

## References & Further Reading

- Lagrange, J.-L. (1795). *Leçons élémentaires sur les mathématiques*.
- Hermite, C. (1878). "Sur la formule d'interpolation de Lagrange." *Journal für die reine und angewandte Mathematik*, 84, 70–79.
- Akima, H. (1970). "A new method of interpolation and smooth curve fitting based on local procedures." *Journal of the ACM*, 17(4), 589–602.
- Fritsch, F. N., & Carlson, R. E. (1980). "Monotone piecewise cubic interpolation." *SIAM Journal on Numerical Analysis*, 17(2), 238–246.
- ICAO (1964). *Manual of the ICAO Standard Atmosphere*, Doc 7488/2.
