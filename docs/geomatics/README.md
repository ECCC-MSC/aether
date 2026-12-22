# Computational Geomatics for Atmospheric & Oceanic Fields

*A Mathematical Reference for Spherical Grids, Remapping, Vertical Coordinates, and Synoptic Geometry*

---

## Preface

Modern numerical weather prediction, climate modeling, and oceanography rest upon a century of applied differential geometry, classical cartography, approximation theory, and numerical analysis. Yet in operational practice, these mathematical formulations are often scattered across decades of technical manuals, meteorological standards, and archival papers.

This monograph gathers the complete mathematical canon underlying the geophysical algorithms formalized in **`aether-spec`** and realized in **`aether`**. It is written strictly as a work of **geomatics and numerical analysis**—free of software interfaces, data structures, or implementation syntax. Every equation, constant, boundary convention, and tie-breaking rule presented here corresponds directly to the verified mathematical contracts of the Canadian Meteorological Centre (CMC/RPN), the European Centre for Medium-Range Weather Forecasts (ECMWF), the Nucleus for European Modelling of the Ocean (NEMO), and the World Meteorological Organization (WMO).

Each chapter includes:
- **First-principles derivations** and exact operational constants,
- **Geometric diagrams** illustrating the underlying manifolds, stencils, and coordinate surfaces,
- **Asymptotic complexity** (Big-O) of each mathematical operator, and
- **Historical notes and literature attributions** connecting operational meteorological conventions to the wider mathematical literature.

---

## Architecture of the Monograph

```mermaid
flowchart TB
    P["Preface & Notation<br/>Constants, Conventions &amp; Symbols"]
    C1["Ch. 1 · Reference Sphere &amp; Geodesics<br/>Three Radii, Arc Length, Longitude Topology"]
    C2["Ch. 2 · Map Projections &amp; Grids<br/>Lat–Lon, Gaussian, Polar Stereo, Lambert, Rotated, Yin–Yang"]
    C3["Ch. 3 · Horizontal Remapping<br/>Nearest, Bilinear, Bicubic, k-d Tree, Conservative Overlap"]
    C4["Ch. 4 · Vector Fields &amp; Wind Rotation<br/>Tangent Planes, Meridian Convergence, WMO Barbs"]
    C5["Ch. 5 · Vertical Coordinates<br/>Sigma, Eta, Isobaric, Hybrid, SLEVE, Gal-Chen"]
    C6["Ch. 6 · Vertical Column Interpolation<br/>Linear, Lagrange, Hermite, Lapse Rate, Depth Overlap"]
    C7["Ch. 7 · Ocean Topology &amp; Coastal Spreading<br/>Tripolar Folds, Wet Masks, Aggregation, Mixed Remap"]
    C8["Ch. 8 · Filtering &amp; Synoptic Geometry<br/>Separable Stencils, Spherical Kernels, Extrema, Isolines"]

    P --> C1
    C1 --> C2
    C2 --> C3
    C2 --> C4
    C1 --> C5
    C5 --> C6
    C2 --> C7
    C3 --> C7
    C1 --> C8
    C2 --> C8
```

---

## Table of Contents

| Chapter | Title | Core Mathematical Subject |
|---|---|---|
| **1** | [The Reference Sphere, Radii, and Geodesic Distance](01-reference-sphere.md) | Spherical Earth constants, Law of Cosines vs. Haversine, branch cuts, periodicity |
| **2** | [Map Projections & Spherical Grid Systems](02-projections-and-grids.md) | Regular & Gaussian meshes, Polar Stereographic, Lambert Conic, SO(3) Rotated Pole, Yin–Yang |
| **3** | [Horizontal Interpolation & Conservative Remapping](03-horizontal-remapping.md) | Tensor stencils, nint rounding, S² k-d trees, Girard area overlap, sparse operators |
| **4** | [Vector Fields & Spherical Wind Rotation](04-vector-fields.md) | Tangent spaces T_p S², meridian convergence, meteorological azimuth, WMO wind barbs |
| **5** | [Atmospheric & Oceanic Vertical Coordinate Systems](05-vertical-coordinates.md) | σ, η, isobaric, hybrid pressure, two-scale SLEVE, Gal-Chen height, hydrostatic sensitivity |
| **6** | [One-Dimensional Column Interpolation & Extrapolation](06-vertical-interpolation.md) | Monotonic bracketing, Lagrange & C¹ Hermite cubics, lapse-rate extrapolation, depth overlap |
| **7** | [Ocean Grids, Masks, Tripolar Folds & Coastal Spreading](07-ocean-and-coastal.md) | Tripolar Arctic folds (T/F pivots), wet-fraction thresholds, Chebyshev aggregation, coastal rings |
| **8** | [Spatial Filtering, Spherical Averaging & Synoptic Geometry](08-filtering-and-diagnostics.md) | Separable digital stencils, spherical-cap Gaussian kernels, strict 8-neighbor extrema, isolines |

---

## Unified Mathematical Notation

| Symbol | Meaning | Units / Domain |
|---|---|---|
| λ, φ | Geographic longitude and latitude | radians or degrees; φ ∈ [−π/2, π/2] |
| S² | Unit 2-sphere embedded in ℝ³ | $\{(X,Y,Z) : X^2+Y^2+Z^2 = 1\}$ |
| R | Mean spherical Earth radius ($R_{\mathrm{PS}}, R_{\mathrm{DIST}}, R_{\mathrm{GEO}}$) | m |
| Δσ | Central geodesic angle between two points on S² | rad |
| x, y | Continuous grid-index coordinates | dimensionless |
| Nₓ, N_y | Grid dimensions along zonal and meridional axes | ℤ⁺ |
| Ω_s, Ω_d | Source and destination spherical grid cells | subsets of S² |
| $A(\Omega)$ | Spherical surface area of region $\Omega$ | sr or m² |
| W | Sparse linear remapping operator ($\mathbf{y} = \mathbf{W}\mathbf{x}$) | $\mathbb{R}^{N_d \times N_s}$ |
| $\mathbf{u} = (u, v)$ | Horizontal velocity vector (zonal, meridional) | m s⁻¹ or kt |
| θ | Meridian convergence / basis rotation angle | rad or degrees |
| p, p₀, p_ref | Atmospheric pressure, surface pressure, reference pressure | Pa |
| z, z_s, z_s,ls | Geometric height, surface orography, large-scale orography | m |
| Γ | Vertical temperature lapse rate ($\partial T / \partial z$) | K m⁻¹ |
| $\operatorname{nint}(x)$ | Nearest integer, half-away-from-zero | ℤ |
| O(·) | Asymptotic upper bound on arithmetic operations | dimensionless |

---

## Summary of Fundamental Operational Constants

| Quantity | Value | Provenance / Authority |
|---|---|---|
| Polar Stereographic Earth radius R_PS | 6,371,000 m | Classical spherical approximation (RPN / CMC) |
| Polar Stereographic scale factor at 60° ($k_{60}$) | $1.866025$ | Truncated $1 + \sin 60^\circ = 1 + \tfrac{\sqrt{3}}{2} \approx 1.86602540\ldots$ |
| Geodesic distance Earth radius R_DIST | 6,370,997 m | IUGG / historical CMC spherical distance & Lambert conic radius |
| Cartographic spacing Earth radius R_GEO | 6,371,000 m | Non-stereographic cartographic reference radius |
| International nautical mile | 1,852 m (exact) | 1929 International Extraordinary Hydrographic Conference |
| Knot-to-SI speed conversion | $1\text{ kt} = \tfrac{1852}{3600}\text{ m\,s}^{-1}$ (exact) | WMO No. 306 Manual on Codes |
| Standard tropospheric lapse rate Γ | $6.5 \times 10^{-3}\text{ K\,m}^{-1}$ | ICAO Standard Atmosphere (1964) |
