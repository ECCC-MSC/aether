"""Shared numeric thresholds for aether (internal; not part of the public API).

Values encode CMC / georef / librmn parity or measured crossover points.
Do not "unify" projection Earth radii — they intentionally differ by oracle.
"""

from __future__ import annotations

import math

# --- angles -----------------------------------------------------------------
DEG2RAD: float = math.pi / 180.0
RAD2DEG: float = 180.0 / math.pi

# --- longitude periodicity --------------------------------------------------
# Axis span (degrees) above which a lon axis is treated as global/periodic.
LON_SPAN_GLOBAL_DEG: float = 350.0
# Tolerance when testing span + dlon ≈ 360° (BaseGridHandler.lon_periodic).
PERIODIC_WRAP_TOL_DEG: float = 1.5

# --- barycentric / mesh search ----------------------------------------------
# georef Bary_Get inside-triangle tolerance (M-TIN and O-grid).
BARY_PREC: float = 1e-5
# Curvilinear KD out-of-mesh cutoff: 99th-percentile edge × this factor.
KD_FAR_PERCENTILE: float = 99.0
KD_FAR_SPACING_FACTOR: float = 1.25
# Equidistant KD donors (unit-sphere chord): pick min flat source index (#39).
KD_TIE_ABS_EPS: float = 1.0e-14
KD_TIE_REL_EPS: float = 1.0e-12
KD_TIE_K: int = 4
# ORCA/tripole nearest-seed count and large-mesh subsample trigger.
O_N_NEAR: int = 8
O_KD_SUBSAMPLE_MIN: int = 100_000

# --- conservative geometry --------------------------------------------------
# Neglect polygon / ring area below this (spherical or planar units).
AREA_EPS: float = 1e-18

# --- land / mask (d.cstintrp) -----------------------------------------------
LANDVAL_NOOP: float = -999.9
LANDVAL_MEAN: float = 999.9
MTRSH_DEFAULT: float = 0.5
NAGGRMAX_DEFAULT: int = 50

# --- build / method gates ---------------------------------------------------
# Below this many destinations NumPy ufuncs beat the Mojo stencil kernel.
MOJO_STENCIL_MIN_DST: int = 65_536
# mixt / mixtbc: bilin donor count threshold (nwgtb=4 → blend when denser).
MIXT_THRESHOLD: int = 5
