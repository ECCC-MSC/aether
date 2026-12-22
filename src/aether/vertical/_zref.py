"""Georef ZRefInterp-shaped facade over M3–M4 vertical kernels (M5).

Level-type constants match ``ZRef.h``. Option strings match
``ZRefInterp_SetOption`` (INTERP_DEGREE / EXTRAP_DEGREE). Pressure
(``LVL_PRES``) is the supported workhorse: levels are **mb**, cubes are
``ln(p_mb)`` — same as georef ``ZRef_KCube2Pressure(..., Log=TRUE)`` for
``LVL_PRES``, and aether vcode 2001 via ``levels_visint_lnp_mb``.

Hybrid / sigma / height cube paths are not implemented here; use
``VerticalInterpolator`` + vcodes for those.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple, Union

import numpy as np

from aether.errors import MethodError
from aether.vertical._api import find_pos, interp

# ZRef.h level types
LVL_NIL = -1
LVL_MASL = 0
LVL_SIGMA = 1
LVL_PRES = 2
LVL_UNDEF = 3
LVL_MAGL = 4
LVL_HYBRID = 5
LVL_THETA = 6
LVL_MBSL = 7
LVL_GALCHEN = 8

_LVL_NAMES: Dict[int, str] = {
    LVL_MASL: "MASL",
    LVL_SIGMA: "SIGMA",
    LVL_PRES: "PRES",
    LVL_UNDEF: "UNDEF",
    LVL_MAGL: "MAGL",
    LVL_HYBRID: "HYBRID",
    LVL_THETA: "THETA",
    LVL_MBSL: "MBSL",
    LVL_GALCHEN: "GALCHEN",
}

# ZRefInterp_SetOption INTERP_DEGREE → VerticalInterpolator interptype
_INTERP_MAP = {
    "NEAREST": "nearestneighbour",
    "LINEAR": "linear",
    "CUBIC": "cubiclagrange",
    "CUBICWITHDERIVS": "cubicwithderivs",
}

# ZRefInterp_SetOption EXTRAP_DEGREE (georef subset only)
_EXTRAP_MAP = {
    "CLAMPED": "clamped",
    "LAPSERATE": "lapserate",
}

_REJECT_EXTRAP = frozenset(
    {"FIXED", "ABORT", "SURFACE", "SURFACEWIND", "VALUE", "UNDEF"}
)


def _norm_opt_key(s: str) -> str:
    return str(s).strip().upper().replace("-", "_")


def _norm_opt_val(s: str) -> str:
    return str(s).strip().upper().replace("-", "").replace("_", "")


def map_interp_degree(value: str) -> str:
    """Map georef INTERP_DEGREE string → aether interptype."""
    key = _norm_opt_val(value)
    # CUBIC before CUBICWITHDERIVS substring issues: check WITHDERIVS first
    if key.startswith("CUBICWITHDERIV"):
        return _INTERP_MAP["CUBICWITHDERIVS"]
    if key in _INTERP_MAP:
        return _INTERP_MAP[key]
    raise MethodError(f"unknown INTERP_DEGREE {value!r}", method=value)


def map_extrap_degree(value: str) -> str:
    """Map georef EXTRAP_DEGREE string → aether extraptype (CLAMPED/LAPSERATE)."""
    key = _norm_opt_val(value)
    if key in _REJECT_EXTRAP or key in {"FIXED", "ABORT"}:
        raise MethodError(
            "ZRef facade supports only CLAMPED and LAPSERATE "
            f"(got {value!r}; fixed/abort/surface* not in georef ZRefInterp)",
            method=value,
        )
    if key in _EXTRAP_MAP:
        return _EXTRAP_MAP[key]
    raise MethodError(f"unknown EXTRAP_DEGREE {value!r}", method=value)


def _lnp_mb_cube(levels_mb: np.ndarray, n_ij: int) -> np.ndarray:
    """Broadcast ``ln(p_mb)`` to ``(n_ij, n_lev)`` (georef LVL_PRES PCube)."""
    lev = np.ascontiguousarray(np.asarray(levels_mb, dtype=np.float64).reshape(-1))
    if lev.size < 1:
        raise ValueError("levels must be non-empty")
    if np.any(lev <= 0.0):
        raise ValueError("LVL_PRES levels must be > 0 mb")
    row = np.log(lev)
    return np.ascontiguousarray(np.broadcast_to(row, (n_ij, lev.size)).copy())


class ZRefInterpolator:
    """Thin ZRefInterp analogue: set options → define grids → remap state."""

    def __init__(self) -> None:
        self._interptype = "linear"
        self._extraptype = "clamped"
        self._v_src: Optional[np.ndarray] = None
        self._v_dst: Optional[np.ndarray] = None
        self._posn: Optional[np.ndarray] = None
        self._n_ij = 0
        self._src_type: Optional[int] = None
        self._dst_type: Optional[int] = None

    def set_option(self, option: str, value: str) -> None:
        """``INTERP_DEGREE`` / ``EXTRAP_DEGREE`` (georef string API)."""
        opt = _norm_opt_key(option).replace("_", "")
        # accept INTERP_DEGREE / INTERPDEGREE
        if opt in {"INTERPDEGREE", "INTERP_DEGREE"}:
            self._interptype = map_interp_degree(value)
            return
        if opt in {"EXTRAPDEGREE", "EXTRAP_DEGREE"}:
            self._extraptype = map_extrap_degree(value)
            return
        if opt == "VERBOSE":
            return  # no-op for aether
        raise MethodError(
            "set_option supports INTERP_DEGREE and EXTRAP_DEGREE",
            method=option,
        )

    def define(
        self,
        *,
        dst_type: int,
        dst_levels: np.ndarray,
        src_type: int,
        src_levels: np.ndarray,
        ni: int,
        nj: int,
    ) -> None:
        """Build lnP cubes and FindPos — georef ``ZRefInterp_Define``.

        Only ``LVL_PRES`` is supported in M5 (levels in mb). lnP is stored as a
        single column and broadcast on ``interp`` (horizontally uniform).
        """
        ni_i, nj_i = int(ni), int(nj)
        if ni_i < 1 or nj_i < 1:
            raise ValueError("ni and nj must be >= 1")
        n_ij = ni_i * nj_i
        if int(src_type) != LVL_PRES or int(dst_type) != LVL_PRES:
            src_n = _LVL_NAMES.get(int(src_type), str(src_type))
            dst_n = _LVL_NAMES.get(int(dst_type), str(dst_type))
            raise MethodError(
                f"ZRefInterpolator.define supports LVL_PRES only "
                f"(got src={src_n}, dst={dst_n}); use VerticalInterpolator for vcodes",
                method=f"{src_type}->{dst_type}",
            )
        self._src_type = LVL_PRES
        self._dst_type = LVL_PRES
        self._n_ij = n_ij
        # LVL_PRES lnP is horizontally uniform — FindPos once (Mojo find_pos
        # currently SEGV on large n_ij; full-cube broadcast is wasteful anyway).
        self._v_src = _lnp_mb_cube(src_levels, 1)
        self._v_dst = _lnp_mb_cube(dst_levels, 1)
        if (
            self._v_src.shape[1] == self._v_dst.shape[1]
            and np.allclose(self._v_src[0], self._v_dst[0], rtol=0.0, atol=0.0)
        ):
            self._posn = None
        else:
            self._posn = find_pos(self._v_src, self._v_dst)

    def interp(
        self,
        state_in: np.ndarray,
        *,
        state_deriv_in: Optional[np.ndarray] = None,
        extrap_guide_down: float = 0.0,
        extrap_guide_up: float = 0.0,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Remap ``state_in`` with shape ``(n_ij, n_src)`` (C-order)."""
        if self._v_src is None or self._v_dst is None:
            raise MethodError("define required before interp", method="interp")
        state = np.ascontiguousarray(np.asarray(state_in, dtype=np.float64))
        if state.ndim == 1:
            state = state.reshape(1, -1)
        if state.shape[0] != self._n_ij:
            raise ValueError(
                f"state_in n_ij {state.shape[0]} != define n_ij {self._n_ij}"
            )
        if state.shape[1] != self._v_src.shape[1]:
            raise ValueError(
                f"state_in n_lev {state.shape[1]} != src n_lev {self._v_src.shape[1]}"
            )

        if self._posn is None and np.allclose(
            self._v_src[0], self._v_dst[0], rtol=0.0, atol=0.0
        ):
            out = state.copy()
            if self._interptype == "cubicwithderivs":
                if state_deriv_in is None:
                    raise MethodError(
                        "CUBICWITHDERIVS requires state_deriv_in",
                        method=self._interptype,
                    )
                deriv = np.ascontiguousarray(
                    np.asarray(state_deriv_in, dtype=np.float64)
                )
                if deriv.ndim == 1:
                    deriv = deriv.reshape(1, -1)
                return out, deriv.copy()
            return out

        n_ij = int(state.shape[0])
        n_src = int(self._v_src.shape[1])
        n_dst = int(self._v_dst.shape[1])

        # Fast path: column-uniform lnP + linear + clamped → shared-profile Mojo
        # kernel (no (n_ij, n_src) level broadcast; only touches ``state``).
        if (
            self._posn is not None
            and self._interptype == "linear"
            and self._extraptype == "clamped"
            and n_ij > 1
        ):
            from aether import _mojo

            if _mojo.available():
                try:
                    return _mojo.interp_linear_uniform(
                        self._v_src[0],
                        state,
                        self._v_dst[0],
                        self._posn[0],
                    )
                except Exception:
                    pass

        # General path — pre-broadcast in NumPy (Mojo ``_vert_broadcast_rows``
        # expands a 1-row profile in-kernel; do it here for all methods).
        v_src = np.ascontiguousarray(np.broadcast_to(self._v_src, (n_ij, n_src)))
        v_dst = np.ascontiguousarray(np.broadcast_to(self._v_dst, (n_ij, n_dst)))
        posn = None
        if self._posn is not None:
            posn = np.ascontiguousarray(np.broadcast_to(self._posn, (n_ij, n_dst)))
        return interp(
            v_src,
            state,
            v_dst,
            posn=posn,
            method=self._interptype,
            state_deriv_src=state_deriv_in,
            extrap=self._extraptype,
            extrap_guide_down=extrap_guide_down,
            extrap_guide_up=extrap_guide_up,
        )
