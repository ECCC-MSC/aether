"""ezinterpv-style Videfset / Visetopt / Visint facade (M4–M6).

Pressure-coordinate lnP cubes via Videfset. Surface / surfacewind (M6) need
height cubes + z0/ilmo/hbound (/lat) via ``videfset_surface``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import numpy as np

from aether.errors import MethodError
from aether.vertical._levels import _HEIGHT_VCODES, _PRESSURE_VCODES
from aether.vertical._numpy import normalize_extrap_mode

_INTERP_OPTS = frozenset(
    {
        "nearestneighbour",
        "linear",
        "cubiclagrange",
        "cubicwithderivs",
    }
)
_SURFACE_EXTRAP = frozenset({"surface", "surfacewind"})


def _as_f64_1d(arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if arr is None:
        return None
    return np.ascontiguousarray(np.asarray(arr, dtype=np.float64).reshape(-1))


def _as_i64_1d(arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if arr is None:
        return None
    return np.ascontiguousarray(np.asarray(arr, dtype=np.int64).reshape(-1))


def _arrays_equal(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    if a.shape != b.shape:
        return False
    return bool(np.array_equal(a, b))


@dataclass(frozen=True)
class VerticalGrid:
    """Viqkdef analogue: vcode + A/B[/C] tables for field levels."""

    vcode: int
    a: np.ndarray
    b: Optional[np.ndarray] = None
    c: Optional[np.ndarray] = None
    pref: Optional[float] = None
    ip1: Optional[np.ndarray] = None
    hyb: Optional[np.ndarray] = None
    kind: Optional[np.ndarray] = None

    @classmethod
    def from_ab(
        cls,
        vcode: int,
        a: np.ndarray,
        b: Optional[np.ndarray] = None,
        *,
        pref: Optional[float] = None,
        ip1: Optional[np.ndarray] = None,
        hyb: Optional[np.ndarray] = None,
        kind: Optional[np.ndarray] = None,
    ) -> "VerticalGrid":
        return cls(
            vcode=int(vcode),
            a=_as_f64_1d(a),  # type: ignore[arg-type]
            b=_as_f64_1d(b),
            pref=pref,
            ip1=_as_i64_1d(ip1),
            hyb=_as_f64_1d(hyb),
            kind=_as_i64_1d(kind),
        )

    @classmethod
    def from_abc(
        cls,
        vcode: int,
        a: np.ndarray,
        b: np.ndarray,
        c: np.ndarray,
        *,
        pref: Optional[float] = None,
        ip1: Optional[np.ndarray] = None,
        hyb: Optional[np.ndarray] = None,
        kind: Optional[np.ndarray] = None,
    ) -> "VerticalGrid":
        return cls(
            vcode=int(vcode),
            a=_as_f64_1d(a),  # type: ignore[arg-type]
            b=_as_f64_1d(b),
            c=_as_f64_1d(c),
            pref=pref,
            ip1=_as_i64_1d(ip1),
            hyb=_as_f64_1d(hyb),
            kind=_as_i64_1d(kind),
        )

    def same_levels_as(self, other: "VerticalGrid") -> bool:
        return (
            self.vcode == other.vcode
            and _arrays_equal(self.a, other.a)
            and _arrays_equal(self.b, other.b)
            and _arrays_equal(self.c, other.c)
            and (
                self.pref == other.pref
                or (
                    self.pref is not None
                    and other.pref is not None
                    and abs(float(self.pref) - float(other.pref)) < 1e-15
                )
            )
            and _arrays_equal(self.ip1, other.ip1)
        )


class VerticalInterpolator:
    """Stateful Videfset / Visetopt / Visint session."""

    def __init__(self) -> None:
        self._interptype = "linear"
        self._extraptype = "clamped"
        self._src: Optional[VerticalGrid] = None
        self._dst: Optional[VerticalGrid] = None
        self._v_src: Optional[np.ndarray] = None
        self._v_dst: Optional[np.ndarray] = None
        self._posn: Optional[np.ndarray] = None
        self._identical = False
        self._z_src: Optional[np.ndarray] = None
        self._z_dst: Optional[np.ndarray] = None
        self._z0: Optional[np.ndarray] = None
        self._ilmo: Optional[np.ndarray] = None
        self._hbound: Optional[np.ndarray] = None
        self._lat: Optional[np.ndarray] = None

    def visetopt(self, option: str, value: str) -> None:
        """Set ``interptype`` or ``extraptype`` (ezinterpv case-sensitive keys)."""
        if option != option.lower() or option != str(option).strip():
            raise MethodError(
                "visetopt option must be lowercase (interptype|extraptype)",
                method=option,
            )
        if option == "interptype":
            raw = str(value).strip().lower().replace("-", "").replace("_", "")
            if raw not in _INTERP_OPTS and raw not in {
                "nearest",
                "cubic_with_derivs",
                "cubic_lagrange",
            }:
                from aether.vertical._api import _METHOD_ALIASES

                if _METHOD_ALIASES.get(raw) is None:
                    raise MethodError("unknown interptype", method=value)
            self._interptype = str(value).strip()
            return
        if option == "extraptype":
            normalize_extrap_mode(value)  # validate incl. surface*
            self._extraptype = str(value).strip()
            return
        raise MethodError(
            "visetopt supports only interptype and extraptype",
            method=option,
        )

    def videfset(
        self,
        dst: VerticalGrid,
        src: VerticalGrid,
        p0_mb: np.ndarray,
        p0_ls_mb: Optional[np.ndarray] = None,
    ) -> None:
        """Build lnP cubes and FindPos once (P0 in mb, Visint units)."""
        for g, name in ((src, "src"), (dst, "dst")):
            if int(g.vcode) in _HEIGHT_VCODES:
                raise MethodError(
                    f"videfset is pressure-only; {name} vcode is height",
                    method=str(g.vcode),
                )
            if int(g.vcode) not in _PRESSURE_VCODES:
                raise MethodError(
                    f"unsupported pressure vcode on {name}",
                    method=str(g.vcode),
                )
        p0 = np.ascontiguousarray(np.asarray(p0_mb, dtype=np.float64).reshape(-1))
        n_ij = int(p0.size)
        p0ls = None
        if p0_ls_mb is not None:
            p0ls = np.ascontiguousarray(
                np.asarray(p0_ls_mb, dtype=np.float64).reshape(-1)
            )

        def _cube(g: VerticalGrid) -> np.ndarray:
            from aether.vertical._api import levels_visint_lnp_mb

            return levels_visint_lnp_mb(
                g.vcode,
                a=g.a,
                b=g.b,
                c=g.c,
                p0_mb=p0,
                p0_ls_mb=p0ls,
                pref=g.pref,
                in_log=True,
                ip1=g.ip1,
                hyb=g.hyb,
                kind=g.kind,
                n_ij=n_ij,
            )

        self._src = src
        self._dst = dst
        self._v_src = _cube(src)
        self._v_dst = _cube(dst)
        self._identical = src.same_levels_as(dst) and np.allclose(
            self._v_src, self._v_dst, rtol=0.0, atol=0.0
        )
        if self._identical:
            self._posn = None
        else:
            from aether.vertical._api import find_pos

            self._posn = find_pos(self._v_src, self._v_dst)

    def videfset_surface(
        self,
        dst: VerticalGrid,
        src: VerticalGrid,
        p0_mb: np.ndarray,
        *,
        z_src: np.ndarray,
        z_dst: np.ndarray,
        z0: np.ndarray,
        ilmo: np.ndarray,
        hbound: np.ndarray,
        lat: Optional[np.ndarray] = None,
        p0_ls_mb: Optional[np.ndarray] = None,
    ) -> None:
        """Videfset plus surface-layer height / SL fields (M6)."""
        self.videfset(dst, src, p0_mb, p0_ls_mb=p0_ls_mb)
        assert self._v_src is not None
        n_ij = self._v_src.shape[0]
        self._z_src = np.ascontiguousarray(
            np.asarray(z_src, dtype=np.float64).reshape(n_ij, -1)
        )
        self._z_dst = np.ascontiguousarray(
            np.asarray(z_dst, dtype=np.float64).reshape(n_ij, -1)
        )
        self._z0 = np.ascontiguousarray(np.asarray(z0, dtype=np.float64).reshape(-1))
        self._ilmo = np.ascontiguousarray(np.asarray(ilmo, dtype=np.float64).reshape(-1))
        self._hbound = np.ascontiguousarray(
            np.asarray(hbound, dtype=np.float64).reshape(-1)
        )
        self._lat = (
            None
            if lat is None
            else np.ascontiguousarray(np.asarray(lat, dtype=np.float64).reshape(-1))
        )
        if self._z_src.shape[1] != self._v_src.shape[1]:
            raise ValueError("z_src levels must match src lnP levels")
        if self._z_dst.shape[1] != self._v_dst.shape[1]:  # type: ignore[union-attr]
            raise ValueError("z_dst levels must match dst lnP levels")

    def visint(
        self,
        state_in: np.ndarray,
        *,
        state_deriv_in: Optional[np.ndarray] = None,
        extrap_guide_down: float = 0.0,
        extrap_guide_up: float = 0.0,
        state_y_in: Optional[np.ndarray] = None,
        state_y_deriv_in: Optional[np.ndarray] = None,
    ) -> Union[np.ndarray, Tuple[np.ndarray, ...]]:
        """Remap ``state_in`` ``(n_ij, n_src)`` → destination levels."""
        if self._v_src is None or self._v_dst is None:
            raise MethodError("videfset required before visint", method="visint")

        extrap_n = (
            str(self._extraptype).strip().lower().replace("-", "").replace("_", "")
        )
        if extrap_n in _SURFACE_EXTRAP:
            if (
                self._z_src is None
                or self._z_dst is None
                or self._z0 is None
                or self._ilmo is None
                or self._hbound is None
            ):
                raise MethodError(
                    "surface* requires videfset_surface (z0/ilmo/hbound/z)",
                    method=self._extraptype,
                )
            from aether.vertical._surface_extrap import surface_remap

            return surface_remap(
                self._v_src,
                self._v_dst,
                self._z_src,
                self._z_dst,
                state_in,
                method=self._interptype,
                extrap=self._extraptype,
                z0=self._z0,
                ilmo=self._ilmo,
                hbound=self._hbound,
                lat=self._lat,
                state_deriv_src=state_deriv_in,
                state_y_src=state_y_in,
                state_y_deriv_src=state_y_deriv_in,
                extrap_guide_down=extrap_guide_down,
                extrap_guide_up=extrap_guide_up,
            )

        state = np.ascontiguousarray(np.asarray(state_in, dtype=np.float64))
        if state.ndim == 1:
            state = state.reshape(1, -1)
        if state.shape[0] != self._v_src.shape[0]:
            raise ValueError(
                f"state_in n_ij {state.shape[0]} != videfset n_ij {self._v_src.shape[0]}"
            )
        if state.shape[1] != self._v_src.shape[1]:
            raise ValueError(
                f"state_in n_lev {state.shape[1]} != src n_lev {self._v_src.shape[1]}"
            )

        if self._identical:
            out = state.copy()
            raw = (
                str(self._interptype)
                .strip()
                .lower()
                .replace("-", "")
                .replace("_", "")
            )
            if raw in ("cubicwithderivs",) or "cubicwithderiv" in raw:
                if state_deriv_in is None:
                    raise MethodError(
                        "cubicwithderivs requires state_deriv_in",
                        method=self._interptype,
                    )
                deriv = np.ascontiguousarray(
                    np.asarray(state_deriv_in, dtype=np.float64)
                )
                if deriv.ndim == 1:
                    deriv = deriv.reshape(1, -1)
                return out, deriv.copy()
            return out

        from aether.vertical._api import interp

        return interp(
            self._v_src,
            state,
            self._v_dst,
            posn=self._posn,
            method=self._interptype,
            state_deriv_src=state_deriv_in,
            extrap=self._extraptype,
            extrap_guide_down=extrap_guide_down,
            extrap_guide_up=extrap_guide_up,
        )
