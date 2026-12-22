"""NEMO/CICE-style ocean boundary topology (d.cstintrp folds / E–W halos / nbdyf).

Index math mirrors ``apply_periodic_condition_search`` (1-based Fortran) then
converts to aether's 0-based ``(i, j)`` with ``i`` along ``nx`` and ``j`` along ``ny``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from aether.errors import AetherError


@dataclass(frozen=True)
class OceanBdy:
    """Per-grid ocean boundary topology."""

    nbdy: str = ""  # "", "T", "F" (N deferred)
    webdy: bool = False
    nrepeat: int = 0
    werepeat: int = 0  # 0=CICE, 1=GEM, 2=NEMO

    @property
    def active(self) -> bool:
        return bool(self.webdy) or str(self.nbdy).strip().upper() in {"T", "F", "N"}

    @classmethod
    def from_attrs(cls, attrs: Optional[Dict[str, Any]]) -> "OceanBdy":
        if not attrs:
            return cls()
        nbdy = str(attrs.get("nbdy", "") or "").strip().upper()
        if nbdy not in {"", "T", "F", "N"}:
            raise AetherError(f"unknown nbdy={nbdy!r}; expected '', 'T', 'F', or 'N'")
        werepeat = int(attrs.get("werepeat", 0) or 0)
        if werepeat not in {0, 1, 2}:
            raise AetherError(f"werepeat must be 0, 1, or 2; got {werepeat}")
        return cls(
            nbdy=nbdy,
            webdy=bool(attrs.get("webdy", False)),
            nrepeat=max(0, int(attrs.get("nrepeat", 0) or 0)),
            werepeat=werepeat,
        )

    def to_attrs(self) -> Dict[str, Any]:
        return {
            "nbdy": self.nbdy,
            "webdy": self.webdy,
            "nrepeat": int(self.nrepeat),
            "werepeat": int(self.werepeat),
        }


def _ew_bounds(nx: int, werepeat: int) -> Tuple[int, int]:
    """1-based ``(ipl, ipr)`` from cstintrp ``set_grid``."""
    if werepeat == 0:
        return 1, nx
    if werepeat == 1:
        return 1, nx - 1
    return 2, nx - 1  # NEMO/ORCA


def ocean_neighbor(
    i: int,
    j: int,
    di: int,
    dj: int,
    nx: int,
    ny: int,
    bdy: Optional[OceanBdy] = None,
    *,
    extend: bool = False,
) -> Tuple[int, int]:
    """Map ``(i,j) + (di,dj)`` with E–W wrap / T/F fold (0-based in/out).

    Always returns an in-domain index (clamp when topology inactive), matching
    cstintrp ``apply_periodic_condition_search``.
    """
    if nx < 1 or ny < 1:
        raise AetherError("ocean_neighbor requires positive nx, ny", shape=(ny, nx))
    b = bdy or OceanBdy()
    # Work in 1-based Fortran indices
    ilast = int(i) + 1
    jlast = int(j) + 1
    inext = ilast + int(di)
    jnext = jlast + int(dj)
    ipl, ipr = _ew_bounds(nx, b.werepeat)
    jpe = ny - int(b.nrepeat)
    nbdy = b.nbdy

    if b.webdy:
        if inext < ipl:
            stri = int(di) - ipl + ilast + 1
            inext = ipr + stri
        if inext > ipr:
            stri = (int(di) + ilast - 1) % ipr
            inext = ipl + stri
    else:
        if inext >= nx:
            inext = nx if extend else nx - 1
        if inext < 1:
            inext = 1

    if nbdy == "T":
        if jnext > jpe:
            strj = int(dj) - jpe + jlast
            jnext = jpe - strj
            inext = nx - inext + 2
    elif nbdy == "F":
        if jnext > jpe:
            strj = int(dj) - jpe + jlast - 1
            jnext = jpe - strj
            inext = nx - inext + 1
    elif nbdy == "N":
        if jnext > jpe:
            strj = int(dj) - jpe + jlast - 1
            jnext = jpe - strj
            di2 = (ipr - ipl + 1) // 2
            inext2 = inext + di2
            if inext2 > ipr:
                stri = di2 - ipr + inext - 1
                inext = ipl + stri
            else:
                inext = inext2
    else:
        if jnext >= ny:
            jnext = ny if extend else ny - 1

    if jnext < 1:
        jnext = 1

    # Clamp to grid after fold (Fortran can still land out of [1,nx] in edge cases)
    inext = min(max(inext, 1), nx)
    jnext = min(max(jnext, 1), ny)
    return inext - 1, jnext - 1


def apply_nbdyf_rim(field: np.ndarray, nbdyf: int) -> np.ndarray:
    """Copy inward rim on all four edges (cstintrp ``nbdyf`` loop).

    ``field`` shape ``(..., ny, nx)``. ``nbdyf<=0`` returns ``field`` unchanged.
    """
    n = max(0, int(nbdyf))
    if n == 0:
        return field
    out = np.array(field, dtype=np.float64, copy=True)
    if out.ndim < 2:
        raise AetherError("apply_nbdyf_rim expects trailing (ny, nx)", shape=out.shape)
    ny, nx = out.shape[-2:]
    if n >= min(nx, ny):
        raise AetherError(
            f"nbdyf={n} too large for dest shape {(ny, nx)}",
            shape=(ny, nx),
        )
    # Work on last two dims
    flat = out.reshape((-1, ny, nx))
    for s in range(flat.shape[0]):
        slab = flat[s]
        for k in range(n, 0, -1):
            # West / east (i)
            slab[:, k - 1] = slab[:, k]
            slab[:, nx - k] = slab[:, nx - k - 1]
            # South / north (j)
            slab[k - 1, :] = slab[k, :]
            slab[ny - k, :] = slab[ny - k - 1, :]
    return flat.reshape(out.shape)


def merge_bdy_kwargs(
    attrs: Dict[str, Any],
    *,
    snbdy: Optional[str] = None,
    sebdy: Optional[bool] = None,
    snrep: Optional[int] = None,
    serep: Optional[int] = None,
) -> Dict[str, Any]:
    """Merge source-side Regridder kwargs into grid attrs (cstintrp auto-reps).

    Inactive defaults (``snbdy=""``, ``sebdy=False``, zero reps) leave existing
    attrs unchanged. Non-default kwargs win. Setting fold ``T``/``F`` with
    ``snrep`` unset/0 forces ``nrepeat=1``; ``sebdy=True`` with ``serep`` unset/0
    forces ``werepeat=2``.
    """
    out = dict(attrs)
    cur = OceanBdy.from_attrs(out)

    nbdy = cur.nbdy
    webdy = cur.webdy
    nrepeat = cur.nrepeat
    werepeat = cur.werepeat

    fold_set = snbdy is not None and str(snbdy).strip().upper() in {"T", "F", "N"}
    if fold_set:
        nbdy = str(snbdy).strip().upper()
    ew_set = sebdy is True
    if ew_set:
        webdy = True

    if snrep is not None and int(snrep) > 0:
        nrepeat = int(snrep)
    elif fold_set:
        nrepeat = 1

    if serep is not None and int(serep) > 0:
        werepeat = int(serep)
    elif ew_set:
        werepeat = 2

    bdy = OceanBdy(nbdy=nbdy, webdy=webdy, nrepeat=nrepeat, werepeat=werepeat)
    out.update(bdy.to_attrs())
    return out


def merge_dest_bdy_kwargs(
    attrs: Dict[str, Any],
    *,
    dnbdy: Optional[str] = None,
    debdy: Optional[bool] = None,
    dnrep: Optional[int] = None,
    derep: Optional[int] = None,
) -> Dict[str, Any]:
    """Dest-side alias of :func:`merge_bdy_kwargs`."""
    return merge_bdy_kwargs(
        attrs,
        snbdy=dnbdy,
        sebdy=debdy,
        snrep=dnrep,
        serep=derep,
    )
