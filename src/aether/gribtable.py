"""librmn ``igaxg95`` / ``qgblukig`` gribtable lookup for Lambert ``!`` grids.

``!`` does not pack projection params into ``ig1..ig4`` like N/S ``cigaxg``.
Instead ``ig1`` is a GRIB code looked up in a text ``gribtable`` (optional
``ig2`` = center code, or ``0`` to accept any).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Union

from aether.errors import GridError

_PACKAGE_GRIBTABLE = Path(__file__).resolve().parent / "data" / "gribtable"


@dataclass(frozen=True)
class GribtableEntry:
    """One non-comment ``gribtable`` row (librmn ``qgblukig`` fields)."""

    gribcode: int
    centercode: int
    subcentercode: int
    projcode: int
    gtyout: str
    xlat00: float
    xlon00: float
    dx_km: float
    dy_km: float
    yaxislon: float
    latin1: float
    latin2: float
    ni: int
    nj: int
    xlatninj: float
    xlonninj: float
    gdsinfo: str = ""


def find_gribtable() -> Optional[Path]:
    """Search order matching librmn ``qqqgbld`` + aether package fixture."""
    cwd = Path.cwd() / "gribtable"
    if cwd.is_file():
        return cwd
    cmc = os.environ.get("CMCCONST", "").strip()
    if cmc:
        p = Path(cmc) / "gribtable"
        if p.is_file():
            return p
    armn = os.environ.get("ARMNLIB", "").strip()
    if armn:
        p = Path(armn) / "data" / "gribtable"
        if p.is_file():
            return p
    if _PACKAGE_GRIBTABLE.is_file():
        return _PACKAGE_GRIBTABLE
    return None


def load_gribtable(path: Optional[Union[str, Path]] = None) -> List[GribtableEntry]:
    """Parse a ``gribtable`` file; skip blank and ``#`` comment lines."""
    p = Path(path) if path is not None else find_gribtable()
    if p is None or not p.is_file():
        raise GridError(
            "no gribtable found (./gribtable, $CMCCONST, $ARMNLIB/data, or package)",
            grtyp="!",
        )
    entries: List[GribtableEntry] = []
    with p.open("r", encoding="utf-8", errors="replace") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            # Fortran list-directed read: whitespace / comma separated
            parts = line.replace(",", " ").split()
            if len(parts) < 16:
                raise GridError(
                    f"gribtable {p}:{lineno}: need ≥16 fields, got {len(parts)}",
                    grtyp="!",
                )
            try:
                entries.append(
                    GribtableEntry(
                        gribcode=int(float(parts[0])),
                        centercode=int(float(parts[1])),
                        subcentercode=int(float(parts[2])),
                        projcode=int(float(parts[3])),
                        gtyout=str(parts[4]).strip()[:1],
                        xlat00=float(parts[5]),
                        xlon00=float(parts[6]),
                        dx_km=float(parts[7]),
                        dy_km=float(parts[8]),
                        yaxislon=float(parts[9]),
                        latin1=float(parts[10]),
                        latin2=float(parts[11]),
                        ni=int(float(parts[12])),
                        nj=int(float(parts[13])),
                        xlatninj=float(parts[14]),
                        xlonninj=float(parts[15]),
                        gdsinfo=" ".join(parts[16:]) if len(parts) > 16 else "",
                    )
                )
            except (TypeError, ValueError) as exc:
                raise GridError(
                    f"gribtable {p}:{lineno}: parse error: {exc}",
                    grtyp="!",
                ) from exc
    return entries


@lru_cache(maxsize=4)
def _cached_entries(path_str: str) -> tuple:
    return tuple(load_gribtable(path_str))


def lookup_gribtable(
    ig1: int,
    ig2: int = 0,
    *,
    path: Optional[Union[str, Path]] = None,
) -> GribtableEntry:
    """Match ``ig1`` (and optional ``ig2`` center) like librmn ``qgblukig``."""
    p = Path(path) if path is not None else find_gribtable()
    if p is None:
        raise GridError(
            "no gribtable found (./gribtable, $CMCCONST, $ARMNLIB/data, or package)",
            grtyp="!",
        )
    for entry in _cached_entries(str(p.resolve())):
        if entry.gribcode != int(ig1):
            continue
        if int(ig2) == 0 or int(ig2) == entry.centercode:
            return entry
    raise GridError(
        f"gribtable: GRIB code ig1={ig1} (ig2={ig2}) not found in {p}",
        grtyp="!",
    )


def decode_lambert_ig_params(
    ig1: int,
    ig2: int = 0,
    *,
    path: Optional[Union[str, Path]] = None,
) -> Dict[str, float]:
    """Map gribtable row → BangHandler kwargs (``ez_llflamb`` for ``gtyout=='H'``)."""
    entry = lookup_gribtable(ig1, ig2, path=path)
    if entry.gtyout != "H":
        raise GridError(
            f"gribtable ig1={ig1}: unsupported gtyout={entry.gtyout!r} (need 'H')",
            grtyp="!",
        )
    xlat11 = float(entry.xlat00)
    xlon11 = float(entry.xlon00)
    xlatninj = float(entry.xlatninj)
    return {
        "latin1": float(entry.latin1),
        "latin2": float(entry.latin2),
        "yaxislon": float(entry.yaxislon),
        "yaxislat": 0.5 * (xlat11 + xlatninj),
        "xlat11": xlat11,
        "xlon11": xlon11,
        "dx_km": float(entry.dx_km),
        "dy_km": float(entry.dy_km),
        "xlatninj": xlatninj,
        "xlonninj": float(entry.xlonninj),
        "table_ni": float(entry.ni),
        "table_nj": float(entry.nj),
    }


def clear_gribtable_cache() -> None:
    """Drop cached table parses (tests that swap fixture paths)."""
    _cached_entries.cache_clear()
