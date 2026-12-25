"""GESPS listing WallTime scrape + reference ops walls for side-by-side benches."""

from __future__ import annotations

import gzip
import re
from pathlib import Path
from typing import Dict, List, Optional, Union

from aether.site_config import get as site_get
from aether.site_config import join as site_join

# Full-job Maestro WallTime (s) from suite 20260812000000 listings
# (IAU + prog + blend + I/O, 1 CPU). Used when live listings are unavailable.
REFERENCE_OPS_WALL_S: dict[str, float] = {
    "wind": 236.0,
    "pressure": 143.0,
    "ice": 92.0,
    "current": 108.0,
    "i_vel": 106.0,
    "w_temp": 166.0,
    "salinity": 164.0,
}

DEFAULT_SUITE_DATE = "20260812000000"
DEFAULT_LISTINGS_ROOTS = (
    Path(str(site_join("ops_suites_root", "gesps_20260317/forecast/listings") or ".cmc-no-site-root")),
)

_WALL_RE = re.compile(r"WallTime=([0-9]+(?:\.[0-9]+)?)\s*s?", re.IGNORECASE)
_JOB_RE = re.compile(
    r"interp_forcings[.+]0[.+]48[.+](?P<kind>wind|pressure|ice|current|i_vel|w_temp|salinity)", re.IGNORECASE
)


def _read_text(path: Path) -> str:
    if path.suffix == ".gz" or path.name.endswith(".gz"):
        with gzip.open(path, "rt", errors="replace") as fh:
            return fh.read()
    return path.read_text(errors="replace")


def _kind_from_name(name: str) -> str | None:
    m = _JOB_RE.search(name.replace("+", "."))
    if not m:
        m = _JOB_RE.search(name)
    if not m:
        return None
    return str(m.group("kind")).lower()


def scrape_ops_wall_times(
    *,
    suite_date: str = DEFAULT_SUITE_DATE,
    listings_dir: Union[str, Path] | None = None,
    kinds: list[str] | None = None,
) -> dict[str, float]:
    """Parse Maestro listing ``WallTime`` for ``interp_forcings+0+48+*``.

    Searches ``listings_dir`` (or default suite listings roots) for files whose
    names mention the suite date and forcing type. Returns ``{kind: seconds}``.
    Missing kinds are omitted (caller may fall back to REFERENCE_OPS_WALL_S).
    """
    want = {k.lower() for k in (kinds or list(REFERENCE_OPS_WALL_S))}
    roots: list[Path] = []
    if listings_dir is not None:
        roots.append(Path(listings_dir))
    else:
        roots.extend(DEFAULT_LISTINGS_ROOTS)

    found: dict[str, float] = {}
    date_token = str(suite_date).strip()
    for root in roots:
        if not root.is_dir():
            continue
        # Prefer date-scoped subdirs; also walk shallow.
        candidates: list[Path] = []
        for sub in (root / "latest", root / "compute-cluster", root / "compute-cluster", root):
            if not sub.is_dir():
                continue
            try:
                for p in sub.rglob("*"):
                    if not p.is_file():
                        continue
                    name = p.name
                    if date_token and date_token not in name and date_token not in str(p):
                        # Allow undated names if path contains date dir
                        if date_token not in str(p.parent):
                            continue
                    kind = _kind_from_name(name) or _kind_from_name(str(p))
                    if kind is None or kind not in want:
                        continue
                    candidates.append(p)
            except OSError:
                continue
        for p in candidates:
            kind = _kind_from_name(p.name) or _kind_from_name(str(p))
            if kind is None or kind in found:
                continue
            try:
                text = _read_text(p)
            except OSError:
                continue
            # Prefer JOB_ENDED line
            wall = None
            for line in text.splitlines():
                if "JOB_ENDED" in line or "WallTime=" in line:
                    m = _WALL_RE.search(line)
                    if m:
                        wall = float(m.group(1))
                        if "JOB_ENDED" in line:
                            break
            if wall is None:
                m = _WALL_RE.search(text)
                if m:
                    wall = float(m.group(1))
            if wall is not None:
                found[kind] = wall
    return found


def ops_wall_for(
    kind: str,
    *,
    scraped: dict[str, float] | None = None,
    use_reference: bool = True,
) -> float | None:
    """Scraped WallTime, else reference table, else None."""
    k = str(kind).lower()
    if scraped and k in scraped:
        return float(scraped[k])
    if use_reference and k in REFERENCE_OPS_WALL_S:
        return float(REFERENCE_OPS_WALL_S[k])
    return None
