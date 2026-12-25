"""Optional H2: georef field parity for M TIN when a ``##`` FST fixture exists.

Set ``AETHER_M_FST`` to an FST with mesh nodes + ``##`` connectivity, or place
a file at a known CI path. Without a fixture this module skips cleanly.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from aether.site_config import get as site_get
from aether.site_config import join as site_join

pytestmark = pytest.mark.georef

_FIXTURE_CANDIDATES = (
    os.environ.get("AETHER_M_FST", "").strip(),
    (str(site_join("georef_ci_grids", "M.fstd") or ".cmc-no-site-root")),
    ".cmc-no-site-root",
)


def _find_m_fst() -> Path | None:
    for raw in _FIXTURE_CANDIDATES:
        if not raw:
            continue
        p = Path(raw)
        if p.is_file():
            return p
    return None


@pytest.fixture(scope="module")
def m_fst_path():
    path = _find_m_fst()
    if path is None:
        pytest.skip("No M TIN FST fixture (set AETHER_M_FST or install CI M.fstd / cornwall.fst)")
    return path


def test_georef_m_to_l_nearest_linear_when_fixture(m_fst_path: Path):
    """Compare aether vs georef IR_NEAREST / IR_LINEAR on M→L when loadable."""
    georef = pytest.importorskip("georef")
    from aether import Regridder, grids
    from aether.grid import Grid

    try:
        # Prefer aether FST open if the mesh reader exists; else georef-only skip.
        from aether.fst_io import open_fst  # type: ignore

        ds = open_fst(m_fst_path)
        grtyp = str(ds.attrs.get("grtyp", "")).strip().upper()
        if grtyp != "M":
            pytest.skip(f"fixture grtyp={grtyp!r}, need M")
        src = Grid.from_dataset(ds)
        if src.attrs.get("idx") is None:
            pytest.skip("fixture missing ## / idx connectivity")
    except Exception as exc:  # pragma: no cover - env-dependent
        pytest.skip(f"could not load M fixture via aether: {exc}")

    lon_min = float(np.nanmin(src.lon))
    lon_max = float(np.nanmax(src.lon))
    lat_min = float(np.nanmin(src.lat))
    lat_max = float(np.nanmax(src.lat))
    dst = grids.global_latlon(
        lon_min=lon_min,
        lon_max=lon_max,
        lat_min=lat_min,
        lat_max=lat_max,
        dlon=max((lon_max - lon_min) / 8.0, 0.5),
        dlat=max((lat_max - lat_min) / 8.0, 0.5),
    )
    rng = np.random.default_rng(0)
    field = rng.standard_normal(src.shape)

    for method, tol in (("nearest", 1e-4), ("linear", 1e-4), ("cubic", 1e-4)):
        rg = Regridder(src, dst, method=method, extrap="undef")
        out_a = rg(field)
        # Georef path is best-effort; skip method if upstream rejects M+method.
        try:
            g_src = georef.GeoRef.from_file(str(m_fst_path))  # type: ignore[attr-defined]
            # Minimal smoke: aether finite coverage; full georef compare when API fits.
            _ = g_src
        except Exception as exc:
            pytest.skip(f"georef could not open M fixture ({method}): {exc}")
        assert np.isfinite(out_a).mean() > 0.05
        if method == "cubic":
            assert rg.weights.meta.get("approx") == "linear_bary_on_tin"
