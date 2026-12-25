"""CI X-grid (positional) remapping smoke.

CI ``X.fstd`` under libgeoref grids shares the same ``>>``/``^^`` mesh as
``O.fstd`` (ORCA tagged as positional ``X``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from aether import Regridder, grids
from aether.fst_io import grid_from_o_fst, grid_from_x_fst, load_positional_axes_from_fst
from aether.site_config import get as site_get
from aether.site_config import join as site_join

pytestmark = pytest.mark.h0


CI_X = Path(str(site_join("georef_ci_grids", "X.fstd") or ".cmc-no-site-root"))
CI_O = Path(str(site_join("georef_ci_grids", "O.fstd") or ".cmc-no-site-root"))


def _require_ci_x() -> Path:
    if not CI_X.is_file():
        pytest.skip(f"CI X.fstd missing: {CI_X}")
    return CI_X


def test_ci_x_fst_axes_match_o_and_regrid():
    pytest.importorskip("boreal.io")
    path = _require_ci_x()
    lon, lat, ni, nj = load_positional_axes_from_fst(path)
    assert lon.shape == (nj, ni) == (1021, 1442)

    gx = grid_from_x_fst(path)
    assert gx.grtyp == "X"
    assert gx.shape == (nj, ni)

    if CI_O.is_file():
        go = grid_from_o_fst(CI_O)
        assert go.shape == gx.shape
        np.testing.assert_allclose(gx.lon, go.lon, equal_nan=True)
        np.testing.assert_allclose(gx.lat, go.lat, equal_nan=True)

    dst = grids.global_latlon(
        lon_min=-100.0,
        lon_max=20.0,
        lat_min=30.0,
        lat_max=80.0,
        dlon=1.0,
        dlat=1.0,
    )
    field = np.cos(np.deg2rad(gx.lat)) * np.sin(np.deg2rad(gx.lon))
    out = Regridder(gx, dst, method="bilinear", extrap="undef")(field)
    assert out.shape == dst.shape
    assert np.isfinite(out).sum() > 0.5 * out.size
