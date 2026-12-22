"""H3: aether remapped field vs ezscint ``gdllsval`` (``-m ezscint``).

Samples nearest/linear on a synth L grid at destination lon/lat points.
"""

from __future__ import annotations

import numpy as np
import pytest

from aether import Regridder, grids
from support.georef_oracle import aether_l_from_params
from support.parity_harness import smooth_field

pytestmark = pytest.mark.ezscint

METHOD_TOL = {
    "nearest": 1e-3,
    "linear": 5e-3,
}

_INTERP_DEGREE = {
    "nearest": "nearest",
    "linear": "linear",
}


@pytest.mark.parametrize("method", list(METHOD_TOL))
def test_ezscint_gdllsval_synth_l(method: str):
    from support.ezscint_oracle import (
        define_synth_l_gdid,
        ezsetopt,
        gdllsval,
        require_ezscint,
    )

    require_ezscint()
    ni, nj = 41, 21
    lat0, lon0, dlat, dlon = 30.0, 220.0, 1.0, 1.0
    src = aether_l_from_params(ni, nj, lat0, lon0, dlat, dlon)
    # Slightly coarsened dest inside footprint
    dst = aether_l_from_params(21, 11, lat0, lon0, 2.0, 2.0)

    field_yx = smooth_field(src.lon, src.lat)
    aether_out = Regridder(src, dst, method=method, extrap="value")(field_yx)

    gdid = define_synth_l_gdid(ni, nj, lat0=lat0, lon0=lon0, dlat=dlat, dlon=dlon)
    ezsetopt("interp_degree", _INTERP_DEGREE[method])
    # Match L encoding lon (cxgaig often 0–360)
    lon_q = np.asarray(dst.lon, dtype=np.float64)
    lon_q = np.where(lon_q < 0.0, lon_q + 360.0, lon_q)
    lat_q = np.asarray(dst.lat, dtype=np.float64)
    zin = np.asfortranarray(field_yx.T.astype(np.float32))
    zout = gdllsval(gdid, zin, lat_q.ravel(), lon_q.ravel()).reshape(dst.shape)

    # Compare aether apply at same dest points via nearest/linear stencil
    both = np.isfinite(aether_out) & np.isfinite(zout)
    both[:1, :] = False
    both[-1:, :] = False
    both[:, :1] = False
    both[:, -1:] = False
    assert int(both.sum()) >= 20, f"too few finite cells: {int(both.sum())}"
    max_abs = float(np.max(np.abs(aether_out[both] - zout[both])))
    assert max_abs <= METHOD_TOL[method], (
        f"method={method} max|Δ|={max_abs:.6g} tol={METHOD_TOL[method]} "
        f"aether[{both.nonzero()[0][0]},{both.nonzero()[1][0]}]="
        f"{aether_out[both][0]:.6g} ez={zout[both][0]:.6g}"
    )


def test_ezscint_nearest_wms_dest_categorical():
    from support.ezscint_oracle import (
        define_synth_l_gdid,
        ezsetopt,
        gdllsval,
        require_ezscint,
    )

    require_ezscint()
    ni, nj = 241, 121
    lat0, lon0, dlat, dlon = 35.0, -110.0, 0.25, 0.25
    src = aether_l_from_params(ni, nj, lat0, lon0, dlat, dlon)
    field = ((np.arange(nj)[:, None] + np.arange(ni)[None, :]) % 2).astype(np.float64)
    field = np.where(field > 0, 25.0, 1.0)

    dst = grids.wms_tile(-100.0, 40.0, -60.0, 60.0, 64, 64, sample="endpoints", row0="north")

    aether_out = np.asarray(
        Regridder(src, dst, method="nearest", extrap="value")(field), dtype=np.float64
    )
    gdid = define_synth_l_gdid(ni, nj, lat0=lat0, lon0=lon0, dlat=dlat, dlon=dlon)
    ezsetopt("interp_degree", "nearest")
    lon_q = np.where(dst.lon < 0.0, dst.lon + 360.0, dst.lon)
    zin = np.asfortranarray(field.T.astype(np.float32))
    zout = gdllsval(gdid, zin, dst.lat.ravel(), lon_q.ravel()).reshape(dst.shape)

    both = np.isfinite(aether_out) & np.isfinite(zout)
    disagree = both & (aether_out != zout)
    pct = 100.0 * float(disagree[both].mean()) if both.any() else 100.0
    assert pct <= 0.5, f"aether vs ezscint nearest categorical disagree {pct:.2f}%"
