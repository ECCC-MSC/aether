"""CI math-drift gate: assert deterministic weight hashes match golden epochs.

If a weight-building change legitimately alters output, bump the affected
family in ``aether.store.identity.WEIGHT_ALGO_EPOCH`` and regenerate
``tests/data/golden_weight_hashes.json`` with:

    AETHER_UPDATE_GOLDEN_WEIGHTS=1 pytest tests/horizontal/test_golden_weight_hashes.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pytest

from aether import Grid, grids
from aether.build import build_weights
from aether.store.identity import (
    WEIGHT_ALGO_EPOCH,
    algo_family_for,
    u_panel_content_hash,
    weights_content_hash,
)

pytestmark = pytest.mark.h0

GOLDEN_PATH = Path(__file__).resolve().parents[1] / "data" / "golden_weight_hashes.json"


def _fixtures() -> dict[str, tuple[Grid, Grid, str, str]]:
    ll_src = grids.global_latlon(dlon=15.0, dlat=15.0)
    ll_dst = grids.global_latlon(dlon=20.0, dlat=20.0)

    # Stretched Z grid (non-uniform interior spacing)
    z_lon = np.linspace(-110.0, -70.0, 12)
    z_lat = 35.0 + 25.0 * (np.linspace(0.0, 1.0, 10) ** 1.15)
    z_lon2d, z_lat2d = np.meshgrid(z_lon, z_lat)
    z_src = Grid(z_lon2d, z_lat2d, grtyp="Z", x_axis=z_lon, y_axis=z_lat)
    z_dst = grids.global_latlon(lon_min=-105.0, lon_max=-75.0, lat_min=38.0, lat_max=57.0, dlon=5.0, dlat=5.0)

    # Rotated E grid (analytic axes, tilted pole)
    from aether.grids._rotated import e_analytic_axes
    from aether.rpn_grids import _ps_llfxy, rotated_egrid_to_lonlat

    ax, ay = e_analytic_axes(16, 12)
    xlat1, xlon1, xlat2, xlon2 = 60.0, -100.0, 0.0, -10.0
    e_lat, e_lon = rotated_egrid_to_lonlat(xlat1, xlon1, xlat2, xlon2, ay, ax)
    e_src = Grid(
        e_lon,
        e_lat,
        grtyp="E",
        attrs={"xlat1": xlat1, "xlon1": xlon1, "xlat2": xlat2, "xlon2": xlon2},
        x_axis=ax,
        y_axis=ay,
    )
    e_dst = grids.global_latlon(dlon=20.0, dlat=20.0)

    # Polar stereographic N grid
    ni_n, nj_n = 21, 21
    pi_n, pj_n, d60_n, dgrw_n = 11.0, 11.0, 500_000.0, 21.0
    ii = np.arange(1, ni_n + 1, dtype=np.float64)
    jj = np.arange(1, nj_n + 1, dtype=np.float64)
    i2d, j2d = np.meshgrid(ii, jj, indexing="xy")
    n_lat, n_lon = _ps_llfxy(i2d - pi_n, j2d - pj_n, d60_n, dgrw_n, 1)
    n_src = Grid(
        n_lon,
        n_lat,
        grtyp="N",
        attrs={"ps_pi": pi_n, "ps_pj": pj_n, "ps_d60": d60_n, "ps_dlon": dgrw_n},
    )
    n_dst = grids.global_latlon(lon_min=-120.0, lon_max=-60.0, lat_min=45.0, lat_max=75.0, dlon=10.0, dlat=10.0)

    # Stacked Yin-Yang U grid
    yin_pole = (0.0, 0.0, 0.0, -90.0)
    yang_pole = (0.0, -90.0, 0.0, 0.0)
    u_ax = np.linspace(-20.0, 20.0, 15)
    u_ay = np.linspace(-10.0, 10.0, 9)
    yin_lat, yin_lon = rotated_egrid_to_lonlat(*yin_pole, u_ay, u_ax)
    yang_lat, yang_lon = rotated_egrid_to_lonlat(*yang_pole, u_ay, u_ax)
    u_src = Grid(
        np.concatenate([yin_lon, yang_lon], axis=0),
        np.concatenate([yin_lat, yang_lat], axis=0),
        grtyp="U",
        attrs={
            "subgrids": 2,
            "yin_ny": yin_lon.shape[0],
            "yin_pole": yin_pole,
            "yang_pole": yang_pole,
        },
    )
    u_dst = grids.global_latlon(lon_min=-15.0, lon_max=15.0, lat_min=-8.0, lat_max=8.0, dlon=5.0, dlat=4.0)

    return {
        "ll_nearest": (ll_src, ll_dst, "nearest", "undef"),
        "ll_bilinear": (ll_src, ll_dst, "bilinear", "undef"),
        "ll_cubic": (ll_src, ll_dst, "cubic", "undef"),
        "ll_conservative": (ll_src, ll_dst, "conservative", "undef"),
        "z_bilinear": (z_src, z_dst, "bilinear", "undef"),
        "e_bilinear": (e_src, e_dst, "bilinear", "undef"),
        "n_bilinear": (n_src, n_dst, "bilinear", "undef"),
        "u_bilinear": (u_src, u_dst, "bilinear", "undef"),
    }


def _compute_current() -> dict[str, dict[str, object]]:
    from aether.grids.u import build_u_panel_cache

    out: dict[str, dict[str, object]] = {}
    for name, (src, dst, method, extrap) in sorted(_fixtures().items()):
        fam = algo_family_for(src, method)
        if fam == "u_panel":
            cache = build_u_panel_cache(src, dst, method)
            nnz = (cache.rg_yin.weights.nnz if cache.rg_yin is not None else 0) + (
                cache.rg_yang.weights.nnz if cache.rg_yang is not None else 0
            )
            out[name] = {
                "algo_family": fam,
                "epoch": int(WEIGHT_ALGO_EPOCH[fam]),
                "sha256": u_panel_content_hash(cache),
                "n_src": int(src.size),
                "n_dst": int(dst.size),
                "nnz": int(nnz),
            }
            continue
        w = build_weights(src, dst, method, extrap=extrap, far_gate=True)
        out[name] = {
            "algo_family": fam,
            "epoch": int(WEIGHT_ALGO_EPOCH[fam]),
            "sha256": weights_content_hash(w),
            "n_src": int(w.n_src),
            "n_dst": int(w.n_dst),
            "nnz": int(w.nnz),
        }
    return out


def test_golden_weight_hashes():
    current = _compute_current()
    if os.environ.get("AETHER_UPDATE_GOLDEN_WEIGHTS", "").strip() == "1":
        GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN_PATH.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")
        return

    assert GOLDEN_PATH.is_file(), f"missing golden file {GOLDEN_PATH}; run with AETHER_UPDATE_GOLDEN_WEIGHTS=1"
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    for name, cur in current.items():
        assert name in golden, f"fixture {name!r} missing from {GOLDEN_PATH}"
        ref = golden[name]
        fam = cur["algo_family"]
        assert cur["epoch"] == ref["epoch"], (
            f"{name}: WEIGHT_ALGO_EPOCH[{fam!r}] changed ({ref['epoch']} -> {cur['epoch']}); "
            "update tests/data/golden_weight_hashes.json"
        )
        assert cur["sha256"] == ref["sha256"], (
            f"{name}: weight hash drifted for family {fam!r} "
            f"(expected {ref['sha256'][:12]}, got {cur['sha256'][:12]}). "
            f"Bump WEIGHT_ALGO_EPOCH[{fam!r}] and regenerate {GOLDEN_PATH}."
        )
