"""Curvilinear KD far-gate on/off (#38 nearest_s2d coverage opt-out)."""

from __future__ import annotations

import numpy as np
import pytest

from aether.build import build_weights
from aether.grid import Grid
from aether.grids._common import (
    curvilinear_nearest_xy,
    kd_far_gate,
    override_kd_far_gate,
)

pytestmark = pytest.mark.h0


def _small_mesh():
    lon = np.linspace(-1.0, 1.0, 5)
    lat = np.linspace(-1.0, 1.0, 5)
    glon, glat = np.meshgrid(lon, lat, indexing="xy")
    return glon, glat


def test_far_gate_on_returns_nan_for_distant_query():
    glon, glat = _small_mesh()
    # Antipodal-ish query relative to a tiny regional mesh.
    qlo = np.array([[170.0]])
    qla = np.array([[-40.0]])
    ii, jj = curvilinear_nearest_xy(glon, glat, qlo, qla, far_gate=True)
    assert np.isnan(ii).all() and np.isnan(jj).all()


def test_far_gate_off_returns_finite_kd_index():
    glon, glat = _small_mesh()
    qlo = np.array([[170.0]])
    qla = np.array([[-40.0]])
    ii, jj = curvilinear_nearest_xy(glon, glat, qlo, qla, far_gate=False)
    assert np.isfinite(ii).all() and np.isfinite(jj).all()
    assert 0.0 <= float(ii.ravel()[0]) < glon.shape[1]
    assert 0.0 <= float(jj.ravel()[0]) < glon.shape[0]


def test_env_and_override_control_kd_far_gate(monkeypatch):
    monkeypatch.delenv("AETHER_KD_FAR_GATE", raising=False)
    assert kd_far_gate() is True
    monkeypatch.setenv("AETHER_KD_FAR_GATE", "0")
    assert kd_far_gate() is False
    monkeypatch.setenv("AETHER_KD_FAR_GATE", "1")
    assert kd_far_gate() is True
    with override_kd_far_gate(False):
        assert kd_far_gate() is False
    assert kd_far_gate() is True


def test_build_weights_far_gate_false_covers_far_dest():
    glon, glat = _small_mesh()
    src = Grid.from_lonlat(glon, glat, grtyp="Y")
    # Dest points far from the source footprint.
    dlon = np.array([[120.0, 130.0], [140.0, 150.0]], dtype=np.float64)
    dlat = np.array([[-30.0, -25.0], [-20.0, -15.0]], dtype=np.float64)
    dst = Grid.from_lonlat(dlon, dlat, grtyp="Y")

    w_on = build_weights(src, dst, method="nearest", far_gate=True)
    w_off = build_weights(src, dst, method="nearest", far_gate=False)

    n_dst = dst.size
    covered_on = len(np.unique(w_on.row))
    covered_off = len(np.unique(w_off.row))
    assert covered_on < n_dst
    assert covered_off == n_dst
    assert w_off.row.size == n_dst
