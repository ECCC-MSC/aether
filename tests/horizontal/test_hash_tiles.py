"""FST grtyp # tile windows (#20)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from aether import Grid, grid_from_hash_window, grids_from_fst_hash_tiles
from aether.fst_io import hash_tile_axes

pytestmark = pytest.mark.h0


def test_hash_tile_axes_1based_slice():
    ax = np.arange(100, dtype=np.float64) * 0.1 - 180.0
    ay = np.arange(80, dtype=np.float64) * 0.1 + 40.0
    # ig3=11, ig4=21 → 0-based origin 10, 20
    sx, sy = hash_tile_axes(ax, ay, ni=5, nj=4, ig3=11, ig4=21)
    np.testing.assert_array_equal(sx, ax[10:15])
    np.testing.assert_array_equal(sy, ay[20:24])


def test_grid_from_hash_window_ig_zero_geographic():
    ax = np.linspace(-120.0, -100.0, 41)
    ay = np.linspace(40.0, 55.0, 31)
    g = grid_from_hash_window(ax, ay, ni=10, nj=8, ig3=5, ig4=3)
    assert g.grtyp == "#"
    assert g.nx == 10 and g.ny == 8
    assert int(g.attrs.get("ig1", -1)) == 0
    assert int(g.attrs.get("ig2", -1)) == 0
    assert int(g.attrs.get("ig3", -1)) == 0
    assert int(g.attrs.get("ig4", -1)) == 0
    # Geographic L-like mesh from sliced axes (no E rotation).
    np.testing.assert_allclose(g.x_axis, ax[4 : 4 + 10])
    np.testing.assert_allclose(g.y_axis, ay[2 : 2 + 8])
    np.testing.assert_allclose(g.lon[0, 0], ax[4], atol=1e-9)
    np.testing.assert_allclose(g.lat[0, 0], ay[2], atol=1e-9)


def test_from_rpn_hash_nonzero_ig3_warns_without_poles():
    ax = np.linspace(-10.0, 10.0, 11)
    ay = np.linspace(40.0, 50.0, 6)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        Grid.from_rpn("#", 11, 6, ax=ax, ay=ay, ig1=0, ig2=0, ig3=5, ig4=3)
        assert any("USGS # windows" in str(x.message) for x in w)


def test_grids_from_fst_hash_tiles_importable():
    assert callable(grids_from_fst_hash_tiles)


def test_grids_from_fst_hash_tiles_missing_path():
    """Issue #45: missing FST must not raise AttributeError on hdr.nomvar."""
    pytest.importorskip("boreal.io")
    with pytest.raises(FileNotFoundError, match="FST not found"):
        grids_from_fst_hash_tiles("/no/such/aether_hash_tiles.std")


def test_grids_from_fst_hash_tiles_empty_headers(monkeypatch, tmp_path):
    """Issue #45: columnless empty index_headers → GridError, not AttributeError."""
    pytest.importorskip("boreal.io")
    import pandas as pd

    from aether import GridError

    fake = tmp_path / "empty_hash.std"
    fake.write_bytes(b"")
    monkeypatch.setattr(
        "boreal.io.xarray.headers.index_headers",
        lambda _path: pd.DataFrame(),
    )
    with pytest.raises(GridError, match="no usable FST headers"):
        grids_from_fst_hash_tiles(fake)
