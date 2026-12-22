"""SpatialWeightedAveraging neighbourhood mean (issue #32)."""

from __future__ import annotations

import math
import os

import numpy as np
import pytest

from aether import Grid, spatial_weighted_average
from aether import _mojo
from aether.errors import GridError

pytestmark = pytest.mark.h0


def _l5() -> Grid:
    return Grid.from_rpn("L", 5, 5, lon0=0.0, lat0=45.0, dlon=0.1, dlat=0.1)


def test_points_uniform_radius_1_interior():
    g = _l5()
    f = np.zeros((5, 5), dtype=np.float64)
    f[2, 2] = 10.0
    out = spatial_weighted_average(
        g,
        f,
        search_radius=1.0,
        distance_type="points",
        kernel_type="uniform",
    )
    assert abs(out[2, 2] - 2.0) < 1e-9


def test_exclude_edges_fill():
    g = _l5()
    f = np.ones((5, 5), dtype=np.float64)
    out = spatial_weighted_average(
        g,
        f,
        search_radius=2.0,
        distance_type="points",
        kernel_type="uniform",
        exclude_edges=True,
        fill_value=-999.0,
    )
    assert out[0, 0] == -999.0
    assert abs(out[2, 2] - 1.0) < 1e-9


def test_force_global_wraps_x():
    # Spooki global wrap remaps flat overflow; POINTS distance keeps the
    # remapped (pi,pj). Same-row wrap at |di|=1 becomes d=hypot(1,1)=√2, so
    # radius must be ≥ √2 to include it (SpatialWeightedAveraging.cpp).
    g = Grid.from_rpn("L", 8, 5, lon0=0.0, lat0=40.0, dlon=45.0, dlat=0.5)
    f = np.zeros((5, 8), dtype=np.float64)
    f[2, 0] = 10.0
    out = spatial_weighted_average(
        g,
        f,
        search_radius=2.0,
        distance_type="points",
        kernel_type="uniform",
        force_global=True,
    )
    # (2,7) picks up wrapped (2,0)=10 via Spooki remapping.
    assert out[2, 7] > 0.0


def test_gaussian_self_dominated():
    g = _l5()
    f = np.zeros((5, 5), dtype=np.float64)
    f[2, 2] = 10.0
    f[2, 3] = 100.0
    out = spatial_weighted_average(
        g,
        f,
        search_radius=1.0,
        distance_type="points",
        kernel_type="gaussian",
        smoothing_parameter=0.25,
    )
    # Small h → centre weight dominates over neighbour at d=1.
    assert out[2, 2] < 20.0
    assert out[2, 2] > 5.0


def test_me_gate_rejects_neighbour():
    g = _l5()
    f = np.ones((5, 5), dtype=np.float64)
    f[2, 3] = 100.0
    me = np.zeros((5, 5), dtype=np.float64)
    me[2, 3] = 50.0
    out = spatial_weighted_average(
        g,
        f,
        search_radius=1.0,
        distance_type="points",
        kernel_type="uniform",
        me=me,
        alt_diff_max=10.0,
    )
    # Centre sees four ortho neighbours + self all 1; (2,3) rejected by ME.
    assert abs(out[2, 2] - 1.0) < 1e-9


def test_bad_distance_type():
    g = _l5()
    with pytest.raises(GridError):
        spatial_weighted_average(
            g, np.zeros((5, 5)), search_radius=1.0, distance_type="miles"
        )


def test_search_radius_positive():
    g = _l5()
    with pytest.raises(GridError):
        spatial_weighted_average(
            g, np.zeros((5, 5)), search_radius=0.0, distance_type="points"
        )


def test_min_max_filters_neighbours():
    """Spooki min/max gate neighbours; Smax==0 keeps the original value."""
    g = _l5()
    f = np.full((5, 5), 10.0, dtype=np.float64)
    out = spatial_weighted_average(
        g,
        f,
        search_radius=1.0,
        distance_type="points",
        kernel_type="uniform",
        min_value=0.0,
        max_value=5.0,
    )
    # All values 10 are outside [0, 5] → Smax==0 → keep original.
    assert np.all(out == 10.0)
    f2 = np.full((5, 5), 3.0, dtype=np.float64)
    f2[2, 3] = 10.0
    out2 = spatial_weighted_average(
        g,
        f2,
        search_radius=1.0,
        distance_type="points",
        kernel_type="uniform",
        min_value=0.0,
        max_value=5.0,
    )
    assert abs(out2[2, 2] - 3.0) < 1e-9


def test_leading_levels():
    g = _l5()
    f = np.zeros((2, 5, 5), dtype=np.float64)
    f[0, 2, 2] = 10.0
    f[1, 2, 2] = 20.0
    out = spatial_weighted_average(
        g,
        f,
        search_radius=1.0,
        distance_type="points",
        kernel_type="uniform",
    )
    assert abs(out[0, 2, 2] - 2.0) < 1e-9
    assert abs(out[1, 2, 2] - 4.0) < 1e-9


def test_km_index_radius_spooki_rayon_pts():
    """KM gather window is Spooki ``round(r/dy0)``, not polar min(dx) blow-up."""
    from aether.spatial import _index_radius_km

    g = Grid.from_rpn("L", 240, 121, lon0=0.0, lat0=-90.0, dlon=1.5, dlat=1.5)
    ri, rj = _index_radius_km(g, 5.0)
    assert ri == rj
    assert 1 <= ri <= g.nx
    assert ri < g.nx  # not whole-grid blow-up


def test_mojo_numpy_parity(monkeypatch):
    g = _l5()
    rng = np.random.default_rng(0)
    f = rng.standard_normal((3, 5, 5))
    kwargs = dict(
        search_radius=1.5,
        distance_type="points",
        kernel_type="gaussian",
        smoothing_parameter=1.0,
        exclude_edges=False,
    )
    monkeypatch.setenv("AETHER_SPATIAL_BACKEND", "numpy")
    out_n = spatial_weighted_average(g, f, **kwargs)
    if not (
        _mojo.available()
        and hasattr(_mojo._load(), "spatial_weighted_average")
    ):
        pytest.skip("Mojo spatial_weighted_average unavailable")
    monkeypatch.setenv("AETHER_SPATIAL_BACKEND", "mojo")
    out_m = spatial_weighted_average(g, f, **kwargs)
    np.testing.assert_allclose(out_m, out_n, rtol=1e-12, atol=1e-12)


def test_km_exclude_edges_spooki_rayon_pts():
    """KM exclude_edges uses Spooki ``round(r/dy0)`` margin (issue #33-A)."""
    g = Grid.from_rpn("L", 40, 20, lon0=0.0, lat0=40.0, dlon=1.0, dlat=1.0)
    f = np.full((20, 40), 7.0, dtype=np.float64)
    out = spatial_weighted_average(
        g,
        f,
        search_radius=5.0,
        distance_type="km",
        kernel_type="uniform",
        exclude_edges=True,
        fill_value=-1.0,
    )
    assert abs(out[10, 20] - 7.0) < 1e-9
    assert out[0, 0] == -1.0


def test_type_x_index_only_points():
    """TYPE_X CSV cube without lon/lat (issue #33-B)."""
    g = Grid.from_index(11, 11, grtyp="X", ig1=6, ig2=7, ig3=8)
    f = np.arange(121, dtype=np.float64).reshape(11, 11)
    out = spatial_weighted_average(
        g,
        f,
        search_radius=2.0,
        distance_type="points",
        kernel_type="uniform",
    )
    assert out.shape == (11, 11)
    assert np.isfinite(out[5, 5])


def test_km_runs():
    g = _l5()
    f = np.ones((5, 5), dtype=np.float64)
    out = spatial_weighted_average(
        g,
        f,
        search_radius=20.0,
        distance_type="km",
        kernel_type="uniform",
    )
    assert np.isfinite(out).all()


def test_km_float32_radius_membership():
    """KM neighbour test uses float32 km comparison (Spooki #33)."""
    from aether.spatial import _km_within_radius

    assert _km_within_radius(5.0, 5.0)
    assert not _km_within_radius(5.1, 5.0)
    d = float(np.float32(4.999999))
    r = float(np.float32(5.0))
    assert _km_within_radius(d, r)
    assert _km_within_radius(d, r) == (np.float32(d) <= np.float32(r))


def test_ez_calcdist_matches_librmn():
    """Pure ``_ez_calcdist_m`` vs librmn ``c_ez_calcdist`` when available."""
    import ctypes
    from pathlib import Path

    from aether.spatial import _ez_calcdist_m

    candidates = [
        Path(
            "20260316-beta/"
            "rmn_20.1.0-b6-inteloneapi-2025.1.0_rhel-9-amd64-64/lib/librmn.so"
        ),
        Path(
            "20260316-beta/"
            "rmn_20.1.0-b6-inteloneapi-2025.1.0_rhel-9-graniterapids-64/lib/librmn.so"
        ),
        Path(
            "20260224/"
            "rmn_20.0.16-nvhpc-25.9.0_rhel-9-amd64-64/lib/librmn.so"
        ),
    ]
    for part in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
        if part:
            candidates.append(Path(part) / "librmn.so")
    lib_path = next((p for p in candidates if p.is_file()), None)
    if lib_path is None:
        pytest.skip("librmn.so not found")

    try:
        lib = ctypes.CDLL(str(lib_path))
    except OSError as exc:
        pytest.skip(f"librmn.so load failed: {exc}")
    fn = getattr(lib, "c_ez_calcdist", None)
    if fn is None:
        pytest.skip("c_ez_calcdist not exported")
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
    ]
    fn.restype = None

    pairs = [
        (45.0, -75.0, 45.1, -75.0),
        (0.0, 0.0, 0.0, 1.0),
        (60.0, 10.0, 61.0, 12.0),
        (-30.0, 170.0, -29.5, -175.0),
    ]
    for lat1, lon1, lat2, lon2 in pairs:
        out = ctypes.c_float(0.0)
        fn(
            ctypes.byref(out),
            ctypes.c_float(lat1),
            ctypes.c_float(lon1),
            ctypes.c_float(lat2),
            ctypes.c_float(lon2),
        )
        got = _ez_calcdist_m(lat1, lon1, lat2, lon2)
        assert abs(got - float(out.value)) <= 1.0e-2, (
            f"({lat1},{lon1})→({lat2},{lon2}): {got} vs librmn {out.value}"
        )

