"""V0 Visint facade: identity, options, rejects."""

from __future__ import annotations

import numpy as np
import pytest

from aether.errors import MethodError
from aether.vertical import VerticalGrid, VerticalInterpolator, levels_visint_lnp_mb

pytestmark = pytest.mark.v0

def _pressure_grid(n_lev: int = 4) -> VerticalGrid:
    # synthetic pressure levels (Pa encoded in a for vcode 2001)
    a = np.linspace(20000.0, 100000.0, n_lev)
    return VerticalGrid.from_ab(2001, a)


def test_visint_identity_same_grid():
    g = _pressure_grid(5)
    p0_mb = np.array([1000.0, 980.0])
    vi = VerticalInterpolator()
    vi.videfset(g, g, p0_mb)
    vi.visetopt("interptype", "linear")
    vi.visetopt("extraptype", "clamped")
    state = np.arange(10.0, dtype=np.float64).reshape(2, 5)
    out = vi.visint(state)
    assert isinstance(out, np.ndarray)
    np.testing.assert_array_equal(out, state)


def test_visint_options_roundtrip_remap():
    src = VerticalGrid.from_ab(2001, np.array([30000.0, 60000.0, 90000.0]))
    dst = VerticalGrid.from_ab(2001, np.array([40000.0, 70000.0]))
    p0_mb = np.array([1000.0])
    vi = VerticalInterpolator()
    vi.videfset(dst, src, p0_mb)
    vi.visetopt("interptype", "linear")
    vi.visetopt("extraptype", "clamped")
    state = np.array([[1.0, 2.0, 3.0]])
    out = vi.visint(state)
    assert out.shape == (1, 2)
    # Manual path must match
    v_src = levels_visint_lnp_mb(2001, a=src.a, in_log=True, n_ij=1)
    v_dst = levels_visint_lnp_mb(2001, a=dst.a, in_log=True, n_ij=1)
    from aether.vertical import interp

    ref = interp(v_src, state, v_dst, method="linear", extrap="clamped")
    np.testing.assert_allclose(out, ref, atol=1e-14)


def test_visetopt_accepts_surface():
    vi = VerticalInterpolator()
    vi.visetopt("extraptype", "surface")
    vi.visetopt("extraptype", "surfacewind")
    with pytest.raises(MethodError):
        vi.visetopt("extraptype", "surfaceplasma")


def test_videfset_rejects_height():
    g = VerticalGrid.from_ab(4001, np.array([0.0, 100.0, 500.0]))
    vi = VerticalInterpolator()
    with pytest.raises(MethodError, match="pressure-only"):
        vi.videfset(g, g, np.array([1000.0]))


def test_visint_requires_videfset():
    vi = VerticalInterpolator()
    with pytest.raises(MethodError, match="videfset"):
        vi.visint(np.zeros((1, 2)))


def test_visint_multi_column_mojo_or_numpy():
    src = VerticalGrid.from_ab(
        1001,
        a=np.array([0.0, 0.0, 0.0]),
        b=np.array([0.2, 0.5, 0.9]),
    )
    dst = VerticalGrid.from_ab(
        1001,
        a=np.array([0.0, 0.0]),
        b=np.array([0.3, 0.7]),
    )
    p0_mb = np.array([1000.0, 990.0, 980.0])
    vi = VerticalInterpolator()
    vi.videfset(dst, src, p0_mb)
    vi.visetopt("interptype", "linear")
    vi.visetopt("extraptype", "clamped")
    state = np.linspace(0.0, 1.0, 9).reshape(3, 3)
    out = vi.visint(state)
    assert out.shape == (3, 2)
    from aether.vertical import find_pos, interp, levels_visint_lnp_mb

    v_src = levels_visint_lnp_mb(
        1001, a=src.a, b=src.b, p0_mb=p0_mb, in_log=True
    )
    v_dst = levels_visint_lnp_mb(
        1001, a=dst.a, b=dst.b, p0_mb=p0_mb, in_log=True
    )
    posn = find_pos(v_src, v_dst)
    ref = interp(v_src, state, v_dst, posn=posn, method="linear", extrap="clamped")
    np.testing.assert_allclose(out, ref, atol=1e-12)
