"""MIR / earthkit-regrid matrix load + Mojo apply tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix, save_npz

from aether.build import apply_weights
from aether.mir_matrix import (
    DEFAULT_MATRIX_SOURCE,
    find_mir_entry,
    flip_mir_lat_to_south_north,
    weights_from_mir_npz,
)
from aether.reduced_gg import ReducedGGRegridder, interpolate_n320_to_latlon


@pytest.mark.h0
def test_flip_mir_lat():
    a = np.arange(6, dtype=np.float64).reshape(2, 3)
    b = flip_mir_lat_to_south_north(a)
    assert b[0, 0] == 3.0
    assert b[-1, -1] == 2.0


@pytest.mark.h0
def test_weights_from_synthetic_npz(tmp_path: Path):
    """Mojo/SciPy apply of loaded CSR matches SciPy ``@``."""
    rng = np.random.default_rng(0)
    n_src, n_dst = 20, 12
    dense = rng.standard_normal((n_dst, n_src))
    dense[np.abs(dense) < 0.5] = 0.0
    z = csr_matrix(dense)
    npz = tmp_path / "toy.npz"
    save_npz(npz, z)

    w, shape = weights_from_mir_npz(
        npz, entry={"output": {"shape": [3, 4]}, "interpolation": {"method": "linear"}}
    )
    assert shape == (3, 4)
    assert w.n_src == n_src and w.n_dst == n_dst
    assert w.meta["source"] == "earthkit-mir"

    x = rng.standard_normal((5, n_src))
    expect = (z @ x.T).T
    got = apply_weights(
        x.reshape(5, 1, n_src),
        w,
        out_shape=(n_dst,),
        extrap_value=np.nan,
    )
    assert got.shape == (5, n_dst)
    assert float(np.max(np.abs(got - expect))) <= 1e-12


@pytest.mark.h0
def test_find_mir_n320_inventory():
    if not DEFAULT_MATRIX_SOURCE:
        pytest.skip("set AETHER_MIR_MATRIX_SOURCE for MIR inventory tests")
    root = Path(DEFAULT_MATRIX_SOURCE)
    if not (root / "index.json").is_file():
        pytest.skip(f"MIR inventory not available: {root}")
    name, entry, npz = find_mir_entry(
        root, in_grid="N320", out_grid=(0.25, 0.25), method="linear"
    )
    assert npz.is_file()
    assert entry["input"]["grid"] == "N320"
    assert entry["output"]["shape"] == [721, 1440]
    assert name in npz.name


@pytest.mark.h0
def test_from_mir_matrix_smoke():
    if not DEFAULT_MATRIX_SOURCE:
        pytest.skip("set AETHER_MIR_MATRIX_SOURCE for MIR inventory tests")
    root = Path(DEFAULT_MATRIX_SOURCE)
    if not (root / "index.json").is_file():
        pytest.skip(f"MIR inventory not available: {root}")
    rg = ReducedGGRegridder.from_mir_matrix(root, method="linear")
    assert rg.weights.meta.get("source") == "earthkit-mir"
    assert rg.mir_flip_lat
    x = np.ones(rg.weights.n_src, dtype=np.float64)
    out = rg.apply_field(x)
    assert out.shape == (721, 1440)
    assert np.isfinite(out).mean() > 0.99
    assert np.isfinite(out[0, :]).all()
    assert np.isfinite(out[-1, :]).all()


@pytest.mark.site7
def test_mir_parity_vs_aifs_nc():
    """Live parity: MIR Mojo apply vs colleague AIFS NetCDF (float32-class)."""
    if not DEFAULT_MATRIX_SOURCE:
        pytest.skip("set AETHER_MIR_MATRIX_SOURCE for MIR inventory tests")
    root = Path(DEFAULT_MATRIX_SOURCE)
    before = Path("out/before_interp.nc")
    ref_path = Path("out/AIFS_2025033112.nc")
    if not (root / "index.json").is_file():
        pytest.skip("MIR inventory missing")
    if not before.is_file() or not ref_path.is_file():
        pytest.skip("out/before_interp.nc or AIFS reference missing")

    import xarray as xr

    ds = xr.open_dataset(before)[["2t"]].isel(time=slice(0, 2)).load()
    ref = xr.open_dataset(ref_path)[["2t"]].isel(time=slice(0, 2)).load()
    out = interpolate_n320_to_latlon(ds, matrix_source=str(root), method="linear")

    a = out["2t"].values.astype(np.float64)
    b = ref["2t"].values.astype(np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    assert mask.mean() > 0.99
    d = a[mask] - b[mask]
    assert float(np.max(np.abs(d))) < 1e-3
    assert float(np.sqrt(np.mean(d * d))) < 1e-4
