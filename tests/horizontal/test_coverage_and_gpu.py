"""Coverage matrix + GPU stub smoke."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from aether import Regridder, grids
from aether import _mojo

pytestmark = pytest.mark.h0

def test_coverage_cli(tmp_path):
    pq = Path("inspiration/fst-classifier-mojo/all_unique.parquet")
    if not pq.is_file():
        pytest.skip("all_unique.parquet missing")
    pytest.importorskip("pandas")
    from aether.coverage_cli import main

    out = tmp_path / "coverage.md"
    rc = main(["--parquet", str(pq), "--out", str(out), "--suite", "gdps", "--filter", "g1_gridpt"])
    assert rc == 0
    assert out.is_file()
    text = out.read_text()
    assert "grtyp" in text
    assert "[ ]" in text


def test_gpu_stub_or_skip():
    src = grids.global_latlon(dlon=20.0, dlat=20.0)
    dst = grids.global_latlon(dlon=40.0, dlat=40.0)
    rg = Regridder(src, dst, method="nearest", extrap="value")
    field = np.ones((1, src.size), dtype=np.float64)
    if not _mojo.available():
        pytest.skip("Mojo kernels unavailable")
    out = _mojo.apply_weights_gpu(
        field,
        rg.weights.row,
        rg.weights.col,
        rg.weights.weight,
        rg.weights.n_dst,
        float("nan"),
    )
    # None (no accelerator) or array both OK
    if out is not None:
        assert out.shape[-1] == rg.weights.n_dst
