"""PGSM / Spooki FilterDigital stenfilt (GitLab #31)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from aether import stenfilt
from aether import _mojo
from aether.filter import facteur_table, _stenfilt_numpy

pytestmark = pytest.mark.h0


def test_stenfilt_edges_unchanged():
    a = np.arange(25, dtype=np.float64).reshape(5, 5)
    orig = a.copy()
    b = stenfilt(a, (1, 1, 1), repetitions=1)
    np.testing.assert_array_equal(a, orig)
    np.testing.assert_allclose(b[0, :], orig[0, :], atol=1e-6)
    np.testing.assert_allclose(b[-1, :], orig[-1, :], atol=1e-6)
    np.testing.assert_allclose(b[:, 0], orig[:, 0], atol=1e-6)
    np.testing.assert_allclose(b[:, -1], orig[:, -1], atol=1e-6)


def test_stenfilt_weight_one_zeros_interior():
    """Fortran L=1 empty facteur → interior 0, corners kept (catalog test_5)."""
    a = np.ones((5, 5), dtype=np.float64)
    b = stenfilt(a, (1,), repetitions=1)
    assert b[0, 0] == 1.0 and b[0, -1] == 1.0
    assert b[-1, 0] == 1.0 and b[-1, -1] == 1.0
    assert np.allclose(b[1:-1, :], 0.0)
    assert np.allclose(b[:, 1:-1], 0.0)


def test_stenfilt_leading_dims():
    a = np.ones((3, 5, 5), dtype=np.float64)
    a[:, 2, 2] = 9.0
    b = stenfilt(a, (1, 1, 1), repetitions=1)
    assert b.shape == (3, 5, 5)
    assert np.allclose(b[:, 0, :], 1.0)


def test_stenfilt_even_weights_raises():
    with pytest.raises(ValueError, match="odd-length"):
        stenfilt(np.zeros((5, 5)), (1, 1))


def test_stenfilt_repetitions_raises():
    with pytest.raises(ValueError, match="repetitions"):
        stenfilt(np.zeros((5, 5)), (1, 1, 1), repetitions=0)


def test_stenfilt_ndim_raises():
    with pytest.raises(ValueError, match="ndim"):
        stenfilt(np.zeros(5), (1, 1, 1))


def test_facteur_uniform3():
    t = facteur_table((1, 1, 1))
    np.testing.assert_allclose(t[1], [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])


def test_facteur_pgsm_242():
    t = facteur_table((2, 4, 2))
    np.testing.assert_allclose(t[1], [0.25, 0.5, 0.25])


def test_interior_mean_uniform3():
    a = np.zeros((5, 5), dtype=np.float64)
    a[2, 2] = 9.0
    b = stenfilt(a, (1, 1, 1), repetitions=1)
    # X then Y of a centred spike: not a 2-D boxcar; corners of the 3×3 stay 0
    # along the original axes until Y mixes. Interior must change.
    assert b[2, 2] != 9.0
    assert np.isfinite(b).all()


def test_does_not_mutate_input():
    a = np.arange(25, dtype=np.float64).reshape(5, 5)
    orig = a.copy()
    _ = stenfilt(a, (1, 1, 1), repetitions=1)
    np.testing.assert_array_equal(a, orig)


def test_numpy_mojo_agree():
    rng = np.random.default_rng(1)
    a = rng.random((4, 11, 13)).astype(np.float32)
    table = facteur_table((1, 1, 1, 1, 1))
    ref = _stenfilt_numpy(a.copy(), table, half=2, repetitions=2)
    prev = os.environ.get("AETHER_STENFILT_BACKEND")
    os.environ["AETHER_STENFILT_BACKEND"] = "numpy"
    try:
        out_n = stenfilt(a, (1, 1, 1, 1, 1), repetitions=2)
    finally:
        if prev is None:
            os.environ.pop("AETHER_STENFILT_BACKEND", None)
        else:
            os.environ["AETHER_STENFILT_BACKEND"] = prev
    np.testing.assert_allclose(out_n, ref.reshape(a.shape), rtol=0, atol=0)
    if not (
        _mojo.available()
        and _mojo._load() is not None
        and hasattr(_mojo._load(), "stenfilt")
    ):
        pytest.skip("Mojo stenfilt unavailable")
    os.environ["AETHER_STENFILT_BACKEND"] = "mojo"
    try:
        out_m = stenfilt(a, (1, 1, 1, 1, 1), repetitions=2)
    finally:
        if prev is None:
            os.environ.pop("AETHER_STENFILT_BACKEND", None)
        else:
            os.environ["AETHER_STENFILT_BACKEND"] = prev
    np.testing.assert_allclose(out_m, out_n, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# Optional Spooki FST goldens
# ---------------------------------------------------------------------------

_RTOL = _ATOL = 1e-3  # FST goldens are often 16-bit packed; kernel is float32


def _fixtures_dir() -> Path:
    root = Path(os.environ["SPOOKI_DIR"])
    return root / "pluginsRelatedStuff" / "FilterDigital" / "testsFiles"


@dataclass(frozen=True)
class SpookiFilt:
    test_id: str
    source: str
    golden: str
    weights: tuple[int, ...]
    repetitions: int
    nomvar: str = "UU*"


_SPOOKI_CASES: tuple[SpookiFilt, ...] = (
    SpookiFilt(
        "test_1",
        "UUVVfil5x5_fileSrc.std",
        "filter1_file2cmp.std+PY20240116",
        (1, 1, 1),
        1,
    ),
    SpookiFilt(
        "test_2",
        "UUVVfil5x5_fileSrc.std",
        "filter2_file2cmp.std+PY20240116",
        (1, 1, 1),
        3,
    ),
    SpookiFilt(
        "test_3",
        "UU11x11_1_0_fileSrc.std",
        "filter3_file2cmp.std+PY20240116",
        (1, 1, 1, 1, 1, 1, 1, 1, 1),
        1,
    ),
    SpookiFilt(
        "test_5",
        "UUVVfil5x5_fileSrc.std",
        "filter5_file2cmp.std+PY20240116",
        (1,),
        1,
    ),
)


def _load_nomvar(path: Path, nomvar: str) -> np.ndarray:
    pytest.importorskip("boreal.io")
    from boreal.io import open_fst

    from aether.fst_io import pick_open_dataset

    dss = open_fst(str(path), prefer_mojo=True, chunks=False)
    ds = pick_open_dataset(dss)
    # Prefer explicit nomvar, then common FST / CF aliases.
    for key in (nomvar, "UU*", "UU", "wind_u", "x_wind"):
        if key in ds:
            da = ds[key]
            break
    else:
        cands = [n for n in ds.data_vars if ds[n].ndim >= 2]
        if not cands:
            raise KeyError(f"no 2-D field in {path}: {list(ds.data_vars)}")
        da = ds[cands[0]]
    arr = da
    while arr.ndim > 2:
        arr = arr.isel({arr.dims[0]: 0})
    return np.ascontiguousarray(arr.values)


@pytest.mark.parametrize("case", _SPOOKI_CASES, ids=[c.test_id for c in _SPOOKI_CASES])
def test_stenfilt_spooki_golden(case: SpookiFilt):
    if not os.environ.get("SPOOKI_DIR"):
        pytest.skip("SPOOKI_DIR unset — no Spooki FST goldens")
    src = _fixtures_dir() / case.source
    gold_path = _fixtures_dir() / case.golden
    if not src.is_file():
        pytest.skip(f"missing fixture {src}")
    if not gold_path.is_file():
        pytest.skip(f"missing golden {gold_path}")
    field = _load_nomvar(src, case.nomvar)
    gold = _load_nomvar(gold_path, case.nomvar)
    out = stenfilt(field, case.weights, repetitions=case.repetitions)
    assert out.shape == gold.shape, f"{case.test_id}: {out.shape} != {gold.shape}"
    np.testing.assert_allclose(out, gold, rtol=_RTOL, atol=_ATOL)
