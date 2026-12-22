"""Load earthkit-regrid / MIR precomputed ``.npz`` matrices into aether Weights."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.sparse import csr_matrix, load_npz

from aether.errors import AetherError, WeightError
from aether.grid import Grid, grids
from aether.weights import Weights

# Set via ``AETHER_MIR_MATRIX_SOURCE`` or pass ``matrix_source=`` explicitly.
# Example site path (not portable): 
# ````
DEFAULT_MATRIX_SOURCE: Optional[str] = (
    os.environ.get("AETHER_MIR_MATRIX_SOURCE", "").strip() or None
)


def resolve_matrix_source(
    matrix_source: Optional[Union[str, Path]] = None,
) -> Path:
    """Resolve MIR inventory root from arg or ``AETHER_MIR_MATRIX_SOURCE``."""
    if matrix_source is not None and str(matrix_source).strip():
        return Path(matrix_source)
    if DEFAULT_MATRIX_SOURCE:
        return Path(DEFAULT_MATRIX_SOURCE)
    raise WeightError(
        "MIR matrix_source required: pass matrix_source=... or set "
        "AETHER_MIR_MATRIX_SOURCE to an earthkit-regrid inventory directory"
    )

_METHOD_ALIAS = {
    "linear": "linear",
    "bilinear": "linear",
    "nearest": "nearest-neighbour",
    "nearest-neighbour": "nearest-neighbour",
    "nearest-neighbor": "nearest-neighbour",
    "nn": "nearest-neighbour",
}


def normalize_mir_method(method: str) -> str:
    key = str(method).strip().lower()
    if key not in _METHOD_ALIAS:
        raise AetherError(f"unsupported MIR matrix method: {method!r}")
    return _METHOD_ALIAS[key]


def _grid_matches(entry_grid: Any, want: Any) -> bool:
    if entry_grid == want:
        return True
    # Tolerate tuple/list and float formatting for regular latlon specs.
    if isinstance(entry_grid, (list, tuple)) and isinstance(want, (list, tuple)):
        if len(entry_grid) != len(want):
            return False
        try:
            return all(abs(float(a) - float(b)) < 1e-9 for a, b in zip(entry_grid, want))
        except (TypeError, ValueError):
            return False
    if isinstance(entry_grid, str) and isinstance(want, str):
        return entry_grid.strip().upper() == want.strip().upper()
    return False


def _method_name(entry: Dict[str, Any]) -> str:
    inter = entry.get("interpolation") or {}
    method = inter.get("method", "linear")
    if isinstance(method, dict):
        return str(method.get("type", method.get("method", "linear"))).lower()
    return str(method).lower()


def find_mir_entry(
    matrix_source: Optional[Union[str, Path]] = None,
    *,
    in_grid: Any = "N320",
    out_grid: Sequence[float] = (0.25, 0.25),
    method: str = "linear",
) -> Tuple[str, Dict[str, Any], Path]:
    """Return ``(name, entry, npz_path)`` for a local earthkit inventory."""
    root = resolve_matrix_source(matrix_source)
    index_path = root / "index.json"
    if not index_path.is_file():
        raise WeightError(
            "earthkit matrix index not found",
            path=str(index_path),
        )

    raw = json.loads(index_path.read_text())
    mats = raw.get("matrix", raw)
    if not isinstance(mats, dict):
        raise AetherError(f"unexpected earthkit index format in {index_path}")

    want_method = normalize_mir_method(method)
    in_want = in_grid if not isinstance(in_grid, str) else {"grid": in_grid}
    if isinstance(in_want, dict) and "grid" in in_want and len(in_want) == 1:
        in_key = in_want["grid"]
    else:
        in_key = in_want

    out_list = [float(out_grid[0]), float(out_grid[1])]

    for name, entry in mats.items():
        if not isinstance(entry, dict):
            continue
        inn = entry.get("input") or {}
        out = entry.get("output") or {}
        if not _grid_matches(inn.get("grid"), in_key if not isinstance(in_key, dict) else in_key.get("grid")):
            continue
        if not _grid_matches(out.get("grid"), out_list):
            continue
        # An unsupported method on some other row must not abort a lookup
        # whose requested method is valid (aether-spec m1_linear_despite_cubic_entry).
        try:
            entry_method = normalize_mir_method(_method_name(entry))
        except AetherError:
            continue
        if entry_method != want_method:
            continue

        inter = entry.get("interpolation") or {}
        engine = inter.get("engine", "mir")
        version = inter.get("version", 16)
        method_name = entry_method
        # earthkit dir: mir_16_linear / mir_16_nearest-neighbour
        sub = f"{engine}_{version}_{method_name}"
        npz = root / sub / f"{name}.npz"
        if not npz.is_file():
            # Some inventories only ship a subset; keep searching.
            continue
        entry = dict(entry)
        entry["_name"] = name
        return name, entry, npz

    raise AetherError(
        f"no local MIR matrix for in={in_grid!r} out={out_list} method={want_method} "
        f"under {root}"
    )


def weights_from_mir_npz(
    npz_path: Union[str, Path],
    *,
    entry: Optional[Dict[str, Any]] = None,
) -> Tuple[Weights, Tuple[int, ...]]:
    """Load a MIR ``.npz`` CSR into aether :class:`Weights`.

    Returns ``(weights, output_shape)`` where ``output_shape`` is MIR's
    ``(nj, ni)`` (typically north→south latitudes).
    """
    path = Path(npz_path)
    z = load_npz(path)
    if not isinstance(z, csr_matrix):
        z = csr_matrix(z)
    n_dst, n_src = int(z.shape[0]), int(z.shape[1])
    coo = z.tocoo(copy=False)
    meta: Dict[str, Any] = {
        "source": "earthkit-mir",
        "npz_path": str(path),
        "backend": "mir_npz",
    }
    out_shape: Tuple[int, ...]
    if entry is not None:
        shape = entry.get("output", {}).get("shape")
        if shape is not None:
            out_shape = tuple(int(x) for x in shape)
            if int(np.prod(out_shape)) != n_dst:
                raise WeightError(
                    f"MIR output shape {out_shape} product != n_dst={n_dst}",
                    n_src=n_src,
                    n_dst=n_dst,
                )
        else:
            out_shape = (n_dst,)
        meta["mir_input"] = entry.get("input")
        meta["mir_output"] = entry.get("output")
        meta["mir_interpolation"] = entry.get("interpolation")
        meta["_name"] = entry.get("_name")
    else:
        out_shape = (n_dst,)

    w = Weights(
        row=np.asarray(coo.row, dtype=np.int64),
        col=np.asarray(coo.col, dtype=np.int64),
        weight=np.asarray(coo.data, dtype=np.float64),
        n_src=n_src,
        n_dst=n_dst,
        method=str((entry or {}).get("interpolation", {}).get("method", "linear")),
        meta=meta,
    )
    # Cache CSR buffers from the original matrix (avoid rebuild round-trip).
    w._csr = z.astype(np.float64, copy=False)  # type: ignore[attr-defined]
    return w, out_shape


def load_mir_weights(
    matrix_source: Optional[Union[str, Path]] = None,
    *,
    in_grid: Any = "N320",
    out_grid: Sequence[float] = (0.25, 0.25),
    method: str = "linear",
) -> Tuple[Weights, Tuple[int, ...], Dict[str, Any]]:
    """Find + load MIR weights. Returns ``(weights, mir_shape, entry)``."""
    _name, entry, npz = find_mir_entry(
        matrix_source, in_grid=in_grid, out_grid=out_grid, method=method
    )
    weights, shape = weights_from_mir_npz(npz, entry=entry)
    return weights, shape, entry


def mir_dest_grid_s_to_n(
    *,
    dlon: float = 0.25,
    dlat: float = 0.25,
    nj: int = 721,
    ni: int = 1440,
) -> Grid:
    """Destination L grid lat ``-90…90``, lon ``0…359.75`` (AIFS / final layout)."""
    return grids.global_latlon(
        lon_min=0.0,
        lon_max=360.0,
        lat_min=-90.0,
        lat_max=90.0,
        dlon=float(dlon),
        dlat=float(dlat),
    )


def flip_mir_lat_to_south_north(field: np.ndarray) -> np.ndarray:
    """Flip MIR north→south latitude axis to south→north.

    Accepts ``(…, nj, ni)``; flips the second-to-last axis.
    """
    arr = np.asarray(field)
    if arr.ndim < 2:
        raise ValueError("expected at least (nj, ni)")
    return np.flip(arr, axis=-2)
