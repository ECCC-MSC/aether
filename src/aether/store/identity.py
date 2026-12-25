"""Canonical grid identity, operator weight keys, and algorithm epochs."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any, Union

import numpy as np

from aether.constants import NAGGRMAX_DEFAULT
from aether.methods import Extrap, Method, normalize_extrap, normalize_method

if TYPE_CHECKING:
    from aether.grid import Grid
    from aether.weights import Weights

# Per-family algorithm epoch integers.
# Bump ONLY the affected family when weight-building math changes so unrelated
# entries in shared weights databases remain valid.
WEIGHT_ALGO_EPOCH: dict[str, int] = {
    "stencil": 1,
    "u_panel": 1,
    "conservative": 1,
    "agg": 1,
    "m_grid": 1,
    "rg_grid": 1,
    "uv_angles": 1,
}

_CONSERVATIVE_METHODS = frozenset(
    {
        Method.CONSERVATIVE,
        Method.NORMALIZED_CONSERVATIVE,
        Method.IV_CONSERVATIVE,
        Method.IV_NORMALIZED_CONSERVATIVE,
    }
)

_AGG_METHODS = frozenset(
    {
        Method.AVERAGE,
        Method.SPI_AVERAGE,
        Method.MIXT,
        Method.MIXTBC,
    }
)

_GEOM_ATTR_KEYS = (
    "lon_convention",
    "grref",
    "xlat1",
    "xlon1",
    "xlat2",
    "xlon2",
    "panel_pole",
    "yin_ny",
    "yin_pole",
    "yang_pole",
    "ps_dlon",
    "index_only",
    "snbdy",
    "sebdy",
    "snrep",
    "serep",
    "dnbdy",
    "debdy",
    "dnrep",
    "derep",
)

_COORD_SCALE = 1.0e7
_NONFINITE_SENTINEL = np.iinfo(np.int64).min


def _normalize_scalar(value: Any) -> Any:
    """Convert numpy/tuple values into canonical JSON-serializable primitives."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fv = float(value)
        if not np.isfinite(fv):
            return str(fv)
        if fv == 0.0:
            return 0.0
        return round(fv, 7)
    if isinstance(value, (list, tuple)):
        return [_normalize_scalar(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_normalize_scalar(v) for v in value.tolist()]
    return value


def _quantize_coords(arr: np.ndarray) -> np.ndarray:
    """Quantize degree coordinates to 1e-7 deg as little-endian int64.

    Absorbs float32<->float64 decode noise (~1 cm) while distinguishing any real
    grid geometry change (including stretched Z and curvilinear Y interiors).
    """
    a = np.asarray(arr, dtype=np.float64)
    finite = np.isfinite(a)
    safe = np.where(finite, a, 0.0)
    scaled = np.rint(safe * _COORD_SCALE)
    # Collapse -0.0 to +0.0 before casting.
    scaled = np.where(scaled == 0.0, 0.0, scaled)
    q = np.where(finite, scaled.astype(np.int64), _NONFINITE_SENTINEL)
    return np.ascontiguousarray(q, dtype="<i8")


def algo_family_for(src: Grid, method: Union[str, Method]) -> str:
    """Return the ``WEIGHT_ALGO_EPOCH`` family key for ``(src, method)``."""
    m = normalize_method(method)
    grtyp = str(src.grtyp).strip().upper()
    yin_ny = src.attrs.get("yin_ny")
    if grtyp == "U" and yin_ny is not None and 0 < int(yin_ny) < int(src.ny):
        return "u_panel"
    if grtyp == "M":
        return "m_grid"
    if grtyp == "RG":
        return "rg_grid"
    if m in _CONSERVATIVE_METHODS:
        return "conservative"
    if m in _AGG_METHODS:
        return "agg"
    return "stencil"


def current_algo_epoch(family: str) -> int:
    """Return the current epoch integer for ``family``."""
    return int(WEIGHT_ALGO_EPOCH[family])


def _canonical_grid_attrs(grid: Grid) -> dict[str, Any]:
    out: dict[str, Any] = {}
    attrs = grid.attrs or {}
    for key in _GEOM_ATTR_KEYS:
        if key not in attrs:
            continue
        val = attrs[key]
        if val is None or val == "" or val is False or val == 0:
            # Skip inactive defaults so explicitly-defaulted and omitted attrs match.
            if key in {"snbdy", "sebdy", "snrep", "serep", "dnbdy", "debdy", "dnrep", "derep", "index_only"}:
                continue
        out[key] = _normalize_scalar(val)
    if "lon_convention" in out and isinstance(out["lon_convention"], str):
        out["lon_convention"] = out["lon_convention"].strip().lower().replace("-", "_")
    if "grref" in out and isinstance(out["grref"], str):
        out["grref"] = out["grref"].strip().upper()
    out["has_x_axis"] = grid.x_axis is not None
    out["has_y_axis"] = grid.y_axis is not None
    return out


def grid_id(grid: Grid) -> str:
    """Collision-safe 128-bit content hash (32 hex chars) identifying ``grid``."""
    h = hashlib.blake2b(digest_size=16)
    h.update(b"aether-grid-v1\0")
    grtyp = str(grid.grtyp).strip().upper()
    header = {
        "grtyp": grtyp,
        "ny": int(grid.ny),
        "nx": int(grid.nx),
        "attrs": _canonical_grid_attrs(grid),
    }
    h.update(json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    h.update(b"\0lon\0")
    h.update(_quantize_coords(grid.lon).tobytes())
    h.update(b"\0lat\0")
    h.update(_quantize_coords(grid.lat).tobytes())
    if grid.x_axis is not None:
        h.update(b"\0x_axis\0")
        h.update(_quantize_coords(grid.x_axis).tobytes())
    if grid.y_axis is not None:
        h.update(b"\0y_axis\0")
        h.update(_quantize_coords(grid.y_axis).tobytes())
    return h.hexdigest()


def effective_far_gate(far_gate: bool | None) -> bool:
    """Resolve effective ``far_gate`` boolean matching runtime behavior."""
    if far_gate is not None:
        return bool(far_gate)
    from aether.grids._common import kd_far_gate

    return bool(kd_far_gate())


def operator_spec(
    src: Union[Grid, str],
    dst: Union[Grid, str],
    method: Union[str, Method],
    *,
    extrap: Union[str, Extrap] = "undef",
    far_gate: bool | None = None,
    nwgt: int = 0,
    naggrmax: int = NAGGRMAX_DEFAULT,
    celldim: int = 1,
    uv_angles: bool = False,
    algo_family: str | None = None,
    algo_epoch: int | None = None,
) -> dict[str, Any]:
    """Build the canonical operator spec dictionary hashed into ``weight_key``."""
    m = normalize_method(method)
    ex = normalize_extrap(extrap)
    src_id = src if isinstance(src, str) else grid_id(src)
    dst_id = dst if isinstance(dst, str) else grid_id(dst)
    if algo_family is None:
        if isinstance(src, str):
            if m in _CONSERVATIVE_METHODS:
                algo_family = "conservative"
            elif m in _AGG_METHODS:
                algo_family = "agg"
            else:
                algo_family = "stencil"
        else:
            algo_family = algo_family_for(src, m)
    epoch = int(WEIGHT_ALGO_EPOCH[algo_family] if algo_epoch is None else algo_epoch)
    spec: dict[str, Any] = {
        "v": 1,
        "src_id": src_id,
        "dst_id": dst_id,
        "method": m.value,
        "extrap": ex.value,
        "far_gate": effective_far_gate(far_gate),
        "nwgt": int(nwgt),
        "naggrmax": max(1, int(naggrmax)),
        "celldim": int(celldim),
        "uv_angles": bool(uv_angles),
        "algo_family": str(algo_family),
        "algo_epoch": epoch,
    }
    return spec


def weight_key(
    src: Union[Grid, str],
    dst: Union[Grid, str],
    method: Union[str, Method],
    *,
    extrap: Union[str, Extrap] = "undef",
    far_gate: bool | None = None,
    nwgt: int = 0,
    naggrmax: int = NAGGRMAX_DEFAULT,
    celldim: int = 1,
    uv_angles: bool = False,
    algo_family: str | None = None,
    algo_epoch: int | None = None,
) -> tuple[str, dict[str, Any]]:
    """Return ``(key_hex32, spec_dict)`` for a remapping operator."""
    spec = operator_spec(
        src,
        dst,
        method,
        extrap=extrap,
        far_gate=far_gate,
        nwgt=nwgt,
        naggrmax=naggrmax,
        celldim=celldim,
        uv_angles=uv_angles,
        algo_family=algo_family,
        algo_epoch=algo_epoch,
    )
    payload = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=16).hexdigest()
    return digest, spec


def weights_content_hash(weights: Weights) -> str:
    """Deterministic SHA-256 over canonical CSR arrays (for golden drift tests)."""
    indptr, indices, data = weights.csr_buffers(np.float64)
    h = hashlib.sha256()
    header = f"aether-w-v1:{int(weights.n_src)}:{int(weights.n_dst)}:{int(data.size)}:"
    h.update(header.encode("ascii"))
    h.update(np.ascontiguousarray(indptr, dtype="<i8").tobytes())
    h.update(np.ascontiguousarray(indices, dtype="<i8").tobytes())
    data_c = np.ascontiguousarray(data, dtype="<f8")
    # Collapse -0.0 to +0.0 for cross-platform hash stability.
    if data_c.size:
        data_c = np.where(data_c == 0.0, 0.0, data_c)
    h.update(data_c.tobytes())
    if weights.cosa is not None and weights.sina is not None:
        cosa = np.ascontiguousarray(weights.cosa, dtype="<f8")
        sina = np.ascontiguousarray(weights.sina, dtype="<f8")
        h.update(b":uv:")
        h.update(np.where(cosa == 0.0, 0.0, cosa).tobytes())
        h.update(np.where(sina == 0.0, 0.0, sina).tobytes())
    return h.hexdigest()


def u_panel_content_hash(cache: Any) -> str:
    """Deterministic SHA-256 over a ``YyUvCache`` (flags + yin/yang CSR)."""
    h = hashlib.sha256()
    mask_yin = np.asarray(cache.mask_yin, dtype=np.bool_).ravel()
    mask_yang = np.asarray(cache.mask_yang, dtype=np.bool_).ravel()
    yang_owned = np.asarray(cache.yang_owned, dtype=np.bool_).ravel()
    flags = mask_yin.astype(np.uint8) | (mask_yang.astype(np.uint8) << 1) | (yang_owned.astype(np.uint8) << 2)
    h.update(f"aether-u-v1:{int(cache.yin_ny)}:{int(flags.size)}:".encode("ascii"))
    h.update(np.ascontiguousarray(flags, dtype=np.uint8).tobytes())
    for label, rg in (("yin", cache.rg_yin), ("yang", cache.rg_yang)):
        h.update(f":{label}:".encode("ascii"))
        if rg is None:
            h.update(b"none")
        else:
            h.update(weights_content_hash(rg.weights).encode("ascii"))
    return h.hexdigest()
