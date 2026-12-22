"""Build remapping weights (Python orchestration + Mojo kernels)."""

from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import numpy as np

from aether.build_m import build_m_weights as _build_m_weights
from aether.build_rg import build_reduced_gg_weights as _build_reduced_gg_weights
from aether.constants import MOJO_STENCIL_MIN_DST, NAGGRMAX_DEFAULT
from aether.errors import ExtrapAbort, MethodError
from aether.grid import Grid
from aether.methods import Extrap, Method, normalize_extrap, normalize_method
from aether.weights import Weights

logger = logging.getLogger(__name__)

# Re-export for callers that imported the gate constant from this module.
# ``_build_m_weights`` / ``_build_reduced_gg_weights`` stay bound for method_registry.
__all__ = [
    "MOJO_STENCIL_MIN_DST",
    "apply_weights",
    "build_weights",
    "_build_m_weights",
    "_build_reduced_gg_weights",
]


def _use_mojo_stencil(n_dst: int) -> bool:
    """Whether to build this stencil in Mojo (``AETHER_BUILD_BACKEND`` overrides)."""
    choice = os.environ.get("AETHER_BUILD_BACKEND", "auto").strip().lower()
    if choice == "numpy":
        return False

    from aether import _mojo

    if not _mojo.available():
        return False
    if choice == "mojo":
        return True
    return n_dst >= MOJO_STENCIL_MIN_DST


def build_weights(
    src: Grid,
    dst: Grid,
    method: str | Method = "linear",
    *,
    extrap: str | Extrap = "undef",
    extrap_value: float = np.nan,
    nwgt: int = 0,
    naggrmax: int = NAGGRMAX_DEFAULT,
    src_valid: Optional[np.ndarray] = None,
    dst_bdy=None,
    celldim: int = 1,
    far_gate: Optional[bool] = None,
) -> Weights:
    from aether.method_registry import get_method

    method = normalize_method(method)
    extrap = normalize_extrap(extrap)
    h = get_method(method)
    if h.kind == "control" or h.build is None:
        raise MethodError(
            f"method {method.value} is a pass-control token, not a builder",
            method=method.value,
        )

    def _build() -> Weights:
        w = h.build(
            src,
            dst,
            method,
            extrap=extrap,
            extrap_value=extrap_value,
            nwgt=nwgt,
            naggrmax=naggrmax,
            src_valid=src_valid,
            dst_bdy=dst_bdy,
            celldim=celldim,
        )
        if h.approx:
            w.meta["approx"] = h.approx
        return w

    if far_gate is None:
        return _build()
    from aether.grids._common import override_kd_far_gate

    with override_kd_far_gate(far_gate):
        return _build()


def _build_stencil_weights(
    src: Grid,
    dst: Grid,
    method: Method,
    *,
    extrap: Extrap,
    extrap_value: float,
    **_ignored,
) -> Weights:
    fx, fy = src.ll_to_xy(dst.lon, dst.lat)
    fx = np.ascontiguousarray(fx, dtype=np.float64).ravel()
    fy = np.ascontiguousarray(fy, dtype=np.float64).ravel()
    n_dst = dst.size
    n_src = src.size
    nx, ny = src.nx, src.ny

    from aether.grids._common import lon_seam_repeated
    from aether.vectorized import build_stencil_vectorized

    periodic_lon = bool(src.lon_periodic())
    # Repeated first/last lon column (Z AX 0…360): wrap with nx-1 so the ghost
    # seam is not double-counted (#37 IHG Z→U cubic residual).
    lon_period = nx
    if periodic_lon and nx > 1 and lon_seam_repeated(src.lon):
        lon_period = nx - 1
    backend = "numpy_vectorized"
    rows = cols = wts = None

    # Mojo span kernel wins above ~65k dests (~1.8x bilinear / 2.2x cubic at
    # 250k); NumPy ufuncs still win on small grids where call overhead
    # dominates. Below the threshold, or if Mojo is unavailable, use NumPy.
    if _use_mojo_stencil(n_dst):
        from aether import _mojo

        try:
            rows, cols, wts = _mojo.build_stencil(
                fx,
                fy,
                nx,
                ny,
                method.value,
                extrap.value,
                periodic_lon=periodic_lon,
                lon_period=lon_period,
            )
            backend = "mojo_span"
        except ExtrapAbort:
            raise
        except Exception:  # pragma: no cover - fall back to the NumPy reference
            logger.debug("Mojo stencil build failed; using NumPy", exc_info=True)
            rows = None

    if rows is None:
        rows, cols, wts = build_stencil_vectorized(
            fx,
            fy,
            nx,
            ny,
            method,
            extrap,
            periodic_lon=periodic_lon,
            lon_period=lon_period,
        )

    return Weights(
        row=rows,
        col=cols,
        weight=wts,
        n_src=n_src,
        n_dst=n_dst,
        method=method.value,
        meta={
            "src": src.fingerprint(),
            "dst": dst.fingerprint(),
            "extrap": extrap.value,
            "extrap_value": extrap_value,
            "backend": backend,
        },
    )


def _build_conservative_weights(
    src: Grid,
    dst: Grid,
    method: Method,
    *,
    extrap: Extrap,
    extrap_value: float,
    **_ignored,
) -> Weights:
    """Conservative / normalized_conservative (rectilinear or polygon).

    Rectilinear L/A/B keep the Mojo/NumPy spherical-rectangle path. Curvilinear
    (Z/E/#/O/X) and mixed pairs use polygon overlap
    (:mod:`aether.conservative_curvilinear`).
    """
    from aether import _mojo
    from aether.conservative import build_conservative_coo, require_rectilinear_axes
    from aether.conservative_curvilinear import (
        _is_geographic_rectilinear,
        build_polygon_conservative_coo,
    )
    from aether.methods import Method as M

    n_dst = dst.size
    n_src = src.size
    # IV_* aliases share the same builders
    core = method
    if method is M.IV_CONSERVATIVE:
        core = M.CONSERVATIVE
    elif method is M.IV_NORMALIZED_CONSERVATIVE:
        core = M.NORMALIZED_CONSERVATIVE
    normalize = core is M.NORMALIZED_CONSERVATIVE

    src_g = str(src.grtyp).strip().upper()
    dst_g = str(dst.grtyp).strip().upper()
    if dst_g == "M":
        raise MethodError(
            "conservative remapping with dest grtyp M is not supported (use structured dest)",
            method=method.value,
            grtyp="M",
        )
    if src_g == "M":
        from aether.conservative_tin import build_tin_conservative_coo

        rows, cols, wts, meta_extra = build_tin_conservative_coo(
            src, dst, method, extrap_value=extrap_value
        )
        return Weights(
            row=rows,
            col=cols,
            weight=wts,
            n_src=n_src,
            n_dst=n_dst,
            method=method.value,
            meta={
                "src": src.fingerprint(),
                "dst": dst.fingerprint(),
                "extrap": extrap.value,
                "extrap_value": extrap_value,
                **meta_extra,
            },
        )

    both_rect = _is_geographic_rectilinear(src) and _is_geographic_rectilinear(dst)
    if not both_rect:
        rows, cols, wts, meta_extra = build_polygon_conservative_coo(
            src, dst, method, extrap_value=extrap_value
        )
        return Weights(
            row=rows,
            col=cols,
            weight=wts,
            n_src=n_src,
            n_dst=n_dst,
            method=method.value,
            meta={
                "src": src.fingerprint(),
                "dst": dst.fingerprint(),
                "extrap": extrap.value,
                "extrap_value": extrap_value,
                **meta_extra,
            },
        )

    rows = cols = wts = None
    backend = "numpy_conservative"

    from aether.conservative import cell_edges_1d, _ensure_monotonic_lon

    src_x, src_y = require_rectilinear_axes(src, role="src")
    dst_x, dst_y = require_rectilinear_axes(dst, role="dst")
    periodic = bool(src.lon_periodic() or dst.lon_periodic())
    if periodic or bool(np.any(np.diff(src_x) < -1e-9)):
        src_x = _ensure_monotonic_lon(src_x)
        periodic = True
    if periodic or bool(np.any(np.diff(dst_x) < -1e-9)):
        dst_x = _ensure_monotonic_lon(dst_x)
        periodic = True
    src_lon_e = cell_edges_1d(src_x, clamp_lat=False)
    src_lat_e = cell_edges_1d(src_y, clamp_lat=True)
    dst_lon_e = cell_edges_1d(dst_x, clamp_lat=False)
    dst_lat_e = cell_edges_1d(dst_y, clamp_lat=True)
    if float(src_lon_e[-1] - src_lon_e[0]) >= 359.0 or float(dst_lon_e[-1] - dst_lon_e[0]) >= 359.0:
        periodic = True

    if (
        _mojo.available()
        and n_dst >= 50_000
        and getattr(_mojo, "build_conservative", None) is not None
    ):
        try:
            rows, cols, wts = _mojo.build_conservative(
                src_lon_e,
                src_lat_e,
                dst_lon_e,
                dst_lat_e,
                periodic,
                normalize,
            )
            backend = "mojo_conservative"
        except Exception:
            rows = cols = wts = None

    if rows is None:
        rows, cols, wts, meta_extra = build_conservative_coo(
            src, dst, core, extrap_value=extrap_value
        )
        return Weights(
            row=rows,
            col=cols,
            weight=wts,
            n_src=n_src,
            n_dst=n_dst,
            method=method.value,
            meta={
                "src": src.fingerprint(),
                "dst": dst.fingerprint(),
                "extrap": extrap.value,
                "extrap_value": extrap_value,
                **meta_extra,
            },
        )

    return Weights(
        row=rows,
        col=cols,
        weight=wts,
        n_src=n_src,
        n_dst=n_dst,
        method=method.value,
        meta={
            "src": src.fingerprint(),
            "dst": dst.fingerprint(),
            "extrap": extrap.value,
            "extrap_value": extrap_value,
            "backend": backend,
            "geometry": "rectilinear_spherical",
        },
    )


def _build_proxy_weights(
    src: Grid,
    dst: Grid,
    method: Method,
    *,
    extrap: Extrap,
    extrap_value: float,
    **_ignored,
) -> Weights:
    """Proxy AGG/GEOM builders via LINEAR or NEAREST stencils.

    ``meta["approx"]`` is stamped by ``build_weights`` from the MethodHandler.
    ``iv_conservative`` / ``iv_normalized_conservative`` use the real polygon
    builder; other IV_* / AGG names remain proxies. ``average`` uses
    :func:`_build_aggregation_weights`.
    """
    from aether.method_registry import get_method

    h = get_method(method)
    underlying = Method.LINEAR if h.approx == "bilinear_proxy" else Method.NEAREST
    w = _build_stencil_weights(src, dst, underlying, extrap=extrap, extrap_value=extrap_value)
    w.method = method.value
    return w


def _build_aggregation_weights(
    src: Grid,
    dst: Grid,
    method: Method,
    *,
    extrap: Extrap,
    extrap_value: float,
    nwgt: int = 0,
    naggrmax: int = NAGGRMAX_DEFAULT,
    src_valid: Optional[np.ndarray] = None,
    dst_bdy=None,
    **_ignored,
) -> Weights:
    """Index-box equal-weight aggregation (cstintrp ``caggrt``)."""
    import aether.aggregation as aggregation_mod

    rows, cols, wts = aggregation_mod.build_aggregation_coo(
        src,
        dst,
        nwgt=nwgt,
        naggrmax=naggrmax,
        src_valid=src_valid,
        dst_bdy=dst_bdy,
    )
    return Weights(
        row=rows,
        col=cols,
        weight=wts,
        n_src=src.size,
        n_dst=dst.size,
        method=method.value,
        meta={
            "src": src.fingerprint(),
            "dst": dst.fingerprint(),
            "extrap": extrap.value,
            "extrap_value": extrap_value,
            "backend": aggregation_mod.last_backend,
            "nwgt": int(nwgt),
            "naggrmax": int(naggrmax),
        },
    )


def _build_spi_average_weights(
    src: Grid,
    dst: Grid,
    method: Method,
    *,
    extrap: Extrap,
    extrap_value: float,
    celldim: int = 1,
    src_valid: Optional[np.ndarray] = None,
    **_ignored,
) -> Weights:
    """SPI GeoScan AVERAGE equal-count scatter (single source grid)."""
    from aether.spi_average import build_spi_average_coo

    rows, cols, wts = build_spi_average_coo(src, dst, celldim=celldim, src_valid=src_valid)
    return Weights(
        row=rows,
        col=cols,
        weight=wts,
        n_src=src.size,
        n_dst=dst.size,
        method=method.value,
        meta={
            "src": src.fingerprint(),
            "dst": dst.fingerprint(),
            "extrap": extrap.value,
            "extrap_value": extrap_value,
            "backend": "numpy_spi_average",
            "celldim": int(celldim),
        },
    )


def _build_mixt_weights(
    src: Grid,
    dst: Grid,
    method: Method,
    *,
    extrap: Extrap,
    extrap_value: float,
    nwgt: int = 0,
    naggrmax: int = NAGGRMAX_DEFAULT,
    src_valid: Optional[np.ndarray] = None,
    dst_bdy=None,
    **_ignored,
) -> Weights:
    """Resolution-adaptive aggregation + linear/cubic blend (``mixt``/``mixtbc``)."""
    import aether.aggregation as aggregation_mod
    from aether.mixt import blend_aggregation_stencil, mixt_threshold

    if method is Method.MIXTBC:
        stencil_method = Method.CUBIC
        sten_name = "cubic"
    else:
        stencil_method = Method.LINEAR
        sten_name = "linear"
    thr = mixt_threshold(method.value)

    a_row, a_col, a_w = aggregation_mod.build_aggregation_coo(
        src,
        dst,
        nwgt=nwgt,
        naggrmax=naggrmax,
        src_valid=src_valid,
        dst_bdy=dst_bdy,
    )
    sten = _build_stencil_weights(
        src, dst, stencil_method, extrap=extrap, extrap_value=extrap_value
    )
    rows, cols, wts = blend_aggregation_stencil(
        a_row,
        a_col,
        a_w,
        sten.row,
        sten.col,
        sten.weight,
        n_dst=dst.size,
        threshold=thr,
    )
    aggr_backend = aggregation_mod.last_backend
    mixt_backend = "mojo_mixt" if aggr_backend == "mojo_aggregation" else "numpy_mixt"
    return Weights(
        row=rows,
        col=cols,
        weight=wts,
        n_src=src.size,
        n_dst=dst.size,
        method=method.value,
        meta={
            "src": src.fingerprint(),
            "dst": dst.fingerprint(),
            "extrap": extrap.value,
            "extrap_value": extrap_value,
            "backend": mixt_backend,
            "nwgt": int(nwgt),
            "naggrmax": int(naggrmax),
            "mixt_threshold": int(thr),
            "stencil": sten_name,
        },
    )


def _build_proxy_agg_weights(
    src: Grid,
    dst: Grid,
    method: Method,
    *,
    extrap: Extrap,
    extrap_value: float,
    **kwargs,
) -> Weights:
    """Proxy AGG/GEOM builders (nearest/bilinear stand-ins) — not real aggregation.

    Real index-box aggregation is :func:`_build_aggregation_weights`.
    """
    return _build_proxy_weights(
        src, dst, method, extrap=extrap, extrap_value=extrap_value, **kwargs
    )


# Backward-compatible alias (prefer ``_build_proxy_agg_weights`` / ``_build_proxy_weights``).
_build_agg_weights = _build_proxy_agg_weights


def apply_weightindex(
    weights: Weights, field: np.ndarray, *, extrap_value: float = np.nan
) -> np.ndarray:
    """Apply a precomputed weight stream (georef IR_WEIGHTINDEX)."""
    return apply_weights(field, weights, extrap_value=extrap_value)


def apply_uv_weightindex(
    weights: Weights,
    uu: np.ndarray,
    vv: np.ndarray,
    *,
    extrap_value: float = np.nan,
):
    """SpMV UU/VV then cosa/sina rotate — see :mod:`aether.uv`."""
    from aether.uv import apply_uv_weightindex as _fn

    return _fn(weights, uu, vv, extrap_value=extrap_value)


def apply_uv_interpuv(
    weights: Weights,
    grid_in,
    grid_out,
    uu: np.ndarray,
    vv: np.ndarray,
    *,
    extrap_value: float = np.nan,
):
    """InterpUV path — see :mod:`aether.uv`."""
    from aether.uv import apply_uv_interpuv as _fn

    return _fn(weights, grid_in, grid_out, uu, vv, extrap_value=extrap_value)


def combine_fields(
    base: np.ndarray,
    incoming: np.ndarray,
    mode: str = "replace",
) -> np.ndarray:
    """Multi-pass combine (georef TRef_Combine)."""
    from aether.methods import Combine as C

    mode_e = C(str(mode).strip().lower())
    a = np.asarray(base, dtype=np.float64)
    b = np.asarray(incoming, dtype=np.float64)
    if mode_e is C.REPLACE:
        return b.copy()
    if mode_e is C.MIN:
        return np.fmin(a, b)
    if mode_e is C.MAX:
        return np.fmax(a, b)
    if mode_e is C.SUM:
        return a + b
    if mode_e is C.AVERAGE:
        return 0.5 * (a + b)
    raise MethodError(f"unknown combine mode: {mode}", method=str(mode))


def apply_weights(
    field: np.ndarray,
    weights: Weights,
    *,
    out_shape: Optional[Tuple[int, ...]] = None,
    extrap_value: float = np.nan,
    dtype: Optional[np.dtype] = None,
) -> np.ndarray:
    """Apply COO weights to a field.

    **Default backend is Mojo CSR** (``apply_weights_csr``) when the extension
    exports it; otherwise SciPy CSR via ``vectorized.apply_weights_vectorized``.
    Force with ``AETHER_APPLY_BACKEND=mojo|scipy``. Unknown values and Mojo
    failures fall back to SciPy with a debug log. Weight **build** Mojo gates
    are unchanged.

    Result dtype: ``dtype=`` argument, else ``AETHER_APPLY_DTYPE=float32|float64``,
    else float32 when ``field`` is float32, else float64. SpMV always uses
    float64 CSR weights and float64 accumulation (#44); the result is cast to
    the resolved dtype. Large leading dims (time × level) are applied in
    bounded RHS chunks (``AETHER_APPLY_FIELD_CHUNK``).
    """
    import logging
    import os

    from aether.vectorized import (
        apply_weights_vectorized,
        reshape_apply_out,
        resolve_apply_dtype,
    )

    apply_dt = resolve_apply_dtype(field, dtype)
    # SpMV in float64 so partition-of-unity weights stay exact (#44); cast later.
    src = np.ascontiguousarray(field, dtype=np.float64)
    leading = src.shape[:-2] if src.ndim >= 2 else ()
    flat = (
        src.reshape(-1, weights.n_src)
        if src.size
        else np.zeros((0, weights.n_src), dtype=np.float64)
    )

    if flat.shape[0] == 0:
        out_flat = np.zeros((0, weights.n_dst), dtype=apply_dt)
    else:
        # Default mojo: multi-field SpMV is ≫ SciPy; 1-field ≈ parity (A10).
        backend = os.environ.get("AETHER_APPLY_BACKEND", "mojo").strip().lower()
        out_flat = None
        if backend in {"", "mojo", "auto"}:
            try:
                from aether import _mojo

                if _mojo.available():
                    indptr, indices, data = weights.csr_buffers(np.float64)
                    out_flat = _mojo.apply_weights_csr(
                        flat,
                        indptr,
                        indices,
                        data,
                        float(extrap_value),
                    )
                elif backend == "mojo":
                    logging.getLogger(__name__).debug(
                        "AETHER_APPLY_BACKEND=mojo but Mojo unavailable; using SciPy"
                    )
            except Exception as exc:  # noqa: BLE001 — fall back to SciPy
                logging.getLogger(__name__).debug("Mojo CSR apply failed (%s); using SciPy", exc)
        elif backend not in {"scipy"}:
            logging.getLogger(__name__).debug(
                "Unknown AETHER_APPLY_BACKEND=%r; using SciPy", backend
            )
        if out_flat is None:
            out_flat = apply_weights_vectorized(
                flat,
                weights.row,
                weights.col,
                weights.weight,
                weights.n_dst,
                float(extrap_value),
                csr=weights.csr(np.float64),
                touched=weights.touched(),
                dtype=np.float64,
            )
        if np.dtype(out_flat.dtype) != apply_dt:
            out_flat = np.asarray(out_flat, dtype=apply_dt)

    return reshape_apply_out(out_flat, leading, out_shape)
