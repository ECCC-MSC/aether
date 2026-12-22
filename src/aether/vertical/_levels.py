"""vgrid-faithful pressure / height cubes (M3 + M3b vcodes).

Pressure: Pa / ln(Pa) matching ``Cvgd_levels_8`` / ``Cvgd_levels_2ref_8``.
Height: meters. Layout ``(n_ij, n_lev)`` C-contiguous float64.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from aether.errors import MethodError

_PRESSURE_VCODES = frozenset({2001, 1001, 1002, 5001, 5002, 5005, 5100})
_HEIGHT_VCODES = frozenset({4001, 21001, 21002})
_SUPPORTED = _PRESSURE_VCODES | _HEIGHT_VCODES
# 1002/5001 share 1001 formula (linear A+B·P0 in Pa; HY 5001 from boreal-io);
# 5002 shares 5005 formula (vgrid BODY_*).
_MBAR_PER_PASCAL = 0.01
_LOG_MBAR_PER_PASCAL = float(np.log(_MBAR_PER_PASCAL))
_HYB_SURFACE_TOL = 1.0e-6


def select_ab_numpy(
    ip1: np.ndarray,
    *,
    ip1_m: np.ndarray,
    a_m: np.ndarray,
    b_m: np.ndarray,
    ip1_t: Optional[np.ndarray] = None,
    a_t: Optional[np.ndarray] = None,
    b_t: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Resolve A/B for each ip1: momentum table first, else thermo."""
    a, b, _c = select_abc_numpy(
        ip1,
        ip1_m=ip1_m,
        a_m=a_m,
        b_m=b_m,
        c_m=np.zeros_like(a_m, dtype=np.float64),
        ip1_t=ip1_t,
        a_t=a_t,
        b_t=b_t,
        c_t=None if a_t is None else np.zeros_like(a_t, dtype=np.float64),
    )
    return a, b


def select_abc_numpy(
    ip1: np.ndarray,
    *,
    ip1_m: np.ndarray,
    a_m: np.ndarray,
    b_m: np.ndarray,
    c_m: np.ndarray,
    ip1_t: Optional[np.ndarray] = None,
    a_t: Optional[np.ndarray] = None,
    b_t: Optional[np.ndarray] = None,
    c_t: Optional[np.ndarray] = None,
    ip1_w: Optional[np.ndarray] = None,
    a_w: Optional[np.ndarray] = None,
    b_w: Optional[np.ndarray] = None,
    c_w: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resolve A/B/C for each ip1: momentum, then thermo, then vertical-velocity."""
    ip1 = np.asarray(ip1, dtype=np.int64).reshape(-1)
    ip1_m = np.asarray(ip1_m, dtype=np.int64).reshape(-1)
    a_m = np.asarray(a_m, dtype=np.float64).reshape(-1)
    b_m = np.asarray(b_m, dtype=np.float64).reshape(-1)
    c_m = np.asarray(c_m, dtype=np.float64).reshape(-1)
    if not (a_m.size == b_m.size == c_m.size == ip1_m.size):
        raise ValueError("ip1_m / a_m / b_m / c_m length mismatch")
    a_out = np.empty(ip1.size, dtype=np.float64)
    b_out = np.empty(ip1.size, dtype=np.float64)
    c_out = np.empty(ip1.size, dtype=np.float64)
    m_index = {int(v): i for i, v in enumerate(ip1_m.tolist())}
    t_index = None
    w_index = None
    if ip1_t is not None:
        ip1_t = np.asarray(ip1_t, dtype=np.int64).reshape(-1)
        a_t = np.asarray(a_t, dtype=np.float64).reshape(-1)
        b_t = np.asarray(b_t, dtype=np.float64).reshape(-1)
        c_t = np.asarray(c_t, dtype=np.float64).reshape(-1)
        if not (a_t.size == b_t.size == c_t.size == ip1_t.size):
            raise ValueError("ip1_t / a_t / b_t / c_t length mismatch")
        t_index = {int(v): i for i, v in enumerate(ip1_t.tolist())}
    if ip1_w is not None:
        ip1_w = np.asarray(ip1_w, dtype=np.int64).reshape(-1)
        a_w = np.asarray(a_w, dtype=np.float64).reshape(-1)
        b_w = np.asarray(b_w, dtype=np.float64).reshape(-1)
        c_w = np.asarray(c_w, dtype=np.float64).reshape(-1)
        if not (a_w.size == b_w.size == c_w.size == ip1_w.size):
            raise ValueError("ip1_w / a_w / b_w / c_w length mismatch")
        w_index = {int(v): i for i, v in enumerate(ip1_w.tolist())}
    for k, code in enumerate(ip1.tolist()):
        if code in m_index:
            i = m_index[code]
            a_out[k], b_out[k], c_out[k] = a_m[i], b_m[i], c_m[i]
        elif t_index is not None and code in t_index:
            i = t_index[code]
            a_out[k], b_out[k], c_out[k] = a_t[i], b_t[i], c_t[i]
        elif w_index is not None and code in w_index:
            i = w_index[code]
            a_out[k], b_out[k], c_out[k] = a_w[i], b_w[i], c_w[i]
        else:
            raise ValueError(f"cannot find ip1 {code} in vgrid tables")
    return a_out, b_out, c_out


def _as_col(
    field: Optional[np.ndarray], n_ij: int, *, required: bool, name: str
) -> Optional[np.ndarray]:
    if field is None:
        if required:
            raise ValueError(f"{name} is required for this vcode")
        return None
    arr = np.asarray(field, dtype=np.float64).reshape(-1)
    if arr.size == 1 and n_ij > 1:
        arr = np.broadcast_to(arr, (n_ij,)).copy()
    if arr.size != n_ij:
        raise ValueError(f"{name} length {arr.size} != n_ij {n_ij}")
    return np.ascontiguousarray(arr)


def _surface_force_mask(
    n_lev: int,
    *,
    ip1: Optional[np.ndarray],
    hyb: Optional[np.ndarray],
    kind: Optional[np.ndarray],
    mode: str = "pressure",
) -> np.ndarray:
    """Surface-force mask.

    pressure (5005/5100): |hyb-1| < tol and kind==5
    height (21001/21002): |hyb| < tol and kind==21
    """
    mask = np.zeros(n_lev, dtype=bool)
    if hyb is not None and kind is not None:
        hyb_a = np.asarray(hyb, dtype=np.float64).reshape(-1)
        kind_a = np.asarray(kind, dtype=np.int64).reshape(-1)
        if hyb_a.size != n_lev or kind_a.size != n_lev:
            raise ValueError("hyb/kind length must equal n_lev")
        if mode == "height":
            mask = (np.abs(hyb_a) < _HYB_SURFACE_TOL) & (kind_a == 21)
        else:
            mask = (np.abs(hyb_a - 1.0) < _HYB_SURFACE_TOL) & (kind_a == 5)
        return mask
    if ip1 is None:
        return mask
    try:
        from aether.vertical._convip import ip1_to_hyb_kind

        ip1_a = np.asarray(ip1, dtype=np.int64).reshape(-1)
        if ip1_a.size != n_lev:
            raise ValueError("ip1 length must equal n_lev")
        for k, code in enumerate(ip1_a.tolist()):
            h, kd = ip1_to_hyb_kind(int(code))
            if mode == "height":
                if abs(h) < _HYB_SURFACE_TOL and kd == 21:
                    mask[k] = True
            elif abs(h - 1.0) < _HYB_SURFACE_TOL and kd == 5:
                mask[k] = True
    except Exception:
        pass
    return mask


def levels_numpy(
    vcode: int,
    *,
    a: np.ndarray,
    b: Optional[np.ndarray] = None,
    c: Optional[np.ndarray] = None,
    p0: Optional[np.ndarray] = None,
    p0_ls: Optional[np.ndarray] = None,
    pref: Optional[float] = None,
    in_log: bool = True,
    ip1: Optional[np.ndarray] = None,
    hyb: Optional[np.ndarray] = None,
    kind: Optional[np.ndarray] = None,
    n_ij: Optional[int] = None,
    ref_namel: Optional[str] = None,
) -> np.ndarray:
    """Build ``(n_ij, n_lev)`` cube for supported vcodes."""
    vcode = int(vcode)
    if vcode not in _SUPPORTED:
        raise MethodError(
            "unsupported vertical vcode",
            method=str(vcode),
        )
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    n_lev = int(a.size)
    if n_lev < 1:
        raise ValueError("a must have at least one level")
    if n_ij is None:
        if p0 is None:
            n_ij = 1
        else:
            n_ij = max(int(np.asarray(p0).size), 1)
    n_ij = int(n_ij)
    if n_ij < 1:
        raise ValueError("n_ij must be >= 1")

    out = np.empty((n_ij, n_lev), dtype=np.float64)

    if vcode == 4001:
        if in_log:
            raise MethodError("vcode 4001 is height; in_log must be False", method="4001")
        for k in range(n_lev):
            out[:, k] = float(a[k])
        return out

    if vcode == 2001:
        for k in range(n_lev):
            lvl = float(a[k])
            out[:, k] = float(np.log(lvl)) if in_log else lvl
        return out

    if b is None:
        raise ValueError(f"b coefficients required for vcode {vcode}")
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if b.size != n_lev:
        raise ValueError("a / b length mismatch")

    if vcode in (1001, 1002, 5001):
        p0_a = _as_col(p0, n_ij, required=True, name="p0")
        assert p0_a is not None
        # A is already in Pa. The old max(|A|)<2000 → ×100 heuristic is gone
        # (aether-spec v1_5001_refused stays an audit drift; units are explicit).
        a_work = a
        for k in range(n_lev):
            lvl = float(a_work[k]) + float(b[k]) * p0_a
            if in_log:
                # sigma = 0 (top) → P = 0 → ln P = -inf, as Cvgd_levels_8.
                with np.errstate(divide="ignore"):
                    out[:, k] = np.log(lvl)
            else:
                out[:, k] = lvl
        return out

    if vcode in (5002, 5005):
        p0_a = _as_col(p0, n_ij, required=True, name="p0")
        assert p0_a is not None
        if pref is None or float(pref) <= 0.0:
            raise ValueError(f"pref > 0 required for vcode {vcode}")
        s = np.log(p0_a / float(pref))
        for k in range(n_lev):
            lvl = float(a[k]) + float(b[k]) * s
            out[:, k] = lvl if in_log else np.exp(lvl)
        if not in_log:
            force = _surface_force_mask(
                n_lev, ip1=ip1, hyb=hyb, kind=kind, mode="pressure"
            )
            for k in np.flatnonzero(force):
                out[:, int(k)] = p0_a
        return out

    if vcode == 5100:
        if c is None:
            raise ValueError("c coefficients required for vcode 5100")
        c = np.asarray(c, dtype=np.float64).reshape(-1)
        if c.size != n_lev:
            raise ValueError("a / b / c length mismatch")
        p0_a = _as_col(p0, n_ij, required=True, name="p0")
        # v2_5100_missing_sfc_ls: a missing large-scale surface is an error.
        # Callers that want the P0 fallback pass p0_ls=p0 themselves.
        p0ls = _as_col(p0_ls, n_ij, required=False, name="p0_ls")
        if p0ls is None:
            raise ValueError("5100 requires two surface fields")
        assert p0_a is not None and p0ls is not None
        if pref is None or float(pref) <= 0.0:
            raise ValueError("pref > 0 required for vcode 5100")
        s = np.log(p0_a / float(pref))
        sl = np.log(p0ls / float(pref))
        for k in range(n_lev):
            lvl = float(a[k]) + float(b[k]) * s + float(c[k]) * sl
            out[:, k] = lvl if in_log else np.exp(lvl)
        if not in_log:
            force = _surface_force_mask(
                n_lev, ip1=ip1, hyb=hyb, kind=kind, mode="pressure"
            )
            for k in np.flatnonzero(force):
                out[:, int(k)] = p0_a
        return out

    # 21001 / 21002 height
    if in_log:
        raise MethodError(
            f"vcode {vcode} is height; in_log must be False",
            method=str(vcode),
        )
    if c is None:
        raise ValueError(f"c coefficients required for vcode {vcode}")
    c = np.asarray(c, dtype=np.float64).reshape(-1)
    if c.size != n_lev:
        raise ValueError("a / b / c length mismatch")
    zs = _as_col(p0, n_ij, required=True, name="p0 (surface height)")
    assert zs is not None
    zls = _as_col(p0_ls, n_ij, required=False, name="p0_ls")
    # v2_21001_mels_missing: a non-blank ref_namel (MELS) cannot copy the
    # first surface. A blank name is the agreeing copy path.
    name_l = "" if ref_namel is None else str(ref_namel).strip()
    if zls is None:
        if vcode == 21001 and name_l:
            raise ValueError("sfc_ls is required")
        zls = zs
    for k in range(n_lev):
        out[:, k] = float(a[k]) + float(b[k]) * zs + float(c[k]) * zls
    force = _surface_force_mask(n_lev, ip1=ip1, hyb=hyb, kind=kind, mode="height")
    for k in np.flatnonzero(force):
        out[:, int(k)] = zs
    return out


def levels_visint_lnp_mb_numpy(
    vcode: int,
    *,
    a: np.ndarray,
    b: Optional[np.ndarray] = None,
    c: Optional[np.ndarray] = None,
    p0_mb: Optional[np.ndarray] = None,
    p0_ls_mb: Optional[np.ndarray] = None,
    pref: Optional[float] = None,
    in_log: bool = True,
    ip1: Optional[np.ndarray] = None,
    hyb: Optional[np.ndarray] = None,
    kind: Optional[np.ndarray] = None,
    n_ij: Optional[int] = None,
) -> np.ndarray:
    """ezinterpv ``N_VertGridGetLnP`` units: P0 in mb → Pa; lnP shifted to ln(mb)."""
    vcode = int(vcode)
    if vcode in _HEIGHT_VCODES:
        raise MethodError(
            "levels_visint_lnp_mb is for pressure vcodes only",
            method=str(vcode),
        )
    p0_pa = None
    if p0_mb is not None:
        p0_pa = np.asarray(p0_mb, dtype=np.float64) / _MBAR_PER_PASCAL
    p0ls_pa = None
    if p0_ls_mb is not None:
        p0ls_pa = np.asarray(p0_ls_mb, dtype=np.float64) / _MBAR_PER_PASCAL
    cube = levels_numpy(
        vcode,
        a=a,
        b=b,
        c=c,
        p0=p0_pa,
        p0_ls=p0ls_pa,
        pref=pref,
        in_log=in_log,
        ip1=ip1,
        hyb=hyb,
        kind=kind,
        n_ij=n_ij,
    )
    if in_log:
        return cube + _LOG_MBAR_PER_PASCAL
    return cube * _MBAR_PER_PASCAL
