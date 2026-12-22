"""Field-diff helpers and fork runner for aether↔georef parity tests."""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np


@dataclass(frozen=True)
class DiffReport:
    """Interior-masked comparison of two remapped fields."""

    max_abs: float
    rmse: float
    mean_abs: float
    n_finite: int
    n_disagree_nan: int
    n_interior: int
    finite_agree_frac: float
    pearson_r: float = float("nan")
    max_abs_over_std: float = float("nan")
    gold_std: float = float("nan")

    def summary(self, *, method: str = "", scenario: str = "") -> str:
        bits = []
        if scenario:
            bits.append(f"scenario={scenario}")
        if method:
            bits.append(f"method={method}")
        bits.extend(
            [
                f"max|Δ|={self.max_abs:.6g}",
                f"rmse={self.rmse:.6g}",
                f"mean|Δ|={self.mean_abs:.6g}",
                f"n_finite={self.n_finite}",
                f"nan_disagree={self.n_disagree_nan}",
                f"finite_agree={self.finite_agree_frac:.4f}",
            ]
        )
        if np.isfinite(self.pearson_r):
            bits.append(f"r={self.pearson_r:.6g}")
        if np.isfinite(self.max_abs_over_std):
            bits.append(f"max|Δ|/σ={self.max_abs_over_std:.6g}")
        return " ".join(bits)


def smooth_field(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Shared analytic field for parity (yx layout)."""
    return np.cos(np.deg2rad(lat)) * np.sin(np.deg2rad(lon))


def analytic_wind(grid) -> tuple:
    """Analytic grid UU/VV: smooth EN wind → speed/dir → ``wd2uv`` on ``grid``.

    Matches Q5 H2 convention (georef interpuv of product-like wind on src).
    """
    from aether.uv import uv2wd, wd2uv

    lon = np.asarray(grid.lon, dtype=np.float64)
    lat = np.asarray(grid.lat, dtype=np.float64)
    u_en = smooth_field(lon, lat)
    v_en = np.cos(np.deg2rad(lon)) * np.sin(np.deg2rad(lat))
    # EN components → meteorological speed/direction (L-basis), then grid UV
    from aether.grid import Grid as _Grid

    g_en = _Grid(lon, lat, grtyp="L")
    spd, direction = uv2wd(g_en, u_en, v_en, lat, lon)
    return wd2uv(grid, spd, direction, lat, lon)


def compare_fields(
    aether: np.ndarray,
    georef: np.ndarray,
    *,
    halo: int = 2,
) -> DiffReport:
    """Compare two (ny, nx) fields on the interior finite intersection.

    Mask agreement is the fraction of *georef-finite* interior cells that are
    also finite in aether (aether may fill more under ``extrap=value``).
    """
    a = np.asarray(aether, dtype=np.float64)
    b = np.asarray(georef, dtype=np.float64)
    if a.shape != b.shape:
        raise AssertionError(f"shape mismatch aether{a.shape} vs georef{b.shape}")

    interior = np.ones(a.shape, dtype=bool)
    if halo > 0 and a.shape[0] > 2 * halo:
        interior[:halo, :] = False
        interior[-halo:, :] = False
    if halo > 0 and a.shape[1] > 2 * halo:
        interior[:, :halo] = False
        interior[:, -halo:] = False

    n_interior = int(interior.sum())
    a_fin = np.isfinite(a)
    b_fin = np.isfinite(b)
    # Cells where georef is finite but aether is not (coverage hole)
    geo_fin_int = interior & b_fin
    n_geo_fin = int(geo_fin_int.sum())
    disagree = geo_fin_int & ~a_fin
    both = interior & a_fin & b_fin
    n_finite = int(both.sum())
    if n_finite == 0:
        return DiffReport(
            max_abs=float("inf"),
            rmse=float("inf"),
            mean_abs=float("inf"),
            n_finite=0,
            n_disagree_nan=int(disagree.sum()),
            n_interior=n_interior,
            finite_agree_frac=0.0,
        )

    av = a[both]
    bv = b[both]
    diff = av - bv
    max_abs = float(np.max(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    mean_abs = float(np.mean(np.abs(diff)))
    finite_agree_frac = (
        float((geo_fin_int & a_fin).sum()) / float(n_geo_fin) if n_geo_fin else 1.0
    )
    gold_std = float(np.std(bv))
    max_over = max_abs / gold_std if gold_std > 0.0 else float("nan")
    if n_finite >= 2 and gold_std > 0.0 and float(np.std(av)) > 0.0:
        pearson_r = float(np.corrcoef(av, bv)[0, 1])
    else:
        pearson_r = float("nan")
    return DiffReport(
        max_abs=max_abs,
        rmse=rmse,
        mean_abs=mean_abs,
        n_finite=n_finite,
        n_disagree_nan=int(disagree.sum()),
        n_interior=n_interior,
        finite_agree_frac=finite_agree_frac,
        pearson_r=pearson_r,
        max_abs_over_std=max_over,
        gold_std=gold_std,
    )


def assert_near(
    report: DiffReport,
    *,
    max_abs: float,
    rmse: Optional[float] = None,
    min_finite_agree: float = 0.99,
    min_finite: int = 50,
    method: str = "",
    scenario: str = "",
) -> None:
    """Assert DiffReport against tolerances; include metrics on failure."""
    msg = report.summary(method=method, scenario=scenario)
    if report.n_finite < min_finite:
        raise AssertionError(f"too few finite cells: {msg}")
    if report.finite_agree_frac < min_finite_agree:
        raise AssertionError(
            f"finite/NaN mask agreement {report.finite_agree_frac:.4f} "
            f"< {min_finite_agree}: {msg}"
        )
    if report.max_abs > max_abs:
        raise AssertionError(f"max|Δ| {report.max_abs:.6g} > {max_abs}: {msg}")
    if rmse is not None and report.rmse > rmse:
        raise AssertionError(f"rmse {report.rmse:.6g} > {rmse}: {msg}")


def _subprocess_worker(fn: Callable[..., Any], args: tuple, result_q: Any) -> None:
    """Top-level target so ``spawn`` can pickle it."""
    try:
        result_q.put(("ok", fn(*args)))
    except BaseException as exc:  # noqa: BLE001 — ferry to parent
        result_q.put(("err", f"{type(exc).__name__}: {exc}"))


def run_in_fork(fn: Callable[..., Any], *args: Any, timeout: float = 180.0) -> Any:
    """Run ``fn(*args)`` in a fresh subprocess; re-raise child failures in the parent.

    Uses **spawn** (not fork): the pytest parent is often multi-threaded after
    importing Mojo / OpenMP, and forking then SEGVs in libgeoref children
    (especially FST scenarios). Spawn also isolates sticky georef state so a
    second ``interp`` in the parent cannot poison the child.
    """
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    proc = ctx.Process(target=_subprocess_worker, args=(fn, args, q))
    proc.start()
    proc.join(timeout=timeout)
    if proc.is_alive():
        proc.terminate()
        proc.join(5)
        raise TimeoutError(f"subprocess {getattr(fn, '__name__', fn)} timed out")
    if proc.exitcode != 0:
        raise RuntimeError(
            f"subprocess {getattr(fn, '__name__', fn)} exited {proc.exitcode} "
            "(libgeoref SEGV / bad child exit)"
        )
    status, payload = q.get(timeout=5)
    if status != "ok":
        raise AssertionError(payload)
    return payload
