"""H2 mathematical parity: aether vs georef (optional SSM; ``pixi run test-georef``).

Compares nearest / linear / cubic / conservative / normalized_conservative on:

* CI ``HRDPS.fstd`` / ``PSN.fstd`` / ``O.fstd`` / ``U.fstd`` → ``L.fstd``
* Synthetic L↔L identity and coarsen; synth A/B→L

Each (scenario, method) runs in a **spawned child** (libgeoref SEGV if the
parent is multi-threaded after Mojo/OpenMP and uses ``fork``). Mojo is forced
off so NumPy is the baseline.

Load stack (example)::

    . r.load.dot rpn/libs/20260316-beta/vgrid_6.9.11.1-inteloneapi-2025.1.0_rhel-9-amd64-64
    . r.load.dot rpn/libs/20260316-beta/rmn_20.1.0-b6-inteloneapi-2025.1.0_rhel-9-amd64-64
    . r.load.dot rpn/libs/20260316-beta/georef_1.6.0-inteloneapi-2025.1.0_rhel-9-amd64-64
    . r.load.dot 
    pixi run test-georef
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pytest

from aether import Regridder
from aether.grid import Grid
from aether.rpn_grids import wrap_longitude

pytestmark = pytest.mark.georef

# Tight numerical tols on finite intersection (float32 georef path).
METHOD_TOL: Dict[str, float] = {
    "nearest": 1e-3,
    "linear": 5e-3,
    "bilinear": 5e-3,
    "cubic": 1e-1,
    "conservative": 1e-2,
    "normalized_conservative": 1e-2,
}

METHOD_TOL_OVERRIDE: Dict[tuple[str, str], float] = {
    ("synth_l_coarsen", "cubic"): 1.5e-2,
    ("psn_to_l", "nearest"): 3e-2,
    ("psn_to_l", "linear"): 3e-2,
    ("psn_to_l", "bilinear"): 3e-2,
    ("psn_to_l", "cubic"): 1.5e-1,
    ("synth_a_to_l", "cubic"): 1e-1,
    # B poles + duplicate meridian → nearest can pick neighbor of georef.
    ("synth_b_to_l", "nearest"): 1e-1,
    ("synth_b_to_l", "cubic"): 1e-1,
    # ORCA tripole + KD seeds; start at psn-class product tols.
    ("o_to_l", "nearest"): 3e-2,
    ("o_to_l", "linear"): 3e-2,
    ("o_to_l", "bilinear"): 3e-2,
    ("o_to_l", "cubic"): 1.5e-1,
    # Yin-Yang panel stitch vs georef YY masks.
    ("u_to_l", "nearest"): 3e-2,
    ("u_to_l", "linear"): 3e-2,
    ("u_to_l", "bilinear"): 3e-2,
    ("u_to_l", "cubic"): 1.5e-1,
}

METHODS = list(METHOD_TOL.keys())
SCENARIOS = (
    "hrdps_to_l",
    "synth_l_identity",
    "synth_l_coarsen",
    "psn_to_l",
    "synth_a_to_l",
    "synth_b_to_l",
    "o_to_l",
    "u_to_l",
)
# UV H2: stencil InterpUV (not conservative); L/E/Z + N/S + U once Phase B/C land.
UV_METHODS = ("nearest", "linear", "bilinear")
UV_SCENARIOS = (
    "synth_l_identity",
    "synth_l_coarsen",
    "hrdps_to_l",
    "psn_to_l",
    "u_to_l",
)
UV_METHOD_TOL: Dict[str, float] = {
    "nearest": 3e-2,
    "linear": 5e-2,
    "bilinear": 5e-2,
}
UV_METHOD_TOL_OVERRIDE: Dict[tuple[str, str], float] = {
    ("hrdps_to_l", "nearest"): 8e-2,
    ("hrdps_to_l", "linear"): 1e-1,
    ("hrdps_to_l", "bilinear"): 1e-1,
    ("psn_to_l", "nearest"): 8e-2,
    ("psn_to_l", "linear"): 1e-1,
    ("psn_to_l", "bilinear"): 1e-1,
    ("u_to_l", "nearest"): 1e-1,
    ("u_to_l", "linear"): 1.5e-1,
    ("u_to_l", "bilinear"): 1.5e-1,
}
_CONSERVATIVE = frozenset({"conservative", "normalized_conservative"})
_STENCIL_ONLY = frozenset(
    {
        "hrdps_to_l",
        "psn_to_l",
        "synth_a_to_l",
        "synth_b_to_l",
        "synth_l_coarsen",
        "o_to_l",
        "u_to_l",
    }
)
# O/U BuildIndex + large mesh → full CI L can exceed the default 180s fork budget.
_FORK_TIMEOUT = {
    "o_to_l": 600.0,
    "u_to_l": 600.0,
}


def _tol_for(scenario: str, method: str) -> float:
    return METHOD_TOL_OVERRIDE.get((scenario, method), METHOD_TOL[method])


def _uv_tol_for(scenario: str, method: str) -> float:
    return UV_METHOD_TOL_OVERRIDE.get((scenario, method), UV_METHOD_TOL[method])


def _yx_from_getll(ref) -> tuple[np.ndarray, np.ndarray]:
    lat, lon = ref.getll()
    lon = wrap_longitude(np.asarray(lon, dtype=np.float64))
    lat = np.asarray(lat, dtype=np.float64)
    ni, nj = ref.shape
    if lon.shape == (ni, nj):
        return lon.T, lat.T
    return lon, lat


def _aether_z_from_hrdps(fin, rec_tt) -> Grid:
    ax_rec = next(fin.new_query(nomvar=">>"))
    ay_rec = next(fin.new_query(nomvar="^^"))
    ax = np.asarray(ax_rec.data, dtype=np.float64).reshape(-1)
    ay = np.asarray(ay_rec.data, dtype=np.float64).reshape(-1)
    return Grid.from_rpn(
        "Z",
        int(rec_tt.ni),
        int(rec_tt.nj),
        ig1=int(ax_rec.ig1),
        ig2=int(ax_rec.ig2),
        ig3=int(ax_rec.ig3),
        ig4=int(ax_rec.ig4),
        ax=ax,
        ay=ay,
    )


def _aether_l_from_grid_rec(refout, grid_rec) -> Grid:
    lon_d, lat_d = _yx_from_getll(refout)
    if np.allclose(lon_d[0, :], lon_d[-1, :], atol=1e-5) and np.allclose(
        lat_d[:, 0], lat_d[:, -1], atol=1e-5
    ):
        return Grid(
            lon_d,
            lat_d,
            grtyp="L",
            x_axis=lon_d[0, :].copy(),
            y_axis=lat_d[:, 0].copy(),
            attrs={
                "ig1": int(grid_rec.ig1),
                "ig2": int(grid_rec.ig2),
                "ig3": int(grid_rec.ig3),
                "ig4": int(grid_rec.ig4),
                "ni": int(grid_rec.ni),
                "nj": int(grid_rec.nj),
            },
        )
    return Grid(lon_d, lat_d, grtyp="Y")


def _aether_from_ref_rec(ref, rec) -> Grid:
    """Build aether Grid from georef getll + record grtyp (U/N/A/G/…)."""
    from support.georef_oracle import aether_grid_from_georef

    g = aether_grid_from_georef(ref)
    grtyp = str(rec.grtyp).strip().upper() or g.grtyp
    if grtyp in {"N", "S"}:
        return Grid.from_rpn(
            grtyp,
            int(rec.ni),
            int(rec.nj),
            ig1=int(rec.ig1),
            ig2=int(rec.ig2),
            ig3=int(rec.ig3),
            ig4=int(rec.ig4),
        )
    if grtyp in {"A", "G"}:
        return Grid.from_rpn(grtyp, int(rec.ni), int(rec.nj))
    return g


def _disable_mojo() -> None:
    """Force NumPy weight build in H2 forks (stable georef oracle baseline).

    H0 already covers Mojo↔NumPy COO build and Mojo CSR apply. For an ad-hoc
    product-path smoke, skip this patch or set ``AETHER_BUILD_BACKEND=mojo``.
    """
    import aether._mojo as _mojo

    _mojo.available = lambda: False  # type: ignore[method-assign]


def _parity_once(scenario: str, method: str) -> Dict[str, Any]:
    """Run one aether↔georef compare; return DiffReport as a dict."""
    from support.georef_oracle import (
        aether_l_from_params,
        ci_grid,
        georef_regrid,
        import_georef,
        make_synth_ag_to_l,
        make_synth_l_pair,
        open_georef_pair,
        require_georef,
    )
    from support.parity_harness import compare_fields, smooth_field

    require_georef()
    import_georef()
    _disable_mojo()

    if method in _CONSERVATIVE and scenario in _STENCIL_ONLY:
        raise RuntimeError(
            f"SKIP_METHOD: conservative not exercised on {scenario} "
            "(stencil-only / non-L/A/B src or georef src≠dst L reject)"
        )

    if scenario == "hrdps_to_l":
        src_fst = ci_grid("HRDPS.fstd")
        dst_fst = ci_grid("L.fstd")
        refin, refout, rec_in, grid_rec, fin, _fgrid = open_georef_pair(
            src_fst, dst_fst, src_nomvar="TT"
        )
        src = _aether_z_from_hrdps(fin, rec_in)
        dst = _aether_l_from_grid_rec(refout, grid_rec)
    elif scenario in ("synth_l_identity", "synth_l_coarsen"):
        src_fst, dst_fst, params = make_synth_l_pair(
            identity=(scenario == "synth_l_identity")
        )
        refin, refout, _rec_in, _grid_rec, _fin, _fgrid = open_georef_pair(
            src_fst, dst_fst, src_prefer_grid=True
        )
        src = aether_l_from_params(
            int(params["ni"]),
            int(params["nj"]),
            float(params["lat0"]),
            float(params["lon0"]),
            float(params["dlat"]),
            float(params["dlon"]),
        )
        dst = aether_l_from_params(
            int(params["dst_ni"]),
            int(params["dst_nj"]),
            float(params["dst_lat0"]),
            float(params["dst_lon0"]),
            float(params["dst_dlat"]),
            float(params["dst_dlon"]),
        )
    elif scenario == "psn_to_l":
        src_fst = ci_grid("PSN.fstd")
        dst_fst = ci_grid("L.fstd")
        refin, refout, rec_in, grid_rec, _fin, _fgrid = open_georef_pair(
            src_fst, dst_fst, src_prefer_grid=True
        )
        src = _aether_from_ref_rec(refin, rec_in)
        dst = _aether_l_from_grid_rec(refout, grid_rec)
    elif scenario == "synth_a_to_l":
        src_fst, dst_fst, params = make_synth_ag_to_l(grtyp="A")
        refin, refout, rec_in, grid_rec, _fin, _fgrid = open_georef_pair(
            src_fst, dst_fst, src_prefer_grid=True
        )
        src = Grid.from_rpn("A", int(params["ni"]), int(params["nj"]))
        dst = _aether_l_from_grid_rec(refout, grid_rec)
    elif scenario == "synth_b_to_l":
        src_fst, dst_fst, params = make_synth_ag_to_l(grtyp="B")
        refin, refout, rec_in, grid_rec, _fin, _fgrid = open_georef_pair(
            src_fst, dst_fst, src_prefer_grid=True
        )
        src = Grid.from_rpn("B", int(params["ni"]), int(params["nj"]))
        dst = _aether_l_from_grid_rec(refout, grid_rec)
    elif scenario == "o_to_l":
        from aether.fst_io import grid_from_o_fst

        src_fst = ci_grid("O.fstd")
        dst_fst = ci_grid("L.fstd")
        refin, refout, rec_in, grid_rec, _fin, _fgrid = open_georef_pair(
            src_fst, dst_fst, src_prefer_grid=True
        )
        src = grid_from_o_fst(src_fst)
        dst = _aether_l_from_grid_rec(refout, grid_rec)
    elif scenario == "u_to_l":
        src_fst = ci_grid("U.fstd")
        dst_fst = ci_grid("L.fstd")
        try:
            refin, refout, rec_in, grid_rec, _fin, _fgrid = open_georef_pair(
                src_fst, dst_fst, src_prefer_grid=True
            )
        except StopIteration:
            refin, refout, rec_in, grid_rec, _fin, _fgrid = open_georef_pair(
                src_fst, dst_fst
            )
        lon_u, lat_u = _yx_from_getll(refin)
        if lon_u.ndim != 2 or lon_u.shape[0] < 2 or lon_u.shape[0] % 2 != 0:
            raise RuntimeError(
                f"U getll shape {lon_u.shape} not even-panel stacked (nj, ni)"
            )
        yin_ny = lon_u.shape[0] // 2
        yin = Grid(lon_u[:yin_ny], lat_u[:yin_ny], grtyp="Y")
        yang = Grid(lon_u[yin_ny:], lat_u[yin_ny:], grtyp="Y")
        dst = _aether_l_from_grid_rec(refout, grid_rec)
        field_yx = smooth_field(lon_u, lat_u)
        field_ni_nj = np.asfortranarray(field_yx.T.astype(np.float32))
        aether_out = Regridder.from_yin_yang(
            yin, yang, dst, method=method, extrap="value"
        )(field_yx)
        zout = georef_regrid(refin, refout, field_ni_nj, method=method)
        ni_d, nj_d = refout.shape
        geo_yx = zout.T if zout.shape == (ni_d, nj_d) else np.asarray(zout)
        report = compare_fields(aether_out, geo_yx, halo=2)
        return {
            "max_abs": report.max_abs,
            "rmse": report.rmse,
            "mean_abs": report.mean_abs,
            "n_finite": report.n_finite,
            "n_disagree_nan": report.n_disagree_nan,
            "n_interior": report.n_interior,
            "finite_agree_frac": report.finite_agree_frac,
            "scenario": scenario,
            "method": method,
        }
    else:
        raise ValueError(f"unknown scenario {scenario!r}")

    field_yx = smooth_field(src.lon, src.lat)
    field_ni_nj = np.asfortranarray(field_yx.T.astype(np.float32))

    aether_out = Regridder(src, dst, method=method, extrap="value")(field_yx)
    zout = georef_regrid(refin, refout, field_ni_nj, method=method)
    ni_d, nj_d = refout.shape
    geo_yx = zout.T if zout.shape == (ni_d, nj_d) else np.asarray(zout)

    report = compare_fields(aether_out, geo_yx, halo=2)
    return {
        "max_abs": report.max_abs,
        "rmse": report.rmse,
        "mean_abs": report.mean_abs,
        "n_finite": report.n_finite,
        "n_disagree_nan": report.n_disagree_nan,
        "n_interior": report.n_interior,
        "finite_agree_frac": report.finite_agree_frac,
        "scenario": scenario,
        "method": method,
    }


def _parity_once_safe(scenario: str, method: str) -> Dict[str, Any]:
    """Wrapper that turns intentional skips into a tagged dict."""
    try:
        return _parity_once(scenario, method)
    except RuntimeError as exc:
        if str(exc).startswith("SKIP_METHOD:"):
            return {
                "skipped": True,
                "reason": str(exc),
                "scenario": scenario,
                "method": method,
            }
        raise


def _u_yin_yang_from_fst(src_fst) -> tuple:
    """Yin/yang panels with rotated poles from ``U.fstd`` via boreal-io."""
    from boreal.io import open_fst

    from aether.fst_io import pick_open_dataset
    from aether.gallery import _grid_from_ops_ds

    ds = pick_open_dataset(open_fst(str(src_fst)))
    gu = _grid_from_ops_ds(ds, path=src_fst)
    if "yin_ny" not in gu.attrs or "yin_pole" not in gu.attrs:
        raise RuntimeError("SKIP_METHOD: U.fstd missing yin_ny / yin_pole")
    yin_ny = int(gu.attrs["yin_ny"])
    yin_pole = tuple(float(v) for v in gu.attrs["yin_pole"])
    yang_pole = tuple(float(v) for v in gu.attrs["yang_pole"])
    yin = Grid(
        gu.lon[:yin_ny],
        gu.lat[:yin_ny],
        grtyp="Y",
        attrs={
            "panel_pole": yin_pole,
            "yin_pole": yin_pole,
            "xlat1": yin_pole[0],
            "xlon1": yin_pole[1],
            "xlat2": yin_pole[2],
            "xlon2": yin_pole[3],
            "grref": "E",
        },
    )
    yang = Grid(
        gu.lon[yin_ny:],
        gu.lat[yin_ny:],
        grtyp="Y",
        attrs={
            "panel_pole": yang_pole,
            "yang_pole": yang_pole,
            "xlat1": yang_pole[0],
            "xlon1": yang_pole[1],
            "xlat2": yang_pole[2],
            "xlon2": yang_pole[3],
            "grref": "E",
        },
    )
    return yin, yang, gu.lon, gu.lat


def _parity_uv_once(scenario: str, method: str) -> Dict[str, Any]:
    """aether ``apply_uv`` vs georef ``InterpUV`` on analytic wind."""
    from support.georef_oracle import (
        aether_l_from_params,
        ci_grid,
        georef_interpuv,
        import_georef,
        make_synth_l_pair,
        open_georef_pair,
        require_georef,
    )
    from support.parity_harness import analytic_wind, compare_fields

    require_georef()
    import_georef()
    _disable_mojo()

    if scenario in ("synth_l_identity", "synth_l_coarsen"):
        src_fst, dst_fst, params = make_synth_l_pair(
            identity=(scenario == "synth_l_identity")
        )
        refin, refout, _rec_in, _grid_rec, _fin, _fgrid = open_georef_pair(
            src_fst, dst_fst, src_prefer_grid=True
        )
        src = aether_l_from_params(
            int(params["ni"]),
            int(params["nj"]),
            float(params["lat0"]),
            float(params["lon0"]),
            float(params["dlat"]),
            float(params["dlon"]),
        )
        dst = aether_l_from_params(
            int(params["dst_ni"]),
            int(params["dst_nj"]),
            float(params["dst_lat0"]),
            float(params["dst_lon0"]),
            float(params["dst_dlat"]),
            float(params["dst_dlon"]),
        )
        uu, vv = analytic_wind(src)
        rg = Regridder(src, dst, method=method, extrap="value")
        a_uu, a_vv = rg.apply_uv(uu, vv, mode="interpuv")
    elif scenario == "hrdps_to_l":
        src_fst = ci_grid("HRDPS.fstd")
        dst_fst = ci_grid("L.fstd")
        refin, refout, rec_in, grid_rec, fin, _fgrid = open_georef_pair(
            src_fst, dst_fst, src_nomvar="TT"
        )
        src = _aether_z_from_hrdps(fin, rec_in)
        dst = _aether_l_from_grid_rec(refout, grid_rec)
        uu, vv = analytic_wind(src)
        rg = Regridder(src, dst, method=method, extrap="value")
        a_uu, a_vv = rg.apply_uv(uu, vv, mode="interpuv")
    elif scenario == "psn_to_l":
        src_fst = ci_grid("PSN.fstd")
        dst_fst = ci_grid("L.fstd")
        refin, refout, rec_in, grid_rec, _fin, _fgrid = open_georef_pair(
            src_fst, dst_fst, src_prefer_grid=True
        )
        src = _aether_from_ref_rec(refin, rec_in)
        dst = _aether_l_from_grid_rec(refout, grid_rec)
        uu, vv = analytic_wind(src)
        rg = Regridder(src, dst, method=method, extrap="value")
        a_uu, a_vv = rg.apply_uv(uu, vv, mode="interpuv")
    elif scenario == "u_to_l":
        if method == "bilinear":
            # georef 1.6.0 InterpYYUV SEGV on CI U.fstd with IR_LINEAR via
            # bilinear alias in some process states; nearest/linear H2 cover U UV.
            raise RuntimeError(
                "SKIP_METHOD: georef InterpYYUV bilinear SEGV on CI U.fstd"
            )
        src_fst = ci_grid("U.fstd")
        dst_fst = ci_grid("L.fstd")
        try:
            refin, refout, _rec_in, grid_rec, _fin, _fgrid = open_georef_pair(
                src_fst, dst_fst, src_prefer_grid=True
            )
        except StopIteration:
            refin, refout, _rec_in, grid_rec, _fin, _fgrid = open_georef_pair(
                src_fst, dst_fst
            )
        yin, yang, lon_u, lat_u = _u_yin_yang_from_fst(src_fst)
        dst = _aether_l_from_grid_rec(refout, grid_rec)
        uu_y, vv_y = analytic_wind(yin)
        uu_a, vv_a = analytic_wind(yang)
        uu = np.concatenate([uu_y, uu_a], axis=0)
        vv = np.concatenate([vv_y, vv_a], axis=0)
        rg = Regridder.from_yin_yang(yin, yang, dst, method=method, extrap="value")
        a_uu, a_vv = rg.apply_uv(uu, vv, mode="interpuv")
        # georef expects stacked (ni, nj=2*panel) Fortran layout from getll shape
        uu_ni_nj = np.asfortranarray(uu.T.astype(np.float32))
        vv_ni_nj = np.asfortranarray(vv.T.astype(np.float32))
        g_uu, g_vv = georef_interpuv(refin, refout, uu_ni_nj, vv_ni_nj, method=method)
        ni_d, nj_d = refout.shape
        geo_uu = g_uu.T if g_uu.shape == (ni_d, nj_d) else np.asarray(g_uu)
        geo_vv = g_vv.T if g_vv.shape == (ni_d, nj_d) else np.asarray(g_vv)
        ru = compare_fields(a_uu, geo_uu, halo=2)
        rv = compare_fields(a_vv, geo_vv, halo=2)
        return {
            "max_abs": max(ru.max_abs, rv.max_abs),
            "rmse": max(ru.rmse, rv.rmse),
            "mean_abs": max(ru.mean_abs, rv.mean_abs),
            "n_finite": min(ru.n_finite, rv.n_finite),
            "n_disagree_nan": max(ru.n_disagree_nan, rv.n_disagree_nan),
            "n_interior": ru.n_interior,
            "finite_agree_frac": min(ru.finite_agree_frac, rv.finite_agree_frac),
            "scenario": scenario,
            "method": method,
        }
    else:
        raise ValueError(f"unknown UV scenario {scenario!r}")

    uu_ni_nj = np.asfortranarray(uu.T.astype(np.float32))
    vv_ni_nj = np.asfortranarray(vv.T.astype(np.float32))
    g_uu, g_vv = georef_interpuv(refin, refout, uu_ni_nj, vv_ni_nj, method=method)
    ni_d, nj_d = refout.shape
    geo_uu = g_uu.T if g_uu.shape == (ni_d, nj_d) else np.asarray(g_uu)
    geo_vv = g_vv.T if g_vv.shape == (ni_d, nj_d) else np.asarray(g_vv)
    ru = compare_fields(a_uu, geo_uu, halo=2)
    rv = compare_fields(a_vv, geo_vv, halo=2)
    return {
        "max_abs": max(ru.max_abs, rv.max_abs),
        "rmse": max(ru.rmse, rv.rmse),
        "mean_abs": max(ru.mean_abs, rv.mean_abs),
        "n_finite": min(ru.n_finite, rv.n_finite),
        "n_disagree_nan": max(ru.n_disagree_nan, rv.n_disagree_nan),
        "n_interior": ru.n_interior,
        "finite_agree_frac": min(ru.finite_agree_frac, rv.finite_agree_frac),
        "scenario": scenario,
        "method": method,
    }


def _parity_uv_once_safe(scenario: str, method: str) -> Dict[str, Any]:
    try:
        return _parity_uv_once(scenario, method)
    except RuntimeError as exc:
        if str(exc).startswith("SKIP_METHOD:"):
            return {
                "skipped": True,
                "reason": str(exc),
                "scenario": scenario,
                "method": method,
            }
        raise


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("method", METHODS)
def test_georef_field_parity(scenario, method):
    """Same analytic field through aether and georef; tight max|Δ|."""
    from support.georef_oracle import require_georef
    from support.parity_harness import DiffReport, assert_near, run_in_fork

    require_georef()
    payload = run_in_fork(
        _parity_once_safe,
        scenario,
        method,
        timeout=_FORK_TIMEOUT.get(scenario, 180.0),
    )
    if payload.get("skipped"):
        pytest.skip(payload["reason"])
    report = DiffReport(
        max_abs=float(payload["max_abs"]),
        rmse=float(payload["rmse"]),
        mean_abs=float(payload["mean_abs"]),
        n_finite=int(payload["n_finite"]),
        n_disagree_nan=int(payload["n_disagree_nan"]),
        n_interior=int(payload["n_interior"]),
        finite_agree_frac=float(payload["finite_agree_frac"]),
    )
    assert_near(
        report,
        max_abs=_tol_for(scenario, method),
        min_finite_agree=0.99 if scenario.startswith("synth_l") else 0.0,
        method=method,
        scenario=scenario,
    )


@pytest.mark.parametrize("scenario", UV_SCENARIOS)
@pytest.mark.parametrize("method", UV_METHODS)
def test_georef_uv_field_parity(scenario, method):
    """Analytic wind through aether apply_uv vs georef InterpUV."""
    from support.georef_oracle import require_georef
    from support.parity_harness import DiffReport, assert_near, run_in_fork

    require_georef()
    payload = run_in_fork(
        _parity_uv_once_safe,
        scenario,
        method,
        timeout=_FORK_TIMEOUT.get(scenario, 180.0),
    )
    if payload.get("skipped"):
        pytest.skip(payload["reason"])
    report = DiffReport(
        max_abs=float(payload["max_abs"]),
        rmse=float(payload["rmse"]),
        mean_abs=float(payload["mean_abs"]),
        n_finite=int(payload["n_finite"]),
        n_disagree_nan=int(payload["n_disagree_nan"]),
        n_interior=int(payload["n_interior"]),
        finite_agree_frac=float(payload["finite_agree_frac"]),
    )
    assert_near(
        report,
        max_abs=_uv_tol_for(scenario, method),
        min_finite_agree=0.99 if scenario.startswith("synth_l") else 0.0,
        min_finite=20,
        method=method,
        scenario=f"uv:{scenario}",
    )


def test_georef_import_shim_and_ir_map():
    from support.georef_oracle import (
        AETHER_TO_GEOREF_IR,
        georef_interp_code,
        import_georef,
        require_georef,
    )

    require_georef()
    g = import_georef()
    assert hasattr(g, "GeoRef")
    assert int(g.RefInterpR.IR_NEAREST) == 1
    assert int(g.RefInterpR.IR_LINEAR) == 2
    assert int(g.RefInterpR.IR_CUBIC) == 3
    assert int(g.RefInterpR.IR_CONSERVATIVE) == 5
    assert georef_interp_code("bilinear") == int(g.RefInterpR.IR_LINEAR)
    for name in (
        "nearest",
        "linear",
        "cubic",
        "conservative",
        "normalized_conservative",
    ):
        assert name in AETHER_TO_GEOREF_IR


def test_synth_l_fst_roundtrip():
    """Temp L GRID FST opens in georef and matches aether axes."""
    from support.georef_oracle import (
        aether_l_from_params,
        import_georef,
        make_synth_l_pair,
        open_georef_pair,
        require_georef,
    )

    require_georef()
    import_georef()
    src_fst, _dst, params = make_synth_l_pair(identity=True)
    refin, _refout, _rec, _grid, _fin, _fgrid = open_georef_pair(
        src_fst, src_fst, src_prefer_grid=True
    )
    lon_g, lat_g = _yx_from_getll(refin)
    src = aether_l_from_params(
        int(params["ni"]),
        int(params["nj"]),
        float(params["lat0"]),
        float(params["lon0"]),
        float(params["dlat"]),
        float(params["dlon"]),
    )
    np.testing.assert_allclose(src.lon, lon_g, atol=1e-4)
    np.testing.assert_allclose(src.lat, lat_g, atol=1e-4)
