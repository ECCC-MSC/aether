"""ECMWF GRIB → ETA: unit tests + optional site7/live smokes."""

from __future__ import annotations

import importlib.util
import subprocess
import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "ecmwf_grib_to_eta.py"

GRIB_HYBRID = Path(os.environ.get("ECMWF_GRIB_HYBRID", ".ecmwf-no-site-root"))
GRIB_SURFACE = Path(os.environ.get("ECMWF_GRIB_SURFACE", ".ecmwf-no-site-root"))
ETA = Path(".cmc-no-site-root")


def _load_script_mod():
    spec = importlib.util.spec_from_file_location("ecmwf_grib_to_eta", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def eg():
    if not SCRIPT.is_file():
        pytest.skip("ecmwf_grib_to_eta.py missing")
    return _load_script_mod()


def test_apply_fill_value_keeps_nan_by_default(eg):
    vals = np.array([[1.0, np.nan], [2.0, np.nan]], dtype=np.float32)
    out = eg.apply_fill_value(vals, None)
    assert np.isnan(out).sum() == 2
    assert out[0, 0] == 1.0


def test_apply_fill_value_replaces_when_set(eg):
    vals = np.array([[1.0, np.nan], [np.inf, 2.0]], dtype=np.float32)
    out = eg.apply_fill_value(vals, -999.0)
    assert np.isfinite(out).all()
    assert out[0, 1] == -999.0
    assert out[1, 0] == -999.0


def test_resolve_include_exclude(eg, monkeypatch):
    discovered = [
        ("t", "hybrid"),
        ("u", "hybrid"),
        ("v", "hybrid"),
        ("2t", "surface"),
        ("tp", "surface"),
    ]
    monkeypatch.setattr(eg, "discover_short_names", lambda _p: discovered)

    specs = eg.resolve_field_specs(
        "dummy.grib",
        vars_arg="all",
        include="t,2t,tp",
        exclude="tp",
    )
    assert [s.short_name for s in specs] == ["t", "2t"]
    assert specs[0].is_hybrid
    assert not specs[1].is_hybrid
    assert specs[1].nomvar == "TT"


def test_resolve_vars_all_default(eg, monkeypatch):
    discovered = [("t", "hybrid"), ("q", "hybrid"), ("2t", "surface")]
    monkeypatch.setattr(eg, "discover_short_names", lambda _p: discovered)
    specs = eg.resolve_field_specs("dummy.grib", vars_arg="all")
    assert [s.short_name for s in specs] == ["t", "q", "2t"]


def test_resolve_vars_and_include_conflict(eg, monkeypatch):
    monkeypatch.setattr(eg, "discover_short_names", lambda _p: [("t", "hybrid"), ("u", "hybrid")])
    with pytest.raises(SystemExit, match="either --include or --vars"):
        eg.resolve_field_specs(
            "dummy.grib",
            vars_arg="t,u",
            include="t",
        )


def test_resolve_exclude_all_errors(eg, monkeypatch):
    monkeypatch.setattr(eg, "discover_short_names", lambda _p: [("t", "hybrid"), ("u", "hybrid")])
    with pytest.raises(SystemExit, match="no shortNames left"):
        eg.resolve_field_specs("dummy.grib", vars_arg="all", exclude="t,u")


def test_resolve_unknown_short_name(eg, monkeypatch):
    monkeypatch.setattr(eg, "discover_short_names", lambda _p: [("t", "hybrid")])
    with pytest.raises(SystemExit, match="not in GRIB"):
        eg.resolve_field_specs("dummy.grib", vars_arg="zz")


def test_synthesize_surface_nomvar(eg, monkeypatch):
    discovered = [("tp", "surface")]
    monkeypatch.setattr(eg, "discover_short_names", lambda _p: discovered)
    monkeypatch.setattr(eg, "_grib_units_for_short_name", lambda *_a, **_k: "m")
    specs = eg.resolve_field_specs("dummy.grib", vars_arg="all")
    assert len(specs) == 1
    assert specs[0].short_name == "tp"
    assert specs[0].nomvar == "TP"
    assert specs[0].synthesized
    assert specs[0].type_of_level == "surface"


def test_pack_level_cube_optional_fill(eg):
    import xarray as xr

    ny, nx, nz = 2, 3, 2
    tmpl = xr.DataArray(
        np.zeros((1, nz, ny, nx), dtype=np.float32),
        dims=("time", "vertical", "rlat", "rlon"),
    )
    cube = np.full((ny, nx, nz), np.nan, dtype=np.float32)
    cube[0, 0, 0] = 1.0
    kept = eg._pack_level_cube(tmpl, cube, fill_value=None)
    assert np.isnan(kept).sum() == ny * nx * nz - 1
    filled = eg._pack_level_cube(tmpl, cube, fill_value=-999.0)
    assert np.isfinite(filled).all()
    assert filled[0, 0, 0, 0] == 1.0
    assert filled[0, 1, 0, 0] == -999.0


@pytest.mark.site7
@pytest.mark.live
def test_ecmwf_grib_to_eta_geometry(tmp_path: Path) -> None:
    if not GRIB_HYBRID.is_file() or not ETA.is_file():
        pytest.skip("ECMWF GRIB or GDPS G0 ETA path unavailable")
    if not SCRIPT.is_file():
        pytest.skip("ecmwf_grib_to_eta.py missing")

    out = tmp_path / "ecmwf_tt_eta_smoke.std"
    weights = tmp_path / "ecmwf_ll_to_g0.parquet"
    cmd = [
        sys.executable,
        str(SCRIPT),
        "--grib",
        str(GRIB_HYBRID),
        "--eta-ref",
        str(ETA),
        "--output",
        str(out),
        "--weights",
        str(weights),
        "--max-levels",
        "2",
        "--max-dst-levels",
        "4",
        "--no-reuse-weights",
        "--fill-value",
        "-999",
    ]
    proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True)
    if proc.returncode != 0:
        pytest.fail(f"script rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
    assert out.is_file()

    from tests.support.grib_eta_geometry import compare_fst_geometry

    report = compare_fst_geometry(out, ETA)
    assert report.ok, report.messages


@pytest.mark.site7
@pytest.mark.live
def test_ecmwf_surface_grib_to_eta_smoke(tmp_path: Path) -> None:
    """T2D surface-only GRIB: discover all shortNames, horizontal remap, keep NaNs."""
    if not GRIB_SURFACE.is_file() or not ETA.is_file():
        pytest.skip("ECMWF surface GRIB or GDPS G0 ETA path unavailable")
    if not SCRIPT.is_file():
        pytest.skip("ecmwf_grib_to_eta.py missing")

    out = tmp_path / "ecmwf_sfc_smoke.std"
    weights = tmp_path / "ecmwf_ll_to_g0_sfc.parquet"
    cmd = [
        sys.executable,
        str(SCRIPT),
        "--grib",
        str(GRIB_SURFACE),
        "--eta-ref",
        str(ETA),
        "--output",
        str(out),
        "--weights",
        str(weights),
        "--include",
        "2t,10u,10v",
        "--no-reuse-weights",
        "--no-compare",
    ]
    proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True)
    if proc.returncode != 0:
        pytest.fail(f"script rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
    assert out.is_file()
    assert "keeping" in proc.stdout or "NaN" in proc.stdout or out.stat().st_size > 0
