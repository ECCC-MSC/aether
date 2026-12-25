"""Regrid HTML gallery tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from aether.gallery import (
    _configure_gallery_backends,
    default_gdps_jobs,
    slugify,
    write_gallery_html,
)
from aether.site_config import get as site_get
from aether.site_config import join as site_join

pytestmark = pytest.mark.h0


def test_slugify_and_html_writer(tmp_path):
    keys = ["gdps_g1/TT/bilinear/L1deg", "gdps_g1/TT/nearest/L2deg", "pending/job"]
    latest = {
        keys[0]: {
            "key": keys[0],
            "status": "ok",
            "png": f"panels/{slugify(keys[0])}.png",
            "method": "bilinear",
            "var": "TT",
        },
        keys[1]: {
            "key": keys[1],
            "status": "error",
            "error": "boom",
            "method": "nearest",
        },
    }
    panels = tmp_path / "panels"
    panels.mkdir()
    (panels / f"{slugify(keys[0])}.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    html = write_gallery_html(tmp_path / "index.html", keys=keys, latest=latest, ncols=2)
    text = html.read_text(encoding="utf-8")
    assert "aether regrid gallery" in text
    assert "data-filter=" in text
    assert "ok" in text and "lacune" in text and "pending" in text
    assert keys[0] in text


def test_gallery_uses_production_mojo_defaults(monkeypatch):
    monkeypatch.delenv("AETHER_APPLY_BACKEND", raising=False)
    monkeypatch.delenv("AETHER_BUILD_BACKEND", raising=False)
    _configure_gallery_backends()
    assert os.environ["AETHER_APPLY_BACKEND"] == "mojo"
    assert os.environ["AETHER_BUILD_BACKEND"] == "auto"

    monkeypatch.setenv("AETHER_APPLY_BACKEND", "scipy")
    monkeypatch.setenv("AETHER_BUILD_BACKEND", "numpy")
    _configure_gallery_backends()
    assert os.environ["AETHER_APPLY_BACKEND"] == "scipy"
    assert os.environ["AETHER_BUILD_BACKEND"] == "numpy"


def test_default_gdps_jobs_shape():
    jobs = default_gdps_jobs(methods=("bilinear",), dest_specs=({"id": "L1deg", "dlon": 1, "dlat": 1},))
    assert len(jobs) == 1
    assert jobs[0]["key"] == "gdps_g1/TT/bilinear/L1deg"


def test_default_cross_jobs_shape():
    from aether.gallery import default_cross_jobs, default_synthetic_cross_jobs

    jobs = default_cross_jobs(methods=("bilinear",))
    keys = {j["key"] for j in jobs}
    assert "ops/U_to_Z/bilinear" in keys
    assert "ops/Z_to_U/bilinear" in keys
    assert "ops/U_to_L/bilinear" in keys
    assert "ops/Z_to_L/bilinear" in keys

    syn = default_synthetic_cross_jobs(methods=("bilinear",))
    assert "cross/E_to_L/bilinear" in {j["key"] for j in syn}


def test_default_type_matrix_jobs_shape():
    from aether.gallery import default_type_matrix_jobs
    from aether.ops_catalog import TYPE_REP_IDS

    jobs = default_type_matrix_jobs(methods=("bilinear",))
    n = len(TYPE_REP_IDS)
    assert len(jobs) == n * (n - 1)
    keys = {j["key"] for j in jobs}
    assert "types/U_global_to_L_global/bilinear" in keys
    assert "types/U_global_to_Z_regional/bilinear" in keys
    assert "types/L_global_to_L_global/bilinear" not in keys
    # subset
    sub = default_type_matrix_jobs(methods=("bilinear",), type_ids=("U_global", "L_global", "Z_global"))
    assert len(sub) == 6
    assert {j["src_type"] for j in sub} == {"U_global", "L_global", "Z_global"}


def test_type_rep_cache_opens_once(monkeypatch, tmp_path):
    """Same path/nomvar: one FST open fills both field and grid_only roles."""
    import numpy as np

    from aether.gallery import (
        _TYPE_REP_CACHE,
        _clear_type_rep_cache,
        _get_type_rep_field,
        _get_type_rep_grid_only,
        _pool_init,
        _preload_type_rep_seed,
    )
    from aether.grid import Grid

    _clear_type_rep_cache()
    opens = {"n": 0}

    lon = np.linspace(-10.0, 10.0, 8)
    lat = np.linspace(40.0, 50.0, 6)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    field = np.ones_like(lon2d, dtype=np.float64)

    class _Da:
        ndim = 2
        shape = field.shape
        attrs: dict = {"nomvar": "PN"}  # noqa: RUF012

        @property
        def values(self):
            return field

    class _Ds:
        attrs = {"grtyp": "G"}  # noqa: RUF012
        data_vars = {"PN": _Da()}  # noqa: RUF012
        sizes = {}  # noqa: RUF012

        def __getitem__(self, name):
            return self.data_vars[name]

    def fake_open(path, nomvar, *, prefer_grtyp=None):
        opens["n"] += 1
        return _Ds()

    def fake_grid_from_ops_ds(ds, *, path=None):
        return Grid(lon2d, lat2d, grtyp="G", attrs={})

    # Patch where matrix looks up names (from .io import …).
    monkeypatch.setattr("aether.gallery.matrix._open_ops_dataset", fake_open)
    monkeypatch.setattr("aether.gallery.matrix._grid_from_ops_ds", fake_grid_from_ops_ds)
    monkeypatch.setattr("aether.gallery.matrix._pick_field_var", lambda ds, nomvar: "PN")
    monkeypatch.setattr("aether.gallery.matrix._field2d", lambda ds, var: field.copy())

    fst = tmp_path / "g.fst"
    fst.write_bytes(b"x")
    rep = {
        "id": "G_global",
        "grtyp": "G",
        "kind": "fst",
        "nomvar": "PN",
        "path": fst,
        "product_key": "test/g",
        "source": "test",
    }

    g1, f1, v1, _ = _get_type_rep_field(rep)
    g2, mask, _ = _get_type_rep_grid_only(rep)
    g3, f3, v3, _ = _get_type_rep_field(rep)
    assert opens["n"] == 1
    assert v1 == "PN" and v3 == "PN"
    assert g1 is g2 is g3
    assert mask is not None and mask.shape == field.shape
    np.testing.assert_array_equal(f1, field)

    # Seed path: pool_init restores cache without re-opening.
    seed = dict(_TYPE_REP_CACHE)
    _clear_type_rep_cache()
    assert not _TYPE_REP_CACHE
    _pool_init(seed)
    opens["n"] = 0
    _get_type_rep_field(rep)
    assert opens["n"] == 0

    _clear_type_rep_cache()
    seed2 = _preload_type_rep_seed({"G_global": rep, "L_global": {}})
    assert seed2
    assert opens["n"] == 1


def test_type_rep_cache_synthetic_no_open(monkeypatch):
    from aether.gallery import (
        _clear_type_rep_cache,
        _get_type_rep_field,
        _get_type_rep_grid_only,
    )

    _clear_type_rep_cache()
    opens = {"n": 0}

    def boom(*_a, **_k):
        opens["n"] += 1
        raise AssertionError("should not open FST for synthetic")

    monkeypatch.setattr("aether.gallery.matrix._open_ops_dataset", boom)
    rep = {
        "id": "L_global",
        "grtyp": "L",
        "kind": "synthetic",
        "nomvar": "analytic",
        "path": None,
        "product_key": "synthetic",
        "source": "synthetic",
    }
    _get_type_rep_field(rep)
    grid, mask, _ = _get_type_rep_grid_only(rep)
    assert opens["n"] == 0
    assert mask is None
    assert grid.grtyp == "L"


def test_type_matrix_worker_payload_roundtrip(tmp_path):
    """Serial type-matrix job path."""
    from aether.gallery import _type_job_worker

    reps = {
        "L_global": {
            "id": "L_global",
            "grtyp": "L",
            "extent": "global",
            "kind": "synthetic",
            "product_key": "aether.grids.global_latlon",
            "nomvar": "analytic",
            "path": None,
            "source": "synthetic",
        }
    }
    job = {
        "key": "types/L_global_to_Z_global/bilinear",
        "kind": "L_global_to_Z_global",
        "method": "bilinear",
        "src_type": "L_global",
        "dst_type": "Z_global",
    }
    panels = tmp_path / "panels"
    weights = tmp_path / "weights"
    panels.mkdir()
    weights.mkdir()
    rec = _type_job_worker(
        {
            "job": job,
            "panels_dir": str(panels),
            "weights_dir": str(weights),
            "reps": reps,
        }
    )
    assert rec["status"] == "error"
    assert "missing type rep" in str(rec.get("error", "")).lower() or "Z_global" in str(rec.get("error", ""))


def test_write_type_coverage_matrix(tmp_path):
    from aether.coverage_cli import write_type_coverage_matrix
    from aether.gallery import slugify

    ids = ("U_global", "L_global", "Z_global")
    panels = tmp_path / "panels"
    weights = tmp_path / "weights"
    panels.mkdir()
    weights.mkdir()
    key = "types/U_global_to_L_global/bilinear"
    slug = slugify(key)
    (panels / f"{slug}.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (weights / f"{slug}.parquet").write_bytes(b"PAR1")
    latest = {key: {"key": key, "status": "ok"}}
    err_key = "types/L_global_to_Z_global/bilinear"
    latest[err_key] = {"key": err_key, "status": "error", "error": "boom"}

    md = write_type_coverage_matrix(
        tmp_path / "types.md",
        type_ids=ids,
        latest=latest,
        panels_dir=panels,
        weights_dir=weights,
    )
    text = md.read_text(encoding="utf-8")
    assert "type×type" in text or "type" in text
    assert "[x]" in text
    assert "[!]" in text
    assert "—" in text


def test_synthetic_gallery_smoke(tmp_path):
    pytest.importorskip("matplotlib")
    from aether.gallery import gallery_synthetic_smoke

    result = gallery_synthetic_smoke(tmp_path / "gal", methods=("bilinear",), force=True)
    html = Path(result["html"])
    text = html.read_text(encoding="utf-8")
    assert html.is_file()
    assert "synth/L20/bilinear" in text
    assert "cross/E_to_L/bilinear" in text
    assert "cross/U_to_L/bilinear" in text
    assert len(list((tmp_path / "gal" / "panels").glob("*.png"))) == 5


@pytest.mark.site7
def test_ops_catalog_picks_u_and_z():
    if not Path(site_get("ops_suites_root") or ".cmc-no-site-root").is_dir():
        pytest.skip(".cmc-no-site-root")
    pytest.importorskip("boreal.io")
    from aether.ops_catalog import pick_ops_pair

    src, dst = pick_ops_pair("U", "Z")
    assert src["grtyp"] == "U" and dst["grtyp"] == "Z"
    assert Path(src["path"]).is_file() and Path(dst["path"]).is_file()
    assert src["nomvar"] == dst["nomvar"]


@pytest.mark.site7
def test_type_rep_l_global_and_matrix_smoke(tmp_path):
    """Synthetic L_global always works; one U→L type job if site7 U resolves."""
    if not Path(site_get("ops_suites_root") or ".cmc-no-site-root").is_dir():
        pytest.skip(".cmc-no-site-root")
    pytest.importorskip("boreal.io")
    pytest.importorskip("matplotlib")

    from aether.gallery import gallery_type_matrix
    from aether.ops_catalog import pick_type_rep

    lg = pick_type_rep("L_global")
    assert lg["kind"] == "synthetic" and lg["path"] is None

    try:
        pick_type_rep("U_global")
        ids = ("U_global", "L_global")
    except FileNotFoundError:
        ids = ("L_global", "A_global")
        try:
            pick_type_rep("A_global")
        except FileNotFoundError:
            pytest.skip("no resolvable type reps on site7")

    out = tmp_path / "types_gal"
    result = gallery_type_matrix(
        out,
        methods=("bilinear",),
        type_ids=ids,
        force=True,
        coverage_md=out / "coverage.md",
    )
    assert result["failed"] == 0
    assert result["rendered"] >= 1
    assert Path(result["html"]).is_file()
    assert Path(result["coverage_md"]).is_file()
    assert "[x]" in Path(result["coverage_md"]).read_text(encoding="utf-8")
    assert list((out / "panels").glob("types__*.png"))
    assert list((out / "weights").glob("types__*.parquet"))


@pytest.mark.site7
def test_gdps_gallery_site7(tmp_path):
    if not Path(site_get("ops_suites_root") or ".cmc-no-site-root").is_dir():
        pytest.skip(".cmc-no-site-root")
    pytest.importorskip("boreal.io")
    pytest.importorskip("matplotlib")

    from aether.gallery import find_gdps_pres, gallery_gdps_regrids

    files = find_gdps_pres(limit=1)
    if not files:
        pytest.skip("no GDPS g1 prog/pres files found")

    # Keep the site7 run short: bilinear @ 2° only (full matrix via CLI)
    jobs = default_gdps_jobs(
        methods=("bilinear",),
        dest_specs=({"id": "L2deg", "dlon": 2.0, "dlat": 2.0},),
    )
    out = tmp_path / "regrid_gallery"
    result = gallery_gdps_regrids(
        out,
        fst_paths=files,
        jobs=jobs,
        force=True,
        also_legacy_png=False,
    )
    assert result["failed"] == 0
    assert result["rendered"] >= 1
    assert Path(result["html"]).is_file()
    pngs = list((out / "panels").glob("*.png"))
    assert pngs, "expected at least one triptych panel"
