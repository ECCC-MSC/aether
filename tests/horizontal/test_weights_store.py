"""Tests for the content-addressed .aetherpack weights database (Phase 1)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from aether import (
    WEIGHT_ALGO_EPOCH,
    Grid,
    Regridder,
    WeightError,
    _mojo,
    grid_id,
    grids,
    weights_store,
)
from aether import (
    build as abuild,
)
from aether.store import (
    CURRENT_LINKNAME,
    PackReader,
    PackWriter,
    StoreCatalog,
    WeightsStore,
    algo_family_for,
    clear_default_store,
    weight_key,
    write_release,
)
from aether.weights import Weights

pytestmark = pytest.mark.h0


@pytest.fixture(autouse=True)
def _reset_default_store(monkeypatch):
    monkeypatch.delenv("AETHER_WEIGHTS_DB", raising=False)
    monkeypatch.delenv("AETHER_WEIGHTS_CACHE", raising=False)
    monkeypatch.delenv("AETHER_WEIGHTS_MISS_DIR", raising=False)
    monkeypatch.delenv("AETHER_WEIGHTS_MODE", raising=False)
    clear_default_store()
    yield
    clear_default_store()


def test_grid_id_distinguishes_stretched_z_interior():
    """Two Z grids with identical corners/min/max/shape/ig1..4 must differ."""
    lons = np.linspace(-100.0, -60.0, 20)
    lats_a = np.linspace(30.0, 60.0, 15)
    # Shift interior rows only; endpoints/min/max remain identical.
    lats_b = lats_a.copy()
    lats_b[5] += 0.35
    lats_b[9] -= 0.25
    lon2d, lat2d_a = np.meshgrid(lons, lats_a)
    _, lat2d_b = np.meshgrid(lons, lats_b)
    attrs = {"ig1": 100, "ig2": 200, "ig3": 0, "ig4": 0}
    ga = Grid(lon2d, lat2d_a, grtyp="Z", attrs=attrs)
    gb = Grid(lon2d, lat2d_b, grtyp="Z", attrs=attrs)
    assert ga.fingerprint() == gb.fingerprint()
    assert grid_id(ga) != grid_id(gb)


def test_grid_id_absorbs_tiny_float_noise():
    src = grids.global_latlon(dlon=10.0, dlat=10.0)
    noisy = Grid(
        src.lon + 1.0e-9,
        src.lat - 1.0e-9,
        grtyp=src.grtyp,
        attrs=dict(src.attrs),
        x_axis=src.x_axis,
        y_axis=src.y_axis,
    )
    assert grid_id(src) == grid_id(noisy)


def test_pack_roundtrip_csr_int32_and_mojo_parity(tmp_path: Path):
    src = grids.global_latlon(dlon=5.0, dlat=5.0)
    dst = grids.global_latlon(dlon=10.0, dlat=10.0)
    w_ref = Regridder(src, dst, method="bilinear", extrap="undef").weights
    cosa = np.linspace(0.5, 1.0, dst.size, dtype=np.float64)
    sina = np.sqrt(1.0 - cosa**2)
    w_uv = w_ref.with_uv_angles(cosa, sina)

    key, spec = weight_key(src, dst, "bilinear", extrap="undef", uv_angles=True)
    pack_path = tmp_path / "test_csr.aetherpack"
    with PackWriter(pack_path) as writer:
        entry = writer.add_weights(
            key,
            w_uv,
            algo_family=spec["algo_family"],
            algo_epoch=spec["algo_epoch"],
            meta=spec,
        )
    assert entry.kind == "csr"
    assert entry.offset % 64 == 0

    with PackReader(pack_path) as reader:
        w_loaded = reader.read_weights(key, verify_crc=True)
        assert w_loaded._csr_only is True
        indptr, indices, data = w_loaded.csr_buffers(np.float64)
        assert indptr.dtype == np.int64
        assert indices.dtype == np.int32
        assert data.dtype == np.float64
        assert w_loaded.nnz == w_ref.nnz
        np.testing.assert_array_equal(w_loaded.touched(), w_ref.touched())
        np.testing.assert_allclose(w_loaded.cosa, cosa)
        np.testing.assert_allclose(w_loaded.sina, sina)
        if reader._writable:
            assert indptr.flags["WRITEABLE"]
            assert indices.flags["WRITEABLE"]
            assert data.flags["WRITEABLE"]

        # Apply parity across SciPy and Mojo CSR (n_fields = 1, 2, 5).
        rng = np.random.default_rng(7)
        for nf in (1, 2, 5):
            field = rng.standard_normal((nf, src.ny, src.nx)).astype(np.float64)
            ref = abuild.apply_weights(field, w_ref, out_shape=dst.shape)
            got_scipy = abuild.apply_weights(field, w_loaded, out_shape=dst.shape)
            np.testing.assert_allclose(got_scipy, ref, rtol=1e-12, atol=1e-12, equal_nan=True)
            if _mojo.available():
                if not hasattr(_mojo._load(), "apply_weights_csr"):
                    _mojo._reload()
                got_mojo = _mojo.apply_weights_csr(field.reshape(nf, -1), indptr, indices, data, float("nan")).reshape(
                    nf, dst.ny, dst.nx
                )
                np.testing.assert_allclose(got_mojo, ref, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_pack_roundtrip_nearest_compact_and_grid(tmp_path: Path):
    src = grids.global_latlon(dlon=10.0, dlat=10.0)
    dst = grids.global_latlon(dlon=15.0, dlat=15.0)
    w_ref = Regridder(src, dst, method="nearest", extrap="undef").weights
    key, spec = weight_key(src, dst, "nearest", extrap="undef")
    gid = grid_id(src)

    pack_path = tmp_path / "nearest.aetherpack"
    with PackWriter(pack_path) as writer:
        e_w = writer.add_weights(key, w_ref, algo_family=spec["algo_family"], algo_epoch=spec["algo_epoch"], meta=spec)
        e_g = writer.add_grid(gid, src, aliases=["global_10"])
    assert e_w.kind == "nearest_idx"
    assert e_g.kind == "grid"

    with PackReader(pack_path) as reader:
        w_loaded = reader.read_weights(key, verify_crc=True)
        g_loaded = reader.read_grid(gid, verify_crc=True)
        assert grid_id(g_loaded) == gid
        rng = np.random.default_rng(19)
        field = rng.standard_normal((src.ny, src.nx))
        np.testing.assert_allclose(
            abuild.apply_weights(field, w_loaded, out_shape=dst.shape),
            abuild.apply_weights(field, w_ref, out_shape=dst.shape),
            equal_nan=True,
        )


def test_write_release_atomic_swap_and_hardlink(tmp_path: Path):
    src = grids.global_latlon(dlon=10.0, dlat=10.0)
    dst = grids.global_latlon(dlon=20.0, dlat=20.0)
    w = Regridder(src, dst, method="bilinear").weights
    key, spec = weight_key(src, dst, "bilinear", extrap="undef")
    spec["src_alias"] = "g10"
    spec["dst_alias"] = "g20"

    staging = tmp_path / "staging"
    p1 = staging / "pack_a.aetherpack"
    with PackWriter(p1) as writer:
        writer.add_weights(key, w, algo_family=spec["algo_family"], algo_epoch=spec["algo_epoch"], meta=spec)

    gpack = staging / "grids.aetherpack"
    with PackWriter(gpack) as gw:
        gw.add_grid(grid_id(src), src)

    db_root = tmp_path / "db"
    rel1 = write_release(db_root, [p1], release_id="r1", grids_pack=gpack)
    assert (db_root / CURRENT_LINKNAME).resolve() == rel1.resolve()

    cat = StoreCatalog(rel1)
    assert cat.lookup(key) is not None
    assert cat.lookup_alias("g10", "g20", "linear") is not None

    rel2 = write_release(db_root, [p1], release_id="r2", grids_pack=gpack)
    assert (db_root / CURRENT_LINKNAME).resolve() == rel2.resolve()
    assert (rel1 / "packs" / "pack_a.aetherpack").stat().st_ino == (rel2 / "packs" / "pack_a.aetherpack").stat().st_ino


def test_regridder_nonblocking_when_unset_or_missing(tmp_path: Path, monkeypatch):
    src = grids.global_latlon(dlon=10.0, dlat=10.0)
    dst = grids.global_latlon(dlon=20.0, dlat=20.0)
    rg1 = Regridder(src, dst, method="bilinear")
    assert rg1.weights.nnz > 0

    monkeypatch.setenv("AETHER_WEIGHTS_DB", str(tmp_path / "does_not_exist"))
    rg2 = Regridder(src, dst, method="bilinear")
    assert rg2.weights.nnz == rg1.weights.nnz


def test_regridder_hits_db_without_calling_build_weights(tmp_path: Path, monkeypatch):
    src = grids.global_latlon(dlon=10.0, dlat=10.0)
    dst = grids.global_latlon(dlon=20.0, dlat=20.0)
    w = Regridder(src, dst, method="bilinear").weights
    key, spec = weight_key(src, dst, "bilinear", extrap="undef")
    spec["src_alias"] = "src10"
    spec["dst_alias"] = "dst20"

    p = tmp_path / "stage" / "stencil.aetherpack"
    with PackWriter(p) as writer:
        writer.add_weights(key, w, algo_family=spec["algo_family"], algo_epoch=spec["algo_epoch"], meta=spec)
    db_root = tmp_path / "db"
    write_release(db_root, [p], release_id="r1")

    monkeypatch.setenv("AETHER_WEIGHTS_DB", str(db_root))
    clear_default_store()

    import aether.regridder as rg_mod

    def _fail_build(*args, **kwargs):
        raise AssertionError("build_weights must not run on DB hit")

    monkeypatch.setattr(rg_mod, "build_weights", _fail_build)
    rg = Regridder(src, dst, method="bilinear")
    assert rg.weights._csr_only is True

    # Alias load works too.
    w_alias = weights_store.load("src10", "dst20", "bilinear")
    assert w_alias.nnz == w.nnz


def test_regridder_epoch_mismatch_falls_back_silently(tmp_path: Path, monkeypatch):
    src = grids.global_latlon(dlon=10.0, dlat=10.0)
    dst = grids.global_latlon(dlon=20.0, dlat=20.0)
    w = Regridder(src, dst, method="bilinear").weights
    family = algo_family_for(src, "bilinear")
    bad_epoch = WEIGHT_ALGO_EPOCH[family] + 99
    key, spec = weight_key(src, dst, "bilinear", extrap="undef", algo_epoch=bad_epoch)
    p = tmp_path / "stage" / "stale.aetherpack"
    with PackWriter(p) as writer:
        writer.add_weights(key, w, algo_family=family, algo_epoch=bad_epoch, meta=spec)
    db_root = tmp_path / "db"
    write_release(db_root, [p], release_id="r1")

    monkeypatch.setenv("AETHER_WEIGHTS_DB", str(db_root))
    clear_default_store()
    rg = Regridder(src, dst, method="bilinear")
    assert rg.weights._csr_only is False  # rebuilt live


def test_readonly_mode_errors_on_miss(tmp_path: Path, monkeypatch):
    src = grids.global_latlon(dlon=10.0, dlat=10.0)
    dst = grids.global_latlon(dlon=20.0, dlat=20.0)
    monkeypatch.setenv("AETHER_WEIGHTS_DB", str(tmp_path / "empty_db"))
    monkeypatch.setenv("AETHER_WEIGHTS_MODE", "readonly")
    clear_default_store()
    with pytest.raises(WeightError, match="readonly"):
        Regridder(src, dst, method="bilinear")


def test_local_cache_overlay_and_miss_logging(tmp_path: Path, monkeypatch):
    src = grids.global_latlon(dlon=10.0, dlat=10.0)
    dst = grids.global_latlon(dlon=20.0, dlat=20.0)
    cache_dir = tmp_path / "cache"
    miss_dir = tmp_path / "misses"
    monkeypatch.setenv("AETHER_WEIGHTS_CACHE", str(cache_dir))
    monkeypatch.setenv("AETHER_WEIGHTS_MISS_DIR", str(miss_dir))
    clear_default_store()

    rg1 = Regridder(src, dst, method="bilinear")
    assert rg1.weights.nnz > 0
    logs = list(miss_dir.glob("*.jsonl"))
    assert len(logs) == 1
    lines = [json.loads(ln) for ln in logs[0].read_text().splitlines() if ln.strip()]
    assert len(lines) == 1
    assert lines[0]["method"] == "linear"

    # Second call hits cache (no build_weights, no duplicate miss line).
    import aether.regridder as rg_mod

    monkeypatch.setattr(
        rg_mod, "build_weights", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should hit cache"))
    )
    rg2 = Regridder(src, dst, method="bilinear")
    assert rg2.weights.nnz == rg1.weights.nnz
    assert len([ln for ln in logs[0].read_text().splitlines() if ln.strip()]) == 1

    # Unwritable miss dir must never block.
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")
    s = WeightsStore(miss_dir=blocker)
    s.record_miss("deadbeef", {"method": "linear"})


def _make_stacked_u() -> Grid:
    from aether.rpn_grids import rotated_egrid_to_lonlat

    yin_pole = (0.0, 0.0, 0.0, -90.0)
    yang_pole = (0.0, -90.0, 0.0, 0.0)
    ax = np.linspace(-25.0, 25.0, 21)
    ay = np.linspace(-15.0, 15.0, 13)
    yin_lat, yin_lon = rotated_egrid_to_lonlat(*yin_pole, ay, ax)
    yang_lat, yang_lon = rotated_egrid_to_lonlat(*yang_pole, ay, ax)
    return Grid(
        np.concatenate([yin_lon, yang_lon], axis=0),
        np.concatenate([yin_lat, yang_lat], axis=0),
        grtyp="U",
        attrs={
            "subgrids": 2,
            "yin_ny": yin_lon.shape[0],
            "yin_pole": yin_pole,
            "yang_pole": yang_pole,
        },
    )


def test_u_panel_pack_roundtrip_scalar_nan_and_uv(tmp_path: Path, monkeypatch):
    from aether.grids import u as u_mod
    from aether.grids.u import build_u_panel_cache

    u_src = _make_stacked_u()
    dst = grids.global_latlon(lon_min=-20.0, lon_max=20.0, lat_min=-12.0, lat_max=12.0, dlon=4.0, dlat=4.0)
    rg_live = Regridder(u_src, dst, method="bilinear", weights_db=False)
    cache = build_u_panel_cache(u_src, dst, "bilinear")
    key, spec = weight_key(u_src, dst, "bilinear", extrap="undef", algo_family="u_panel")

    pack_path = tmp_path / "stage" / "u_panel.aetherpack"
    with PackWriter(pack_path) as writer:
        entry = writer.add_u_panel(
            key, cache, n_src=int(u_src.size), n_dst=int(dst.size), algo_epoch=spec["algo_epoch"], meta=spec
        )
    assert entry.kind == "u_panel"
    db_root = tmp_path / "db"
    write_release(db_root, [pack_path], release_id="r1")

    monkeypatch.setenv("AETHER_WEIGHTS_DB", str(db_root))
    clear_default_store()

    def _fail_panel_build(*args, **kwargs):
        raise AssertionError("build_panel_masked_regridder must not run on u_panel DB hit")

    monkeypatch.setattr(u_mod, "build_panel_masked_regridder", _fail_panel_build)
    rg_db = Regridder(u_src, dst, method="bilinear")
    assert rg_db._yy_uv_cache is not None

    rng = np.random.default_rng(31)
    field = rng.standard_normal(u_src.shape).astype(np.float64)
    np.testing.assert_allclose(rg_db(field), rg_live(field), rtol=1e-12, atol=1e-12, equal_nan=True)

    # NaN in the Yin panel overlap zone must fall back identically to Yang.
    field_nan = field.copy()
    field_nan[: u_src.attrs["yin_ny"] // 2, :] = np.nan
    np.testing.assert_allclose(rg_db(field_nan), rg_live(field_nan), rtol=1e-12, atol=1e-12, equal_nan=True)

    uu = np.cos(np.deg2rad(u_src.lat))
    vv = np.sin(np.deg2rad(u_src.lon))
    uu_live, vv_live = rg_live.apply_uv(uu, vv)
    uu_db, vv_db = rg_db.apply_uv(uu, vv)
    np.testing.assert_allclose(uu_db, uu_live, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(vv_db, vv_live, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_u_panel_readonly_and_local_cache(tmp_path: Path, monkeypatch):
    u_src = _make_stacked_u()
    dst = grids.global_latlon(lon_min=-15.0, lon_max=15.0, lat_min=-10.0, lat_max=10.0, dlon=5.0, dlat=5.0)
    monkeypatch.setenv("AETHER_WEIGHTS_DB", str(tmp_path / "empty"))
    monkeypatch.setenv("AETHER_WEIGHTS_MODE", "readonly")
    clear_default_store()
    with pytest.raises(WeightError, match="readonly"):
        Regridder(u_src, dst, method="bilinear")

    monkeypatch.setenv("AETHER_WEIGHTS_MODE", "auto")
    monkeypatch.setenv("AETHER_WEIGHTS_CACHE", str(tmp_path / "cache"))
    clear_default_store()
    rg1 = Regridder(u_src, dst, method="bilinear")
    assert rg1._yy_uv_cache is not None
    assert list((tmp_path / "cache").rglob("*.aetherpack"))

    # Second instance hydrates from local cache without rebuilding panels.
    from aether.grids import u as u_mod

    clear_default_store()
    monkeypatch.setattr(
        u_mod,
        "build_panel_masked_regridder",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should hit local u_panel cache")),
    )
    rg2 = Regridder(u_src, dst, method="bilinear")
    assert rg2._yy_uv_cache is not None


def test_compute_weightindex_angles_matches_interpuv(tmp_path: Path):
    from aether.grids._rotated import e_analytic_axes
    from aether.rpn_grids import _ps_llfxy, rotated_egrid_to_lonlat
    from aether.uv import apply_uv_interpuv, compute_weightindex_angles

    # 1) Rotated E -> L
    ax, ay = e_analytic_axes(16, 12)
    poles = (60.0, -100.0, 0.0, -10.0)
    e_lat, e_lon = rotated_egrid_to_lonlat(*poles, ay, ax)
    e_src = Grid(
        e_lon,
        e_lat,
        grtyp="E",
        attrs={"xlat1": poles[0], "xlon1": poles[1], "xlat2": poles[2], "xlon2": poles[3]},
        x_axis=ax,
        y_axis=ay,
    )
    dst_ll = grids.global_latlon(dlon=20.0, dlat=20.0)
    cosa_e, sina_e = compute_weightindex_angles(e_src, dst_ll)
    w_e = Regridder(e_src, dst_ll, method="bilinear", weights_db=False).weights.with_uv_angles(cosa_e, sina_e)
    key_e, spec_e = weight_key(e_src, dst_ll, "bilinear", extrap="undef", uv_angles=True)
    p = tmp_path / "uv.aetherpack"
    with PackWriter(p) as writer:
        writer.add_weights(key_e, w_e, algo_family=spec_e["algo_family"], algo_epoch=spec_e["algo_epoch"], meta=spec_e)
    with PackReader(p) as reader:
        w_e_loaded = reader.read_weights(key_e)
    rg_e = Regridder(e_src, dst_ll, method="bilinear", weights=w_e_loaded, weights_db=False)
    rng = np.random.default_rng(42)
    uu_e = rng.standard_normal(e_src.shape)
    vv_e = rng.standard_normal(e_src.shape)
    uo_wi, vo_wi = rg_e.apply_uv(uu_e, vv_e, mode="auto")
    uo_ip, vo_ip = apply_uv_interpuv(w_e_loaded, e_src, dst_ll, uu_e, vv_e)
    np.testing.assert_allclose(uo_wi, uo_ip, rtol=1e-10, atol=1e-10, equal_nan=True)
    np.testing.assert_allclose(vo_wi, vo_ip, rtol=1e-10, atol=1e-10, equal_nan=True)

    # 2) Polar stereographic N -> L
    ii = np.arange(1, 22, dtype=np.float64)
    jj = np.arange(1, 22, dtype=np.float64)
    i2d, j2d = np.meshgrid(ii, jj, indexing="xy")
    n_lat, n_lon = _ps_llfxy(i2d - 11.0, j2d - 11.0, 500_000.0, 21.0, 1)
    n_src = Grid(n_lon, n_lat, grtyp="N", attrs={"ps_pi": 11.0, "ps_pj": 11.0, "ps_d60": 500_000.0, "ps_dlon": 21.0})
    n_dst = grids.global_latlon(lon_min=-120.0, lon_max=-60.0, lat_min=45.0, lat_max=75.0, dlon=10.0, dlat=10.0)
    cosa_n, sina_n = compute_weightindex_angles(n_src, n_dst)
    w_n = Regridder(n_src, n_dst, method="bilinear", weights_db=False).weights.with_uv_angles(cosa_n, sina_n)
    rg_n = Regridder(n_src, n_dst, method="bilinear", weights=w_n, weights_db=False)
    uu_n = rng.standard_normal(n_src.shape)
    vv_n = rng.standard_normal(n_src.shape)
    uo_n1, vo_n1 = rg_n.apply_uv(uu_n, vv_n, mode="auto")
    uo_n2, vo_n2 = apply_uv_interpuv(w_n, n_src, n_dst, uu_n, vv_n)
    np.testing.assert_allclose(uo_n1, uo_n2, rtol=1e-10, atol=1e-10, equal_nan=True)
    np.testing.assert_allclose(vo_n1, vo_n2, rtol=1e-10, atol=1e-10, equal_nan=True)


def test_regridder_accepts_weights_store_instance(tmp_path: Path, monkeypatch):
    src = grids.global_latlon(dlon=10.0, dlat=10.0)
    dst = grids.global_latlon(dlon=20.0, dlat=20.0)
    cache_dir = tmp_path / "app_overlay"
    store = WeightsStore.from_config(cache_override=cache_dir)
    assert store.cache_dir == cache_dir

    rg1 = Regridder(src, dst, method="bilinear", weights_db=store)
    assert rg1.weights.nnz > 0
    assert list(cache_dir.rglob("*.aetherpack"))

    import aether.regridder as rg_mod

    monkeypatch.setattr(
        rg_mod,
        "build_weights",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should hit passed store")),
    )
    rg2 = Regridder(src, dst, method="bilinear", weights_db=store)
    assert rg2.weights.nnz == rg1.weights.nnz

    # Env AETHER_WEIGHTS_CACHE takes precedence over app cache_override.
    env_cache = tmp_path / "env_overlay"
    monkeypatch.setenv("AETHER_WEIGHTS_CACHE", str(env_cache))
    store_env = WeightsStore.from_config(cache_override=cache_dir)
    assert store_env.cache_dir == env_cache
