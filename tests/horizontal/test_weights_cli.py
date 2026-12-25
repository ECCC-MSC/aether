"""End-to-end tests for ``aether-weights`` CLI and SSM profile rendering."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from aether import weights_cli
from aether.store.identity import WEIGHT_ALGO_EPOCH

pytestmark = pytest.mark.h0


def _write_matrix(path: Path) -> Path:
    matrix = {
        "methods": ["bilinear", "nearest"],
        "extrap": "undef",
        "far_gate": True,
        "sources": {
            "ll10": {
                "type": "global_latlon",
                "lon_min": -20.0,
                "lon_max": 20.0,
                "lat_min": -12.0,
                "lat_max": 12.0,
                "dlon": 5.0,
                "dlat": 4.0,
            },
            "u_tiny": {
                "type": "stacked_u",
                "ni": 15,
                "nj": 9,
                "ax_min": -20.0,
                "ax_max": 20.0,
                "ay_min": -10.0,
                "ay_max": 10.0,
                "yin_pole": [0.0, 0.0, 0.0, -90.0],
                "yang_pole": [0.0, -90.0, 0.0, 0.0],
            },
        },
        "targets": {
            "dst_ll": {
                "type": "global_latlon",
                "lon_min": -15.0,
                "lon_max": 15.0,
                "lat_min": -8.0,
                "lat_max": 8.0,
                "dlon": 5.0,
                "dlat": 4.0,
            }
        },
        "pairs": [
            {"src": "ll10", "dst": "dst_ll", "methods": ["bilinear", "nearest"]},
            {"src": "u_tiny", "dst": "dst_ll", "methods": ["bilinear"]},
        ],
    }
    path.write_text(json.dumps(matrix, indent=2), encoding="utf-8")
    return path


def test_weights_cli_build_publish_inspect_verify_and_corrupt(tmp_path: Path, capsys):
    matrix_path = _write_matrix(tmp_path / "matrix.json")
    stage = tmp_path / "stage"
    db_root = tmp_path / "db"

    assert weights_cli.main(["build", "--matrix", str(matrix_path), "--out-dir", str(stage), "--shard", "0/2"]) == 0
    assert weights_cli.main(["build", "--matrix", str(matrix_path), "--out-dir", str(stage), "--shard", "1/2"]) == 0
    assert weights_cli.main(["publish", "--stage", str(stage), "--db", str(db_root), "--release-id", "rel1"]) == 0
    assert (db_root / "current").resolve() == (db_root / "releases" / "rel1").resolve()

    capsys.readouterr()
    assert weights_cli.main(["inspect", "--db", str(db_root), "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["n_entries"] == 3
    assert summary["stale_entries"] == 0
    assert summary["by_kind"]["u_panel"] == 1
    assert summary["by_kind"]["nearest_idx"] == 1
    assert summary["by_kind"]["csr"] == 1

    assert weights_cli.main(["verify", "--db", str(db_root), "--verify-crc", "--sample", "3"]) == 0

    # Corrupt 1 byte inside an entry payload (past the 64-byte header).
    packs = sorted((db_root / "current" / "packs").glob("*.aetherpack"))
    target_pack = next(p for p in packs if p.stat().st_size > 200)
    raw = bytearray(target_pack.read_bytes())
    raw[100] ^= 0xFF
    target_pack.write_bytes(bytes(raw))
    assert weights_cli.main(["verify", "--db", str(db_root), "--verify-crc"]) != 0


def test_weights_cli_harvest_misses(tmp_path: Path):
    matrix_path = _write_matrix(tmp_path / "matrix.json")
    stage = tmp_path / "stage"
    db_root = tmp_path / "db"
    assert weights_cli.main(["build", "--matrix", str(matrix_path), "--out-dir", str(stage)]) == 0
    assert weights_cli.main(["publish", "--stage", str(stage), "--db", str(db_root), "--release-id", "r1"]) == 0

    from aether.store.catalog import StoreCatalog

    existing_key = next(iter(StoreCatalog(db_root / "current").by_key))
    miss_dir = tmp_path / "misses"
    miss_dir.mkdir()
    u1 = miss_dir / "alice.jsonl"
    u2 = miss_dir / "bob.jsonl"
    u1.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "weight_key": "hot_key",
                        "user": "alice",
                        "algo_family": "stencil",
                        "algo_epoch": WEIGHT_ALGO_EPOCH["stencil"],
                        "method": "linear",
                    }
                ),
                json.dumps(
                    {
                        "weight_key": existing_key,
                        "user": "alice",
                        "algo_family": "stencil",
                        "algo_epoch": WEIGHT_ALGO_EPOCH["stencil"],
                        "method": "linear",
                    }
                ),
                "not valid json",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    u2.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "weight_key": "hot_key",
                        "user": "bob",
                        "algo_family": "stencil",
                        "algo_epoch": WEIGHT_ALGO_EPOCH["stencil"],
                        "method": "linear",
                    }
                ),
                json.dumps(
                    {
                        "weight_key": "stale_key",
                        "user": "bob",
                        "algo_family": "stencil",
                        "algo_epoch": WEIGHT_ALGO_EPOCH["stencil"] + 99,
                        "method": "linear",
                    }
                ),
                json.dumps(
                    {
                        "weight_key": "rare_key",
                        "user": "bob",
                        "algo_family": "stencil",
                        "algo_epoch": WEIGHT_ALGO_EPOCH["stencil"],
                        "method": "cubic",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    out_json = tmp_path / "report.json"
    assert (
        weights_cli.main(
            [
                "harvest-misses",
                "--miss-dir",
                str(miss_dir),
                "--db",
                str(db_root),
                "--min-count",
                "2",
                "--out",
                str(out_json),
            ]
        )
        == 0
    )
    rows = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(rows) == 1
    assert rows[0]["weight_key"] == "hot_key"
    assert rows[0]["count"] == 2
    assert rows[0]["users"] == ["alice", "bob"]


def test_conda_recipe_template_guarded_activate_hook():
    jinja2 = pytest.importorskip("jinja2")
    recipe_dir = Path(__file__).resolve().parents[2] / "conda-recipe"
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(recipe_dir),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    tmpl = env.get_template("recipe.yaml.jinja")
    base_ctx = {
        "name": "aether",
        "version": "2026.12.4",
        "build_number": 4,
        "summary": "test",
        "homepage": "https://example.com",
        "license": "LGPL-3.0-or-later",
        "max_spec": "max ==26.8.0.dev2026111105",
        "dependencies": ["numpy >=1.26"],
    }
    clean = tmpl.render(**base_ctx, site_weights_db="", site_weights_miss_dir="")
    assert "activate.d/aether_weights.sh" not in clean

    baked = tmpl.render(
        **base_ctx,
        site_weights_db="/example/weights",
        site_weights_miss_dir="/example/misses",
    )
    assert "activate.d/aether_weights.sh" in baked
    assert "deactivate.d/aether_weights.sh" in baked
    assert '[ -d "/example/weights" ]' in baked
    assert '[ -d "/example/misses" ]' in baked
