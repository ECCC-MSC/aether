"""Unit tests for GESPS listing WallTime helper."""

from __future__ import annotations

from support.gesps_listing_bench import (
    REFERENCE_OPS_WALL_S,
    ops_wall_for,
    scrape_ops_wall_times,
)


def test_reference_ops_walls_cover_all_seven():
    for k in ("wind", "pressure", "ice", "current", "i_vel", "w_temp", "salinity"):
        assert k in REFERENCE_OPS_WALL_S
        assert REFERENCE_OPS_WALL_S[k] > 0


def test_ops_wall_for_prefers_scraped():
    scraped = {"wind": 12.5}
    assert ops_wall_for("wind", scraped=scraped) == 12.5
    assert ops_wall_for("pressure", scraped=scraped) == REFERENCE_OPS_WALL_S["pressure"]
    assert ops_wall_for("wind", scraped={}, use_reference=False) is None


def test_scrape_missing_dir_returns_empty(tmp_path):
    assert scrape_ops_wall_times(listings_dir=tmp_path / "nope") == {}
