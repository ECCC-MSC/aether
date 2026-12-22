"""cstintrp uwgdir Fortran weight round-trip."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from aether.cstintrp_weights import (
    parse_wgt_filename,
    read_cstintrp_wgt,
    write_cstintrp_wgt,
)
from aether.grid import Grid
from aether.regridder import Regridder
from aether.weights import Weights

pytestmark = pytest.mark.h0


def test_parse_wgt_filename_yy_and_orca():
    yy = parse_wgt_filename(
        "wgt_U_39172_97738_1_0_1249_834_O_1001_1002_1003_0_4322_3606_1_1"
    )
    assert yy["src_ni"] == 1249 and yy["src_nj"] == 834
    assert yy["dst_ni"] == 4322 and yy["dst_nj"] == 3606
    assert yy["panel"] == 1
    assert yy.get("prefix") == "wgt"
    orca = parse_wgt_filename(
        "wgta_O_1001_1002_1003_0_1442_1021_O_1001_1002_1003_0_4322_3606_10081245_1_1"
    )
    assert orca["src_ni"] == 1442 and orca["src_nj"] == 1021
    assert orca["dst_ni"] == 4322 and orca["dst_nj"] == 3606
    assert orca["ip1"] == 10081245
    assert orca["panel"] == 1


def test_cstintrp_wgt_roundtrip_apply(tmp_path: Path):
    src_ni, src_nj = 4, 3
    dst_ni, dst_nj = 4, 3
    n_src = src_ni * src_nj
    n_dst = dst_ni * dst_nj
    # Identity COO
    rows = np.arange(n_dst, dtype=np.int64)
    cols = np.arange(n_src, dtype=np.int64)
    w = Weights(
        row=rows,
        col=cols,
        weight=np.ones(n_dst, dtype=np.float64),
        n_src=n_src,
        n_dst=n_dst,
        method="mixt",
    )
    path = tmp_path / "wgt_U_0_0_0_0_4_3_O_0_0_0_0_4_3_1_1"
    write_cstintrp_wgt(
        path, w, src_ni=src_ni, src_nj=src_nj, dst_ni=dst_ni, dst_nj=dst_nj
    )
    w2 = read_cstintrp_wgt(
        path, src_ni=src_ni, src_nj=src_nj, dst_ni=dst_ni, dst_nj=dst_nj
    )
    lon = np.linspace(0.0, 3.0, src_ni)
    lat = np.linspace(0.0, 2.0, src_nj)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    g = Grid(lon2d, lat2d, grtyp="L", x_axis=lon, y_axis=lat)
    field = np.arange(n_src, dtype=np.float64).reshape(src_nj, src_ni)
    rg = Regridder(g, g, method="nearest", weights=w2, extrap="undef")
    out = np.asarray(rg(field))
    np.testing.assert_allclose(out, field)


def test_uwgdir_yy_cache_inject(tmp_path: Path):
    from aether.cstintrp_weights import load_yy_uv_cache_from_uwgdir
    from aether.uv import YyUvCache, apply_uv_interpuv_yy

    lon = np.linspace(0.0, 6.0, 4)
    lat = np.linspace(0.0, 4.0, 3)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    yin = Grid(lon2d, lat2d, grtyp="Y", x_axis=lon, y_axis=lat)
    yang = Grid(lon2d + 20.0, lat2d, grtyp="Y", x_axis=lon + 20.0, y_axis=lat)
    dst = Grid(lon2d, lat2d, grtyp="L", x_axis=lon, y_axis=lat)
    stacked = Grid(
        np.concatenate([yin.lon, yang.lon], axis=0),
        np.concatenate([yin.lat, yang.lat], axis=0),
        grtyp="U",
        attrs={"yin_ny": yin.ny, "subgrids": 2},
    )
    n_src = yin.nx * yin.ny
    n_dst = dst.nx * dst.ny
    ident = Weights(
        row=np.arange(n_dst, dtype=np.int64),
        col=np.arange(n_src, dtype=np.int64),
        weight=np.ones(n_dst),
        n_src=n_src,
        n_dst=n_dst,
        method="nearest",
    )
    write_cstintrp_wgt(
        tmp_path / f"wgt_U_0_0_0_0_{yin.nx}_{yin.ny}_O_0_0_0_0_{dst.nx}_{dst.ny}_1_1",
        ident,
        src_ni=yin.nx,
        src_nj=yin.ny,
        dst_ni=dst.nx,
        dst_nj=dst.ny,
    )
    write_cstintrp_wgt(
        tmp_path / f"wgt_U_0_0_0_0_{yang.nx}_{yang.ny}_O_0_0_0_0_{dst.nx}_{dst.ny}_2_1",
        ident,
        src_ni=yang.nx,
        src_nj=yang.ny,
        dst_ni=dst.nx,
        dst_nj=dst.ny,
    )
    cache = YyUvCache()
    load_yy_uv_cache_from_uwgdir(cache, stacked, dst, tmp_path, method="nearest")
    assert cache.ready("nearest")
    uu = np.concatenate([np.ones(yin.shape), np.zeros(yang.shape)], axis=0)
    vv = np.zeros(uu.shape)
    uo, vo = apply_uv_interpuv_yy(
        stacked, dst, uu, vv, method="nearest", cache=cache
    )
    assert uo.shape == dst.shape
    assert np.isfinite(uo).any()


def test_uwgdir_o_regridder(tmp_path: Path):
    from aether.cstintrp_weights import regridder_from_uwgdir

    src_ni, src_nj = 4, 3
    n = src_ni * src_nj
    ident = Weights(
        row=np.arange(n, dtype=np.int64),
        col=np.arange(n, dtype=np.int64),
        weight=np.ones(n),
        n_src=n,
        n_dst=n,
        method="nearest",
    )
    write_cstintrp_wgt(
        tmp_path / f"wgta_O_0_0_0_0_{src_ni}_{src_nj}_O_0_0_0_0_{src_ni}_{src_nj}_1_1",
        ident,
        src_ni=src_ni,
        src_nj=src_nj,
        dst_ni=src_ni,
        dst_nj=src_nj,
    )
    lon = np.linspace(0.0, 3.0, src_ni)
    lat = np.linspace(0.0, 2.0, src_nj)
    lon2d, lat2d = np.meshgrid(lon, lat, indexing="xy")
    g = Grid(lon2d, lat2d, grtyp="O")
    rg = regridder_from_uwgdir(g, g, tmp_path, method="nearest")
    field = np.arange(n, dtype=np.float64).reshape(src_nj, src_ni)
    np.testing.assert_allclose(np.asarray(rg(field)), field)
