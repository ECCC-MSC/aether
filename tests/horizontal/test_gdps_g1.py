"""GDPS g1 live regrid test (requires local-path).

Strategy: ``open_fst(..., chunks=False)`` so FST unpack is paid at open time;
regrid/apply is then milliseconds (CSR), comparable to xESMF with in-memory data.
"""

from __future__ import annotations

import glob
import time
from pathlib import Path

import numpy as np
import pytest

from aether.site_config import get as site_get
from aether.site_config import join as site_join

pytest.importorskip("boreal.io")

SITE7 = Path(site_get("ops_suites_root") or ".cmc-no-site-root")


def _find_gdps_pres() -> list[str]:
    patterns = [
        str(SITE7 / "gdps_*" / "g1" / "gridpt.usr" / "prog" / "pres" / "*"),
    ]
    files: list[str] = []
    for pat in patterns:
        files.extend(sorted(glob.glob(pat))[:2])
    return files


@pytest.mark.site7
def test_gdps_g1_to_global_ll(tmp_path):
    if not SITE7.is_dir():
        pytest.skip(".cmc-no-site-root")
    files = _find_gdps_pres()
    if not files:
        pytest.skip("no GDPS g1 prog/pres files found")

    from boreal.io import open_fst

    from aether import Regridder, grids
    from aether.fst_io import pick_open_dataset
    from aether.viz import plot_regrid_triptych

    # Eager open: unpack at open, not buried inside apply.
    # Prefer PRESSURE (many levels) over HYBRID singleton — see pick_open_dataset.
    t0 = time.perf_counter()
    datasets = open_fst(files[:1], prefer_mojo=True, nomvars=["TT"], chunks=False)
    t_open = time.perf_counter() - t0
    assert datasets
    ds = pick_open_dataset(datasets)
    var = None
    for name, da in ds.data_vars.items():
        if da.ndim >= 2 and "grid_mapping_name" not in da.attrs:
            var = name
            break
    assert var is not None

    dst = grids.global_latlon(dlon=1.0, dlat=1.0)
    wpath = tmp_path / "gdps_g1_weights.parquet"

    t1 = time.perf_counter()
    rg = Regridder(ds, dst, method="bilinear", filename=wpath, extrap="undef")
    t_build = time.perf_counter() - t1

    t2 = time.perf_counter()
    out = rg(ds[[var]])
    t_apply = time.perf_counter() - t2

    assert var in out
    assert out[var].shape[-2:] == dst.shape
    assert float(np.nanmin(out.lon)) >= -180.0
    assert float(np.nanmax(out.lon)) <= 180.0
    assert wpath.is_file()
    assert t_apply < 0.5, f"apply too slow: {t_apply:.3f}s (open={t_open:.2f}s build={t_build:.3f}s)"
    assert (t_build + t_apply) < 2.0, f"regrid too slow: build+apply={t_build + t_apply:.2f}s (open={t_open:.2f}s)"

    png = tmp_path / "gdps_g1_triptych.png"
    # Also write under out/ for easy browsing when run locally
    gallery = Path("out/gdps_g1_triptych.png")
    fst_path = files[0]
    try:
        plot_regrid_triptych(
            ds[var],
            out[var],
            src_grid=rg.grid_in,
            dst_grid=dst,
            timings={"open": t_open, "build": t_build, "apply": t_apply},
            sources={
                "src": fst_path,
                "dst": "aether.grids.global_latlon(dlon=1, dlat=1, lon∈[-180,180])",
            },
            extra={"var": var, "method": "bilinear"},
            out=png,
            mesh_stride_src=40,
            mesh_stride_dst=20,
        )
        assert png.is_file()
        gallery.parent.mkdir(parents=True, exist_ok=True)
        gallery.write_bytes(png.read_bytes())
    except ImportError:
        pytest.skip("matplotlib/cartopy not installed")
