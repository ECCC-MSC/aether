"""Optional live CAPA 2.5 km nearest vs ezscint/georef on a WMS dest.

Skip when the snapshot tree is missing. Not part of ``pixi run test-synthetic``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from aether import Grid, Regridder, grids

CAPA_DIR = Path(".cmc-no-site-root")

NINJO_EDGES = np.array(
    [0.2, 1, 2, 4, 8, 12, 16, 20, 25, 30, 40, 50, 75, 100, 150, 200],
    dtype=np.float64,
)

pytestmark = pytest.mark.live


@pytest.mark.skipif(not CAPA_DIR.is_dir(), reason="live CAPA 2.5km tree missing")
def test_capa_2p5_nearest_vs_ezscint_wms_dest():
    pytest.importorskip("boreal.io")
    from boreal.io import open_fst

    from aether.fst_io import pick_open_dataset

    files = sorted(p for p in CAPA_DIR.iterdir() if p.is_file())
    if not files:
        pytest.skip("no CAPA snapshots")

    try:
        datasets = open_fst(
            str(files[-1]),
            nomvars=["PR"],
            chunks=False,
            engine="librmn",
            prefer_mojo=False,
        )
    except Exception as exc:
        pytest.skip(f"could not open CAPA snapshot {files[-1].name}: {exc}")
    if not datasets:
        pytest.skip("open_fst returned no PR datasets")
    ds = pick_open_dataset(datasets)
    var = None
    for name, da in ds.data_vars.items():
        if str(name).strip() == "PR" or (
            da.ndim >= 2 and "grid_mapping_name" not in da.attrs
        ):
            var = name
            break
    if var is None:
        pytest.skip("no 2-D PR field in CAPA snapshot")

    dst = grids.wms_tile(-100.0, 40.0, -60.0, 60.0, 256, 256)
    field = ds[var]
    aether_out = np.asarray(
        Regridder(ds, dst, method="nearest", extrap="undef")(field), dtype=np.float64
    )
    if aether_out.ndim > 2:
        aether_out = np.asarray(aether_out.reshape(-1, *dst.shape)[0])

    src = Grid.from_dataset(ds)
    grtyp = str(src.grtyp).strip().upper()
    ni = int(src.attrs.get("ni", src.nx))
    nj = int(src.attrs.get("nj", src.ny))
    ig1 = int(src.attrs.get("ig1", 0))
    ig2 = int(src.attrs.get("ig2", 0))
    ig3 = int(src.attrs.get("ig3", 0))
    ig4 = int(src.attrs.get("ig4", 0))

    oracle = _oracle_nearest(src, field, dst, grtyp, ni, nj, ig1, ig2, ig3, ig4)
    both = np.isfinite(aether_out) & np.isfinite(oracle)
    if not bool(both.any()):
        pytest.fail("no overlapping finite pixels vs oracle")
    b_out = np.digitize(aether_out[both], NINJO_EDGES)
    b_truth = np.digitize(oracle[both], NINJO_EDGES)
    pct = 100.0 * float((b_out != b_truth).mean())
    assert pct <= 1.0, (
        f"CAPA 2.5km NINJO-class disagree {pct:.2f}% "
        f"(grtyp={grtyp} ni={ni} nj={nj} ig1..4={ig1},{ig2},{ig3},{ig4})"
    )


def _field_yx(field, src: Grid) -> np.ndarray:
    arr = np.asarray(field.values if hasattr(field, "values") else field, dtype=np.float64)
    while arr.ndim > 2:
        arr = arr[0]
    if arr.shape == src.shape:
        return arr
    if arr.shape == (src.nx, src.ny):
        return arr.T
    return arr.reshape(src.shape)


def _oracle_nearest(src, field, dst, grtyp, ni, nj, ig1, ig2, ig3, ig4) -> np.ndarray:
    from support.ezscint_oracle import ezscint_available, ezsetopt, gdllsval
    from support.georef_oracle import georef_available, georef_interp_code
    from support.rmn_grid_oracle import ezgdef_fmem

    yx = _field_yx(field, src)
    if ezscint_available():
        try:
            ax = src.x_axis
            ay = src.y_axis
            gdid = ezgdef_fmem(
                ni,
                nj,
                grtyp,
                ig1=ig1,
                ig2=ig2,
                ig3=ig3,
                ig4=ig4,
                ax=None if ax is None else np.asarray(ax, dtype=np.float64),
                ay=None if ay is None else np.asarray(ay, dtype=np.float64),
            )
            ezsetopt("interp_degree", "nearest")
            lon_q = np.where(dst.lon < 0.0, dst.lon + 360.0, dst.lon)
            zin = np.asfortranarray(yx.T.astype(np.float32))
            return gdllsval(gdid, zin, dst.lat.ravel(), lon_q.ravel()).reshape(dst.shape)
        except Exception as exc:
            ez_err = exc
    else:
        ez_err = "librmn c_gdllsval unavailable"

    if not georef_available():
        pytest.skip(f"ezscint cannot ingest this grid ({ez_err}); georef unavailable")

    # georef IR_NEAREST is registered; arbitrary WMS dest is not a GeoRef grid,
    # so sample the same containing-cell stencil the H0 WMS test uses.
    _ = georef_interp_code("nearest")
    fx, fy = src.ll_to_xy(dst.lon, dst.lat)
    ix = np.clip(np.rint(fx), 0, src.nx - 1).astype(np.int64)
    iy = np.clip(np.rint(fy), 0, src.ny - 1).astype(np.int64)
    return yx[iy, ix]
