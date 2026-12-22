"""Spooki SpatialWeightedAveraging golden parity (GitLab #33).

Requires ``SPOOKI_DIR`` pointing at the Spooki tree root (e.g.
````). Fixtures live under
``pluginsRelatedStuff/SpatialWeightedAveraging/testsFiles/``.

Known harness residuals (818d3f8+, test oracle gdll): ``test_1``/``test_11`` ~41
cells at KM ``d≈r``; ``test_16`` 19 cells (golden vs centre-inclusion);
``test_17``/``test_18`` 1 cell each at ``[38,140]`` (Spooki golden validation).
Product path: boreal-io must supply Spooki-parity ``lon``/``lat`` on cubes (see
``docs/parity/boreal-io-spatial-weighted-lonlat.md``).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
import xarray as xr

from aether import Grid, spatial_weighted_average

pytest.importorskip("boreal.io")
from boreal.io import open_fst  # noqa: E402

from aether.fst_io import pick_open_dataset  # noqa: E402

pytestmark = [
    pytest.mark.h0,
    pytest.mark.skipif(
        not os.environ.get("SPOOKI_DIR"),
        reason="SPOOKI_DIR unset — no Spooki FST goldens",
    ),
]

_RTOL = _ATOL = 0.1
_SKIP = {"test_13"}  # expected Spooki fail (issue #120)


def _fixtures_dir() -> Path:
    root = Path(os.environ["SPOOKI_DIR"])
    return (
        root
        / "pluginsRelatedStuff"
        / "SpatialWeightedAveraging"
        / "testsFiles"
    )


@dataclass(frozen=True)
class SpookiCase:
    test_id: str
    source: str
    golden: str
    search_radius: float
    distance_type: str
    kernel_type: str
    smoothing_parameter: float = 1.0
    exclude_edges: bool = False
    force_global: bool = False
    alt_diff_max: Optional[float] = None
    land_frac_diff_max: Optional[float] = None
    nomvars: Optional[tuple[str, ...]] = None
    replace_nan: float | None = None
    csv: bool = False


_CASES: tuple[SpookiCase, ...] = (
    SpookiCase(
        "test_1",
        "input_nat.eta",
        "resulttest_1.std",
        5.0,
        "km",
        "uniform",
        exclude_edges=True,
        replace_nan=-1.0,
        nomvars=("TT",),
    ),
    SpookiCase(
        "test_3",
        "input_nat.eta",
        "resulttest_3.std",
        20.0,
        "km",
        "gaussian",
        smoothing_parameter=15.0,
        exclude_edges=True,
        replace_nan=-1.0,
        nomvars=("TT",),
    ),
    SpookiCase(
        "test_5",
        "input_nat.eta",
        "resulttest_5.std",
        9.0,
        "km",
        "gaussian",
        smoothing_parameter=4.0,
        exclude_edges=True,
        land_frac_diff_max=0.7,
        replace_nan=-1.0,
        nomvars=("TT", "MG", "SLX", "ME"),
    ),
    SpookiCase(
        "test_6",
        "input_nat.eta",
        "resulttest_6.std",
        15.0,
        "km",
        "gaussian",
        smoothing_parameter=4.0,
        exclude_edges=True,
        land_frac_diff_max=0.7,
        replace_nan=-1.0,
        nomvars=("TT",),
    ),
    SpookiCase(
        "test_8",
        "gds1_pds1_level.csv",
        "resulttest_8.std",
        2.0,
        "points",
        "uniform",
        alt_diff_max=500.0,
        csv=True,
    ),
    SpookiCase(
        "test_9",
        "glbpres_TT_UU_VV.std",
        "resulttest_9_20210817.std",
        3.0,
        "points",
        "uniform",
    ),
    SpookiCase(
        "test_10",
        "gds1_pds1_level.csv",
        "resulttest_10.std",
        3.0,
        "points",
        "uniform",
        force_global=True,
        csv=True,
    ),
    SpookiCase(
        "test_11",
        "input_nat.eta",
        "resulttest_1.std",
        5.0,
        "km",
        "uniform",
        exclude_edges=True,
        replace_nan=-1.0,
        nomvars=("TT",),
    ),
    SpookiCase(
        "test_12",
        "gds1_pds1_level.csv",
        "resulttest_12.std+20231108",
        3.0,
        "points",
        "uniform",
        exclude_edges=True,
        replace_nan=-999.0,
        csv=True,
    ),
    SpookiCase(
        "test_14",
        "GlbPres_gridA.std",
        "resulttest_14.std",
        2000.0,
        "km",
        "uniform",
    ),
    SpookiCase(
        "test_15",
        "GlbPres_gridB.std",
        "resulttest_15.std",
        2000.0,
        "km",
        "uniform",
    ),
    SpookiCase(
        "test_16",
        "GlbHyb_gridG_reduit.std",
        "resulttest_16_rmn20.0.2_file2cmp.std",
        200.0,
        "km",
        "uniform",
    ),
    SpookiCase(
        "test_17",
        "GlbPres_gridL1.std",
        "resulttest_17.std",
        200.0,
        "km",
        "uniform",
    ),
    SpookiCase(
        "test_18",
        "GlbPres_gridL2.std",
        "resulttest_18.std",
        200.0,
        "km",
        "uniform",
    ),
)


def _field_var(ds: xr.Dataset) -> str:
    skip = {
        "rotated_pole",
        "crs_latlon",
        "grid_mapping",
        "latitude",
        "longitude",
        # Gate fields used by SpatialWeightedAveraging — never the prognostic.
        "LandWaterProportion",
        "Orography",
        "SlopeIndex_1H",
        "MG",
        "ME",
        "SLX",
    }
    prefs = ("AirTemp", "TT", "CSV")
    candidates = [
        name
        for name in ds.data_vars
        if name not in skip
        and ds[name].ndim >= 2
        and "grid_mapping" not in ds[name].attrs
    ]
    # Scalar CRS vars are ndim 0; keep 2-D only. Prefer prefs when present.
    if not candidates:
        # Fall back: any ndim>=2 including those with grid_mapping attr.
        candidates = [
            name
            for name in ds.data_vars
            if name not in skip and ds[name].ndim >= 2
        ]
    if not candidates:
        raise KeyError(f"no 2-D data variable in {list(ds.data_vars)}")
    for pref in prefs:
        if pref in candidates:
            return pref
    # Prefer prefs even when they carry a grid_mapping attr.
    for pref in prefs:
        if pref in ds.data_vars and ds[pref].ndim >= 2:
            return pref
    return candidates[0]


def _load_nat_eta(
    path: Path,
    *,
    nomvars: Optional[tuple[str, ...]] = None,
) -> xr.Dataset:
    """Merge prognostic + gate groups from ``input_nat.eta``."""
    kwargs: dict[str, Any] = {"prefer_mojo": True, "chunks": False}
    if nomvars:
        kwargs["nomvars"] = list(nomvars)
    dss = open_fst(str(path), **kwargs)
    if nomvars == ("TT",):
        return pick_open_dataset(dss)
    prog = next(
        (d for d in dss if "AirTemp" in d.data_vars),
        pick_open_dataset(dss),
    )
    gates = next((d for d in dss if "LandWaterProportion" in d.data_vars), None)
    if gates is None:
        return prog
    merged = prog.copy(deep=False)
    # Match AirTemp horizontal dims (rlat/rlon or y/x).
    sample = prog["AirTemp"]
    ydim = "rlat" if "rlat" in sample.dims else "y"
    xdim = "rlon" if "rlon" in sample.dims else "x"
    for key in ("LandWaterProportion", "Orography", "SlopeIndex_1H"):
        if key not in gates:
            continue
        # Slice to a finite 2-D field before merge — raw ME/MG/SLX cubes are
        # (time=2, vertical=2) with only one finite slice.
        merged[key] = ((ydim, xdim), _slice_field(gates[key]))
    return merged


def _slice_field(da: xr.DataArray) -> np.ndarray:
    arr = da
    # Prefer a time/vertical slice that actually has finite data (ME/MG/SLX
    # on input_nat.eta are finite only on vertical=1).
    if "time" in arr.dims or "vertical" in arr.dims:
        best = None
        best_n = -1
        times = range(int(arr.sizes.get("time", 1)))
        verts = range(int(arr.sizes.get("vertical", 1)))
        for t in times:
            for v in verts:
                sl = arr
                if "time" in arr.dims:
                    sl = sl.isel(time=t)
                if "vertical" in arr.dims:
                    sl = sl.isel(vertical=v)
                n = int(np.isfinite(sl.values).sum())
                if n > best_n:
                    best_n = n
                    best = sl
        arr = best if best is not None else arr
    return np.ascontiguousarray(arr.values, dtype=np.float64)


def _load_fst(path: Path, *, nomvars: Optional[tuple[str, ...]] = None) -> xr.Dataset:
    kwargs: dict[str, Any] = {"prefer_mojo": True, "chunks": False}
    if nomvars:
        kwargs["nomvars"] = list(nomvars)
    dss = open_fst(str(path), **kwargs)
    return pick_open_dataset(dss)


def _parse_csv_fixture(path: Path) -> xr.Dataset:
    """Minimal Spooki ReaderCsv layout (``gds1_pds1_level.csv``)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = [ln.strip() for ln in text.splitlines()]
    gds = next(ln for ln in lines if ln.startswith("gds:"))
    parts = gds.split(":", 1)[1].split(",")
    grtyp_raw = parts[0].strip()
    ig = [int(x) for x in parts[1:]]
    while len(ig) < 4:
        ig.append(0)

    blocks: dict[str, list[list[float]]] = {}
    current: str | None = None
    for ln in lines:
        if ln.startswith("pds:"):
            current = ln.split(":", 1)[1].split(",")[0].strip()
            blocks[current] = []
            continue
        if current and re.match(r"^\s*-?\d", ln):
            row = [float(x.strip()) for x in ln.split(",") if x.strip()]
            if row:
                blocks[current].append(row)

    if not blocks:
        raise ValueError(f"no pds blocks in {path}")
    main_key = next(k for k in blocks if k not in {"ME"})
    raw = np.asarray(blocks[main_key], dtype=np.float64)
    # Spooki ReaderCsv flattens lines then reshapes to (nj, ni)=(11, 10).
    flat = raw.reshape(-1)
    ny, nx = 11, 10
    if flat.size != ny * nx:
        raise ValueError(
            f"CSV {path}: expected {ny*nx} values for ({ny},{nx}), got {flat.size}"
        )
    data = np.ascontiguousarray(flat.reshape(ny, nx))
    ds = xr.Dataset(
        {main_key: (("y", "x"), data)},
        attrs={
            "grtyp": grtyp_raw,
            "ni": nx,
            "nj": ny,
            "ig1": ig[0],
            "ig2": ig[1],
            "ig3": ig[2],
            "ig4": ig[3],
        },
    )
    if "ME" in blocks:
        me_flat = np.asarray(blocks["ME"], dtype=np.float64).reshape(-1)
        me = np.ascontiguousarray(me_flat.reshape(ny, nx))
        ds["ME"] = (("y", "x"), me)
    return ds


def _gate_arrays(
    ds: xr.Dataset, case: SpookiCase
) -> tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    me = mg = slx = None
    mapping = {
        "ME": "me",
        "Orography": "me",
        "MG": "mg",
        "LandWaterProportion": "mg",
        "SLX": "slx",
        "SlopeIndex_1H": "slx",
    }
    for key, slot in mapping.items():
        if key not in ds:
            continue
        arr = _slice_field(ds[key])
        if slot == "me":
            me = arr
        elif slot == "mg":
            mg = arr
        else:
            slx = arr
    return me, mg, slx


def _apply_gdll_lonlat(
    grid: Grid, ds: xr.Dataset, *, fst_path: Path | None = None
) -> None:
    """Replace ``grid.lon/lat`` with librmn ``gdll`` (Spooki getLatLon2dVector).

    Test harness only — requires librmn SSM. No-op when unavailable.
    """
    try:
        from support.rmn_grid_oracle import (  # type: ignore
            encode_e_igs,
            ezgdef_ffile,
            ezgdef_fmem,
            fst_close,
            fst_open_ro,
            gdll_lonlat,
            rmn_grid_available,
        )
    except Exception:
        return
    if not rmn_grid_available():
        return
    gt = str(getattr(grid, "grtyp", "") or "").strip().upper()
    if gt not in {"Z", "G", "L", "#"}:
        return

    ig1 = ig2 = ig3 = ig4 = None
    for name in ds.data_vars:
        a = ds[name].attrs
        if "fst_ig1" in a and "fst_ig2" in a:
            ig1, ig2 = int(a["fst_ig1"]), int(a["fst_ig2"])
            ig3 = int(a.get("fst_ig3", 0))
            ig4 = int(a.get("fst_ig4", 0))
            break

    iunit: int | None = None
    try:
        if gt in {"Z", "#"} and fst_path is not None and ig1 is not None:
            iunit = fst_open_ro(fst_path)
            gdid = ezgdef_ffile(
                grid.nx,
                grid.ny,
                "Z" if gt == "#" else gt,
                ig1=ig1,
                ig2=ig2,
                ig3=ig3 or 0,
                ig4=ig4 or 0,
                iunit=iunit,
            )
        elif gt == "G":
            gdid = ezgdef_fmem(
                grid.nx,
                grid.ny,
                "G",
                ig1=ig1 or 0,
                ig2=ig2 or 0,
                ig3=ig3 or 0,
                ig4=ig4 or 0,
            )
        elif gt == "L" and ig1 is not None:
            gdid = ezgdef_fmem(
                grid.nx,
                grid.ny,
                "L",
                ig1=ig1,
                ig2=ig2 or 0,
                ig3=ig3 or 0,
                ig4=ig4 or 0,
            )
        elif gt == "Z":
            if getattr(grid, "x_axis", None) is None or getattr(grid, "y_axis", None) is None:
                return
            if "xlat1" not in grid.attrs:
                return
            ax = np.ascontiguousarray(grid.x_axis, dtype=np.float32)
            ay = np.ascontiguousarray(grid.y_axis, dtype=np.float32)
            igs = encode_e_igs(
                grid.attrs["xlat1"],
                grid.attrs["xlon1"],
                grid.attrs["xlat2"],
                grid.attrs["xlon2"],
            )
            gdid = ezgdef_fmem(
                grid.nx,
                grid.ny,
                "Z",
                ig1=igs[0],
                ig2=igs[1],
                ig3=igs[2],
                ig4=igs[3],
                ax=ax,
                ay=ay,
                grref="E",
            )
        else:
            return
        lon, lat = gdll_lonlat(gdid, grid.nx, grid.ny)
        grid.lon = np.ascontiguousarray(lon)
        grid.lat = np.ascontiguousarray(lat)
    except Exception:
        return
    finally:
        if iunit is not None:
            try:
                fst_close(iunit)
            except Exception:
                pass


def _run_case(case: SpookiCase) -> np.ndarray:
    fix = _fixtures_dir()
    src = fix / case.source
    if not src.is_file():
        pytest.skip(f"missing fixture {src}")

    if case.csv:
        ds = _parse_csv_fixture(src)
    elif case.source == "input_nat.eta":
        if case.test_id in {"test_5", "test_6"}:
            ds = _load_nat_eta(src, nomvars=None)
        else:
            ds = _load_nat_eta(src, nomvars=("TT",))
    else:
        ds = _load_fst(src, nomvars=case.nomvars)

    grid = Grid.from_dataset(ds)
    if case.distance_type.lower() == "km":
        _apply_gdll_lonlat(grid, ds, fst_path=src if not case.csv else None)
    var = _field_var(ds)
    field = _slice_field(ds[var])
    me, mg, slx = _gate_arrays(ds, case)

    out = spatial_weighted_average(
        grid,
        field,
        search_radius=case.search_radius,
        distance_type=case.distance_type,
        kernel_type=case.kernel_type,
        smoothing_parameter=case.smoothing_parameter,
        exclude_edges=case.exclude_edges,
        force_global=case.force_global,
        me=me,
        mg=mg,
        slx=slx,
        alt_diff_max=case.alt_diff_max,
        land_frac_diff_max=case.land_frac_diff_max,
        fill_value=(
            float(case.replace_nan)
            if case.replace_nan is not None
            else float("nan")
        ),
    )
    if case.replace_nan is not None:
        out = np.where(np.isnan(out), case.replace_nan, out)
    return out


def _load_golden(case: SpookiCase) -> np.ndarray:
    path = _fixtures_dir() / case.golden
    if not path.is_file():
        pytest.skip(f"missing golden {path}")
    ds = _load_fst(path)
    var = _field_var(ds)
    return _slice_field(ds[var])


@pytest.mark.parametrize(
    "case",
    [c for c in _CASES if c.test_id not in _SKIP],
    ids=[c.test_id for c in _CASES if c.test_id not in _SKIP],
)
def test_spooki_golden(case: SpookiCase):
    out = _run_case(case)
    gold = _load_golden(case)
    assert out.shape == gold.shape, f"{case.test_id}: shape {out.shape} != {gold.shape}"
    np.testing.assert_allclose(out, gold, rtol=_RTOL, atol=_ATOL)
