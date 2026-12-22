"""FST / ops I/O helpers used by the gallery."""

from __future__ import annotations

from aether.site_config import get as site_get
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Mapping, Optional, Sequence

from aether.errors import GridError

if TYPE_CHECKING:
    import numpy as np

    from aether.grid import Grid


def _configure_gallery_backends() -> None:
    """Use production defaults: Mojo CSR apply and automatic stencil build."""
    os.environ.setdefault("AETHER_APPLY_BACKEND", "mojo")
    os.environ.setdefault("AETHER_BUILD_BACKEND", "auto")


def find_gdps_pres(limit: int = 1) -> List[str]:
    """Locate GDPS g1 prog/pres FST files under local-path"""
    import glob

    site7 = Path((site_get("ops_suites_root") or ".cmc-no-site-root"))
    patterns = [
        str(site7 / "gdps_*" / "g1" / "gridpt.usr" / "prog" / "pres" / "*"),
    ]
    files: List[str] = []
    for pat in patterns:
        files.extend(sorted(glob.glob(pat))[:limit])
        if files:
            break
    return files[:limit]


def _pick_var(ds, preferred: Optional[str] = None) -> str:
    """Thin alias for :func:`_pick_field_var` (nomvar / prefix matching)."""
    return _pick_field_var(ds, preferred)


def _pick_field_var(ds, preferred: Optional[str] = None) -> str:
    if preferred:
        # Exact or CF long-name match
        if preferred in ds.data_vars:
            return preferred
        pref = preferred.strip().upper()
        for name, da in ds.data_vars.items():
            if "grid_mapping_name" in da.attrs:
                continue
            nv = str(da.attrs.get("nomvar", name)).strip().upper()
            if nv == pref or name.upper().startswith(pref):
                return str(name)
    for name, da in ds.data_vars.items():
        if da.ndim >= 2 and "grid_mapping_name" not in da.attrs:
            return str(name)
    raise ValueError("no 2-D field variable found")


def _open_ops_dataset(path: Path, nomvar: str, *, prefer_grtyp: Optional[str] = None):
    from boreal.io import open_fst

    attempts: List[Optional[str]] = [nomvar]
    for nv in ("TT", "WH", "P0", "PN", "GZ", "DZ", "DIVI", "BIAS", "TM", "SSH"):
        if nv not in attempts:
            attempts.append(nv)
    attempts.append(None)

    dss = []
    used_nv: Optional[str] = nomvar
    for nv in attempts:
        kwargs: dict = {"prefer_mojo": True, "chunks": False}
        if nv is not None:
            kwargs["nomvars"] = [nv]
        try:
            dss = open_fst([str(path)], **kwargs)
        except (OSError, ValueError, KeyError, ImportError, GridError):
            dss = []
        if dss:
            used_nv = nv
            break
    if not dss:
        raise RuntimeError(f"open_fst empty for {path}")

    def _score(cand) -> tuple:
        try:
            var = _pick_field_var(cand, used_nv or nomvar)
        except ValueError:
            return (-1, 0, 0, 0)
        da = cand[var]
        ny = int(da.shape[-2]) if da.ndim >= 2 else 0
        nx = int(da.shape[-1]) if da.ndim >= 2 else 0
        nz = int(cand.sizes.get("vertical", 0))
        g = str(cand.attrs.get("grtyp", "")).strip().upper()
        want = (prefer_grtyp or "").strip().upper()
        # Prefer matching grtyp, then deepest vertical (avoid HYBRID singleton
        # when PRESSURE TT exists), then spatial size.
        return (1 if g == want and want else 0, nz, ny * nx, 1)

    return max(dss, key=_score)


def _grid_from_ops_ds(ds, *, path: Optional[Path] = None) -> "Grid":
    """Build aether Grid; attach yin_ny + rotated-pole params for U.

    For ``grtyp=='O'``, attach 2-D ``>>``/``^^`` lon/lat (open_fst skips them).
    """
    from aether.grid import Grid

    grtyp0 = str(ds.attrs.get("grtyp", "")).strip().upper()
    if grtyp0 in {"O", "X"}:
        from aether.fst_io import attach_positional_lonlat

        ds = attach_positional_lonlat(ds, path=path)

    g = Grid.from_dataset(ds)
    grtyp = str(ds.attrs.get("grtyp", g.grtyp)).strip().upper() or g.grtyp
    g.grtyp = grtyp
    if grtyp == "U" and "rotated_pole_yin" in ds:
        yin = ds["rotated_pole_yin"].attrs
        yang = ds["rotated_pole_yang"].attrs
        yin_ny = int(yin.get("fst_y_slice_stop", g.ny // 2))
        g.attrs["yin_ny"] = yin_ny
        g.attrs["subgrids"] = 2
        g.attrs["yin_pole"] = (
            float(yin["fst_xlat1"]),
            float(yin["fst_xlon1"]),
            float(yin["fst_xlat2"]),
            float(yin["fst_xlon2"]),
        )
        g.attrs["yang_pole"] = (
            float(yang["fst_xlat1"]),
            float(yang["fst_xlon1"]),
            float(yang["fst_xlat2"]),
            float(yang["fst_xlon2"]),
        )
    return g


def _field2d(ds, var: str):
    import numpy as np

    da = ds[var]
    data = np.asarray(da.values, dtype=np.float64)
    while data.ndim > 2:
        data = data[0]
    return _mask_land_fill(data)


def _mask_land_fill(data: "np.ndarray") -> "np.ndarray":
    """Mask constant high-end land fills so they are not remapped as data.

    GEWPS WH uses different yin vs yang fill plateaus (e.g. ~16.6 and ~13.0), and
    real waves can exceed the lower plateau, so masking only ``max(data)`` is not
    enough. Any frequent mode (``>5%``) that is an outlier vs the remaining field
    is treated as fill.
    """
    import numpy as np

    out = np.array(data, dtype=np.float64, copy=True)
    finite = out[np.isfinite(out)]
    if finite.size < 16:
        return out
    rounded = np.round(finite, 3)
    vals, counts = np.unique(rounded, return_counts=True)
    n = float(finite.size)
    frequent = [float(v) for v, c in zip(vals.tolist(), counts.tolist()) if c / n > 0.05]
    if not frequent:
        return out
    is_freq = np.zeros(finite.shape, dtype=bool)
    for v in frequent:
        is_freq |= np.isclose(finite, v, rtol=0.0, atol=5e-3)
    rare = finite[~is_freq]
    if rare.size < 16:
        # Almost everything is fill plateaus — mask all frequent modes.
        for v in frequent:
            out[np.isclose(out, v, rtol=0.0, atol=5e-3)] = np.nan
        return out
    mu = float(np.mean(rare))
    sig = float(np.std(rare))
    cutoff = mu + 3.0 * max(sig, 0.1)
    for v in frequent:
        if v > cutoff:
            out[np.isclose(out, v, rtol=0.0, atol=5e-3)] = np.nan
    return out


def _unwrap_lon_rows(prlon: "np.ndarray") -> "np.ndarray":
    """Row-wise continuous unwrap of rotated longitudes (vectorized)."""
    from aether.grids.u import unwrap_lon_rows

    return unwrap_lon_rows(prlon)


def _panel_footprint_mask(
    panel_lon: "np.ndarray",
    panel_lat: "np.ndarray",
    dst_lon: "np.ndarray",
    dst_lat: "np.ndarray",
    pole: Optional[Sequence[float]],
) -> "np.ndarray":
    """True where dest points lie inside a U panel's native footprint."""
    from aether.grids.u import panel_footprint_mask

    return panel_footprint_mask(panel_lon, panel_lat, dst_lon, dst_lat, pole)


def _y_panel_from_u(
    lon: "np.ndarray",
    lat: "np.ndarray",
    base_attrs: Mapping[str, Any],
    pole: Optional[Sequence[float]],
):
    """Build a Y panel Grid; attach rotated axes when ``pole`` is known."""
    from aether.grids.u import y_panel_from_u

    return y_panel_from_u(lon, lat, base_attrs, pole)


def _regrid_panel_to_masked_dst(
    panel, field, dst, mask, *, method: str, timings: Optional[dict] = None
):
    """Remap ``panel`` onto dest points where ``mask`` is True; NaN elsewhere."""
    from aether.grids.u import regrid_panel_to_masked_dst

    return regrid_panel_to_masked_dst(panel, field, dst, mask, method=method, timings=timings)


def _regrid_u_panels(src_grid, field, dst, *, method: str, timings: Optional[dict] = None):
    """Remap stacked U by yin/yang panels separately, then merge."""
    from aether.grids.u import regrid_u_panels

    return regrid_u_panels(src_grid, field, dst, method=method, timings=timings)
