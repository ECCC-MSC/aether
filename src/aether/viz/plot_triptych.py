"""Native | regridded | target-mesh triptych chrome."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import xarray as xr

from aether.grid import Grid
from aether.viz.basemap import (
    _add_geo_basemap,
    _geo_extent_for_grid,
    _is_polar_stereo,
    _map_crs_for_grid,
)
from aether.viz.fst_family_mod import fst_family
from aether.viz.geo_mesh import _draw_mesh, _pcolormesh_geo
from aether.viz.plot_common import (
    _as_2d_field,
    _fmt_seconds,
    _lonlat_from_field_or_grid,
)
from aether.viz.u_panels import (
    _draw_u_native_dual,
    _u_has_native_poles,
)


def _grid_col_label(grid: Grid) -> str:
    return f"{grid.grtyp} {grid.nx}×{grid.ny}"


def _short_origin(origin: str, *, max_len: int = 58) -> str:
    """Compact path / constructor string for the info table."""
    text = str(origin).strip()
    if not text:
        return "—"
    p = Path(text)
    if p.is_absolute() or "/" in text:
        parts = p.parts
        if "suites" in parts:
            i = parts.index("suites")
            text = "/".join(parts[i:])
        elif len(parts) > 4:
            text = "/".join(parts[-4:])
    if len(text) <= max_len:
        return text
    # Keep both ends so suite name and filename stay readable
    head = max_len // 2 - 1
    tail = max_len - head - 1
    return text[:head] + "…" + text[-tail:]


def _grid_rpn_meta(grid: Grid) -> Dict[str, object]:
    """Collect grtyp / ni / nj / ig* / grid for a slash-joined table cell."""
    meta: Dict[str, object] = {
        "grtyp": grid.grtyp,
        "ni": grid.attrs.get("ni", grid.nx),
        "nj": grid.attrs.get("nj", grid.ny),
    }
    for k in ("ig1", "ig2", "ig3", "ig4", "grid"):
        if k in grid.attrs and grid.attrs[k] is not None:
            meta[k] = grid.attrs[k]
    return meta


def _slash_meta_row(src_grid: Grid, dst_grid: Grid) -> list[str]:
    """One row: ``grtyp / ni / nj / …`` | src values | dst values."""
    src = _grid_rpn_meta(src_grid)
    dst = _grid_rpn_meta(dst_grid)
    keys = ["grtyp", "ni", "nj"]
    for k in ("ig1", "ig2", "ig3", "ig4", "grid"):
        if k in src or k in dst:
            keys.append(k)
    label = " / ".join(keys)

    def _fmt(meta: Dict[str, object]) -> str:
        return " / ".join(str(meta[k]) if k in meta else "—" for k in keys)

    return [label, _fmt(src), _fmt(dst)]


def _info_table_cells(
    src_grid: Grid,
    dst_grid: Grid,
    *,
    timings: Optional[Mapping[str, float]] = None,
    sources: Optional[Mapping[str, str]] = None,
    extra: Optional[Mapping[str, str]] = None,
) -> Tuple[Sequence[str], Sequence[Sequence[str]]]:
    """Build a compact src|dst metadata table (family, origin, extent, …)."""
    col_labels = ["", _grid_col_label(src_grid), _grid_col_label(dst_grid)]
    src_origin = "—"
    dst_origin = "—"
    if sources:
        src_origin = _short_origin(sources.get("src", sources.get("native", "—")))
        dst_origin = _short_origin(sources.get("dst", sources.get("target", "—")))

    rows: list[list[str]] = [
        ["origin", src_origin, dst_origin],
        ["family", fst_family(src_grid.grtyp), fst_family(dst_grid.grtyp)],
        _slash_meta_row(src_grid, dst_grid),
        [
            "lon",
            f"[{np.nanmin(src_grid.lon):.0f}, {np.nanmax(src_grid.lon):.0f}]",
            f"[{np.nanmin(dst_grid.lon):.0f}, {np.nanmax(dst_grid.lon):.0f}]",
        ],
        [
            "lat",
            f"[{np.nanmin(src_grid.lat):.0f}, {np.nanmax(src_grid.lat):.0f}]",
            f"[{np.nanmin(dst_grid.lat):.0f}, {np.nanmax(dst_grid.lat):.0f}]",
        ],
    ]
    if extra:
        for key, val in extra.items():
            if isinstance(val, Mapping):
                rows.append([key, str(val.get("src", "—")), str(val.get("dst", "—"))])
            else:
                rows.append([key, str(val), str(val)])
    if timings:
        open_s = timings.get("open")
        build_s = timings.get("build")
        apply_s = timings.get("apply")
        src_t = f"open {_fmt_seconds(open_s)}" if open_s is not None else "—"
        parts = []
        if build_s is not None:
            parts.append(f"build {_fmt_seconds(build_s)}")
        if apply_s is not None:
            parts.append(f"apply {_fmt_seconds(apply_s)}")
        rows.append(["time", src_t, " · ".join(parts) if parts else "—"])
    return col_labels, rows


def _draw_info_table(ax, col_labels, cell_text) -> None:
    """Draw src|dst table fully inside ``ax`` (no clip at edges)."""
    ax.set_axis_off()
    table = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        cellLoc="left",
        colLoc="left",
        bbox=[0.01, 0.02, 0.98, 0.96],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    n_rows = len(cell_text) + 1
    widths = {0: 0.16, 1: 0.42, 2: 0.42}
    for (r, c), cell in table.get_celld().items():
        cell.set_linewidth(0.4)
        cell.set_edgecolor("#444444")
        cell.set_width(widths.get(c, 0.33))
        cell.set_height(0.96 / n_rows)
        if r == 0:
            cell.set_text_props(weight="bold", fontsize=7.5)
            cell.set_facecolor("#ececec")
        elif c == 0:
            cell.set_text_props(weight="bold", color="#333333", fontsize=6.5)
            cell.set_facecolor("#f6f6f6")
        elif r > 0 and cell_text[r - 1][0] == "origin":
            cell.set_text_props(fontsize=6.0)
        elif r > 0 and "grtyp" in str(cell_text[r - 1][0]):
            cell.set_text_props(fontsize=6.5)


def plot_regrid_triptych(
    native_field: Union[xr.DataArray, np.ndarray],
    regridded_field: Union[xr.DataArray, np.ndarray],
    *,
    src_grid: Grid,
    dst_grid: Grid,
    out: Optional[Union[str, Path]] = None,
    title: Optional[str] = None,
    timings: Optional[Mapping[str, float]] = None,
    sources: Optional[Mapping[str, str]] = None,
    extra: Optional[Mapping[str, str]] = None,
    mesh_stride_src: int = 20,
    mesh_stride_dst: int = 20,
    coastline: bool = True,
    cmap: str = "viridis",
    info_table: bool = True,
):
    """Three panels: native | regridded | target mesh.

    U fields with rotated-pole attrs are drawn as **yin|yang native dual** maps
    (yin|yang dual maps), not stacked on one PlateCarree axes. Non-U fields use a
    geographic basemap so masked land reads as land, not white holes.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.gridspec import GridSpec

    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature

        use_cartopy = True
    except ImportError:
        use_cartopy = False

    native = _as_2d_field(native_field)
    regridded = _as_2d_field(regridded_field)
    lon_s, lat_s = _lonlat_from_field_or_grid(native_field, src_grid)
    lon_d, lat_d = _lonlat_from_field_or_grid(regridded_field, dst_grid)
    src_u_native = _u_has_native_poles(src_grid)
    dst_u_native = _u_has_native_poles(dst_grid)
    # Do not pre-sort lon columns here: `_pcolormesh_geo` sorts once (via
    # geographic x_axis or `_sort_lon_columns`). Sorting twice with the same
    # permutation scrambles the field and looks like a longitudinal shift.

    finite = np.concatenate(
        [
            native[np.isfinite(native)].ravel(),
            regridded[np.isfinite(regridded)].ravel(),
        ]
    )
    if finite.size:
        vmin = float(np.nanpercentile(finite, 2))
        vmax = float(np.nanpercentile(finite, 98))
        if vmin == vmax:
            vmin, vmax = float(np.nanmin(finite)), float(np.nanmax(finite))
    else:
        vmin, vmax = 0.0, 1.0
    norm = Normalize(vmin=vmin, vmax=vmax)

    t = dict(timings or {})
    sub_native = (
        f"open {_fmt_seconds(t['open'])}" if "open" in t else fst_family(src_grid.grtyp)
    )
    if src_u_native:
        sub_native = f"native yin|yang · {sub_native}"
    if "build" in t or "apply" in t:
        bits = []
        if "build" in t:
            bits.append(f"build {_fmt_seconds(t['build'])}")
        if "apply" in t:
            bits.append(f"apply {_fmt_seconds(t['apply'])}")
        sub_regrid = " · ".join(bits)
    else:
        sub_regrid = fst_family(dst_grid.grtyp)
    if dst_u_native:
        sub_regrid = f"native yin|yang · {sub_regrid}"
    sub_target = fst_family(dst_grid.grtyp)
    if dst_u_native:
        sub_target = "native yin|yang"

    # Wider when a U dual occupies a column.
    wide = src_u_native or dst_u_native
    fig = plt.figure(figsize=(17.0 if wide else 15.0, 6.0 if wide else 5.6))
    outer = GridSpec(
        2,
        1,
        figure=fig,
        height_ratios=[0.34, 1.0],
        hspace=0.22,
        left=0.04,
        right=0.96,
        top=0.97,
        bottom=0.06,
    )
    left_w = 1.35 if src_u_native else 1.0
    mid_w = 1.35 if dst_u_native else 1.0
    right_w = 1.35 if dst_u_native else 1.0
    gs = outer[1].subgridspec(
        1, 4, width_ratios=[left_w, mid_w, right_w, 0.04], wspace=0.10
    )

    def _panel_title(ax, headline: str, subtitle: str) -> None:
        ax.set_title(f"{headline}\n{subtitle}", fontsize=10, pad=6)

    def _prep_geo(ax, proj, *, grid: Optional[Grid] = None) -> None:
        extent = (
            _geo_extent_for_grid(grid)
            if grid is not None
            else [-180.0, 180.0, -90.0, 90.0]
        )
        ax.set_extent(extent, crs=ccrs.PlateCarree() if use_cartopy else proj)
        if _is_polar_stereo(grid):
            ax.set_aspect("equal")
        else:
            lon_span = extent[1] - extent[0]
            lat_span = extent[3] - extent[2]
            if lon_span > 1e-6:
                ax.set_box_aspect(max(min(lat_span / lon_span, 1.2), 0.35))
            else:
                ax.set_box_aspect(0.5)
        if use_cartopy:
            _add_geo_basemap(ax, cfeature, coastline=coastline)

    # Data lon/lat always referenced in PlateCarree; panel CRS may be polar.
    data_crs = ccrs.PlateCarree() if use_cartopy else None
    proj_src = _map_crs_for_grid(src_grid, ccrs) if use_cartopy else None
    proj_dst = _map_crs_for_grid(dst_grid, ccrs) if use_cartopy else None

    if info_table:
        tax = fig.add_subplot(outer[0, 0])
        cols, cells = _info_table_cells(
            src_grid,
            dst_grid,
            timings=None,
            sources=sources,
            extra=extra,
        )
        _draw_info_table(tax, cols, cells)

    m0 = None

    # --- column 0: native ---
    if src_u_native:
        m0, _ = _draw_u_native_dual(
            fig,
            gs[0, 0],
            src_grid,
            native,
            cmap=cmap,
            norm=norm,
            headline=f"Native  {src_grid.grtyp} {src_grid.nx}×{src_grid.ny}",
            subtitle=sub_native,
            draw_data=True,
        )
    else:
        ax0 = (
            fig.add_subplot(gs[0, 0], projection=proj_src)
            if use_cartopy
            else fig.add_subplot(gs[0, 0])
        )
        if use_cartopy:
            _prep_geo(ax0, proj_src, grid=src_grid)
        m0 = _pcolormesh_geo(
            ax0,
            lon_s,
            lat_s,
            native,
            grid=src_grid,
            transform=data_crs,
            cmap=cmap,
            norm=norm,
        )
        if mesh_stride_src and not src_u_native:
            _draw_mesh(
                ax0,
                src_grid,
                stride=mesh_stride_src,
                color="0.15",
                transform=data_crs,
                alpha=0.25,
            )
        _panel_title(
            ax0,
            f"Native  {src_grid.grtyp} {src_grid.nx}×{src_grid.ny}",
            sub_native,
        )

    # --- column 1: regridded ---
    if dst_u_native:
        pcm_r, _ = _draw_u_native_dual(
            fig,
            gs[0, 1],
            dst_grid,
            regridded,
            cmap=cmap,
            norm=norm,
            headline=f"Regridded  {dst_grid.grtyp} {dst_grid.nx}×{dst_grid.ny}",
            subtitle=sub_regrid,
            draw_data=True,
        )
        if m0 is None:
            m0 = pcm_r
    else:
        ax1 = (
            fig.add_subplot(gs[0, 1], projection=proj_dst)
            if use_cartopy
            else fig.add_subplot(gs[0, 1])
        )
        if use_cartopy:
            _prep_geo(ax1, proj_dst, grid=dst_grid)
        pcm_r = _pcolormesh_geo(
            ax1,
            lon_d,
            lat_d,
            regridded,
            grid=dst_grid,
            transform=data_crs,
            cmap=cmap,
            norm=norm,
        )
        if m0 is None:
            m0 = pcm_r
        # Mesh only on target column — overlay on data looks like artifacts.
        _panel_title(
            ax1,
            f"Regridded  {dst_grid.grtyp} {dst_grid.nx}×{dst_grid.ny}",
            sub_regrid,
        )

    # --- column 2: target mesh ---
    if dst_u_native:
        _draw_u_native_dual(
            fig,
            gs[0, 2],
            dst_grid,
            None,
            cmap=cmap,
            norm=norm,
            headline=f"Target grid  {dst_grid.grtyp} {dst_grid.nx}×{dst_grid.ny}",
            subtitle=sub_target,
            draw_data=False,
        )
    else:
        ax2 = (
            fig.add_subplot(gs[0, 2], projection=proj_dst)
            if use_cartopy
            else fig.add_subplot(gs[0, 2])
        )
        if use_cartopy:
            _prep_geo(ax2, proj_dst, grid=dst_grid)
        _draw_mesh(
            ax2,
            dst_grid,
            stride=mesh_stride_dst,
            color="crimson",
            transform=data_crs,
            alpha=0.8,
        )
        _panel_title(
            ax2,
            f"Target grid  {dst_grid.grtyp} {dst_grid.nx}×{dst_grid.ny}",
            sub_target,
        )

    cax = fig.add_subplot(gs[0, 3])
    if m0 is not None:
        fig.colorbar(m0, cax=cax)

    if title:
        fig.suptitle(title, fontsize=12, y=0.99)
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
        plt.close(fig)
        return Path(out)
    return fig, None
