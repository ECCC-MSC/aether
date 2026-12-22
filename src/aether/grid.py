"""Grid definitions and constructors (facade over registered GridHandlers)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import xarray as xr

from aether.errors import GridError
from aether.grids._common import (
    curvilinear_nearest_xy,
    extract_lon_lat,
    looks_rectilinear,
    monotonic_lon_axis,
    rectilinear_ll_to_xy,
)
from aether.rpn_grids import wrap_longitude

# Back-compat names for tests / external imports
_extract_lon_lat = extract_lon_lat
_monotonic_lon_axis = monotonic_lon_axis
_looks_rectilinear = looks_rectilinear
_rectilinear_ll_to_xy = rectilinear_ll_to_xy
_curvilinear_nearest_xy = curvilinear_nearest_xy


@dataclass
class Grid:
    """Horizontal grid with geographic lon/lat meshes (degrees).

    ``lon`` / ``lat`` are always 2D shaped ``(ny, nx)`` with lon in ``[-180, 180)``
    when constructed via helpers. Raw RPN metadata is kept in ``attrs`` for
    fingerprinting and inverse transforms.
    """

    lon: np.ndarray
    lat: np.ndarray
    grtyp: str = "L"
    attrs: Dict[str, Any] = field(default_factory=dict)
    x_axis: Optional[np.ndarray] = None
    y_axis: Optional[np.ndarray] = None
    _rlat: Optional[np.ndarray] = field(default=None, init=False, repr=False, compare=False)
    _rlon: Optional[np.ndarray] = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        # Prefer zero-copy float64 views (same pattern as uv._as_f64) — #40.
        lon = np.asarray(self.lon)
        lat = np.asarray(self.lat)
        if lon.dtype != np.float64 or not lon.flags["C_CONTIGUOUS"]:
            lon = np.ascontiguousarray(lon, dtype=np.float64)
        if lat.dtype != np.float64 or not lat.flags["C_CONTIGUOUS"]:
            lat = np.ascontiguousarray(lat, dtype=np.float64)
        self.lon = lon
        self.lat = lat
        if self.lon.ndim == 1 and self.lat.ndim == 1:
            self.lon, self.lat = np.meshgrid(self.lon, self.lat, indexing="xy")
        if self.lon.shape != self.lat.shape:
            raise GridError(
                f"lon/lat shape mismatch: {self.lon.shape} vs {self.lat.shape}"
            )
        if self.lon.ndim != 2:
            raise GridError(f"lon/lat must be 2D; got ndim={self.lon.ndim}")
        self.grtyp = str(self.grtyp).strip().upper() or "L"
        # g1_l: a caller that sets lon_convention=0_360 keeps 270 as 270.
        # Every other grid still lands in [-180, 180).
        convention = str(self.attrs.get("lon_convention", "")).replace("-", "_")
        if convention != "0_360":
            self.lon = wrap_longitude(self.lon)

    @property
    def ny(self) -> int:
        return int(self.lon.shape[0])

    @property
    def nx(self) -> int:
        return int(self.lon.shape[1])

    @property
    def shape(self) -> Tuple[int, int]:
        return self.ny, self.nx

    @property
    def size(self) -> int:
        return self.ny * self.nx

    def _e_like(self) -> bool:
        g = str(self.grtyp).strip().upper()
        if g == "E":
            return True
        if g in {"Z", "#", "Y"}:
            grref = str(self.attrs.get("grref", "")).strip().upper()
            if grref == "E":
                return True
            if all(k in self.attrs for k in ("xlat1", "xlon1", "xlat2", "xlon2")):
                return True
            pole = self.attrs.get("panel_pole")
            return pole is not None and len(pole) == 4
        return False

    def _ensure_rotated_ll(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._rlat is not None and self._rlon is not None:
            return self._rlat, self._rlon
        if not self._e_like():
            raise GridError(
                "rlat/rlon are only defined for E / Z#E / Y with E poles",
                grtyp=self.grtyp,
            )
        from aether.rpn_grids import geographic_to_rotated_egrid

        attrs = self.attrs
        keys = ("xlat1", "xlon1", "xlat2", "xlon2")
        if all(k in attrs for k in keys):
            pole = tuple(float(attrs[k]) for k in keys)
        else:
            raw = attrs.get("panel_pole") or attrs.get("yin_pole")
            if raw is None or len(raw) != 4:
                raise GridError(
                    "E rlat/rlon need attrs xlat1/xlon1/xlat2/xlon2",
                    grtyp=self.grtyp,
                )
            pole = tuple(float(v) for v in raw)
        rlat, rlon = geographic_to_rotated_egrid(
            pole[0], pole[1], pole[2], pole[3], self.lat, self.lon
        )
        self._rlat = np.asarray(rlat, dtype=np.float64)
        self._rlon = np.asarray(rlon, dtype=np.float64)
        return self._rlat, self._rlon

    @property
    def rlat(self) -> np.ndarray:
        """Rotated latitude for E-like grids (cached)."""
        return self._ensure_rotated_ll()[0]

    @property
    def rlon(self) -> np.ndarray:
        """Rotated longitude for E-like grids (cached)."""
        return self._ensure_rotated_ll()[1]

    def fingerprint(self) -> Dict[str, Any]:
        fp: Dict[str, Any] = {
            "grtyp": self.grtyp,
            "nx": self.nx,
            "ny": self.ny,
            "lon_min": float(np.nanmin(self.lon)),
            "lon_max": float(np.nanmax(self.lon)),
            "lat_min": float(np.nanmin(self.lat)),
            "lat_max": float(np.nanmax(self.lat)),
            "lon00": float(self.lon[0, 0]),
            "lat00": float(self.lat[0, 0]),
            "lon0n": float(self.lon[0, -1]),
            "lat0n": float(self.lat[0, -1]),
            "lonn0": float(self.lon[-1, 0]),
            "latn0": float(self.lat[-1, 0]),
            "lonnm": float(self.lon[-1, -1]),
            "latnm": float(self.lat[-1, -1]),
        }
        for k in ("ig1", "ig2", "ig3", "ig4", "ni", "nj", "xlat1", "xlon1", "xlat2", "xlon2"):
            if k in self.attrs:
                v = self.attrs[k]
                if isinstance(v, (np.integer,)):
                    fp[k] = int(v)
                elif isinstance(v, (np.floating,)):
                    fp[k] = float(v)
                else:
                    fp[k] = v
        return fp

    def to_dataset(self, name: str = "grid") -> xr.Dataset:
        ds = xr.Dataset(
            coords={
                "lon": (("y", "x"), self.lon),
                "lat": (("y", "x"), self.lat),
            },
            attrs={"grtyp": self.grtyp, **{k: v for k, v in self.attrs.items() if np.isscalar(v)}},
        )
        ds.lon.attrs.update({"units": "degrees_east", "standard_name": "longitude"})
        ds.lat.attrs.update({"units": "degrees_north", "standard_name": "latitude"})
        return ds

    @classmethod
    def from_lonlat(
        cls,
        lon: np.ndarray,
        lat: np.ndarray,
        *,
        grtyp: str = "Y",
        **attrs: Any,
    ) -> "Grid":
        return cls(lon=lon, lat=lat, grtyp=grtyp, attrs=dict(attrs))

    @classmethod
    def from_index(
        cls,
        ni: int,
        nj: int,
        *,
        grtyp: str = "X",
        **attrs: Any,
    ) -> "Grid":
        """Index-only grid (no geography) for POINTS neighbourhood ops."""
        nx = int(ni)
        ny = int(nj)
        if nx < 1 or ny < 1:
            raise GridError(f"from_index requires ni,nj >= 1; got {ni},{nj}")
        lon = np.zeros((ny, nx), dtype=np.float64)
        lat = np.zeros((ny, nx), dtype=np.float64)
        meta = dict(attrs)
        meta.update({"ni": nx, "nj": ny, "index_only": True})
        return cls(lon=lon, lat=lat, grtyp=str(grtyp).strip().upper(), attrs=meta)

    @classmethod
    def from_dataset(
        cls,
        ds: Union[xr.Dataset, xr.DataArray],
        *,
        lon_name: Optional[str] = None,
        lat_name: Optional[str] = None,
    ) -> "Grid":
        """Build a Grid from CF / boreal-io Dataset coordinates.

        ``lon_name`` / ``lat_name`` select custom coordinate variables (e.g.
        NEMO ``nav_lon`` / ``nav_lat``). When omitted, common aliases
        ``lon``/``longitude``/``nav_lon`` and ``lat``/``latitude``/``nav_lat``
        are tried, then CF accessors when available.
        """
        from aether import registry
        from aether.grids._from_dataset import harvest_cf_fst_attrs
        from aether.grids._common import (
            extract_fst_axis_e_ig,
            extract_fst_positional_axes,
        )

        obj = ds if isinstance(ds, xr.Dataset) else ds.to_dataset(name="__field__")
        grtyp = str(obj.attrs.get("grtyp", "L")).strip().upper() or "L"
        if grtyp.startswith("TYPE_"):
            grtyp = grtyp[5:]
        attrs = harvest_cf_fst_attrs(obj)

        lon = lat = x_from_1d = y_from_1d = None
        try:
            lon, lat, x_from_1d, y_from_1d = extract_lon_lat(
                obj, lon_name=lon_name, lat_name=lat_name
            )
        except GridError:
            lon = lat = None

        x_axis = y_axis = None
        if "rlon" in obj.coords and "rlat" in obj.coords:
            x_axis = np.asarray(obj["rlon"].values, dtype=np.float64)
            y_axis = np.asarray(obj["rlat"].values, dtype=np.float64)
            if lon is not None:
                if x_axis.ndim > 1:
                    x_axis = x_axis.reshape(-1)[: lon.shape[1]]
                if y_axis.ndim > 1:
                    y_axis = y_axis.reshape(-1)[: lon.shape[0]]
            else:
                x_axis = x_axis.reshape(-1)
                y_axis = y_axis.reshape(-1)
            # open_fst often attaches CF rlon/rlat + lon/lat but drops >>/^^.
            # Still need E poles on attrs for UV2WD / ll_to_xy (#37 Z→U UV).
            if grtyp in {"Z", "#", "E"} and not all(
                k in attrs for k in ("xlat1", "xlon1", "xlat2", "xlon2")
            ):
                axis_e_ig = extract_fst_axis_e_ig(obj)
                if axis_e_ig is not None:
                    from aether.rpn_grids import decode_egrid_ig_params

                    ig1, ig2, ig3, ig4 = axis_e_ig
                    xlat1, xlon1, xlat2, xlon2 = decode_egrid_ig_params(
                        ig1, ig2, ig3, ig4
                    )
                    attrs.update(
                        ig1=ig1,
                        ig2=ig2,
                        ig3=ig3,
                        ig4=ig4,
                        xlat1=xlat1,
                        xlon1=xlon1,
                        xlat2=xlat2,
                        xlon2=xlon2,
                    )
        elif x_from_1d is not None and y_from_1d is not None:
            x_axis, y_axis = x_from_1d, y_from_1d
        elif (
            lon is not None
            and lat is not None
            and lon.ndim == 2
            and looks_rectilinear(lon, lat)
        ):
            # Keep existing 2D lon/lat (already wrapped by extract_lon_lat); only
            # derive 1-D axes — remeshing was pure overhead (#40).
            x_axis = monotonic_lon_axis(lon[0, :].copy())
            y_axis = lat[:, 0].copy()
        elif lon is None:
            # boreal-io sometimes leaves >>/^^ as data_vars without CF lon/lat.
            ax, ay = extract_fst_positional_axes(obj)
            if ax is not None and ay is not None:
                has_e_poles = all(
                    k in attrs for k in ("xlat1", "xlon1", "xlat2", "xlon2")
                ) or any(
                    name in obj
                    for name in ("rotated_pole", "rotated_pole_yin", "rotated_pole_yang")
                )
                axis_e_ig = extract_fst_axis_e_ig(obj)
                if grtyp in {"Z", "#", "E"} and (has_e_poles or axis_e_ig is not None):
                    # Rotated Z/#: poles from rotated_pole OR >> grtyp=E igs (#37).
                    ni = int(attrs.get("ni", ax.size if ax.ndim == 1 else ax.shape[-1]))
                    nj = int(attrs.get("nj", ay.size if ay.ndim == 1 else ay.shape[0]))
                    if axis_e_ig is not None:
                        ig1, ig2, ig3, ig4 = axis_e_ig
                    else:
                        ig1 = int(attrs.get("ig1", 0) or 0)
                        ig2 = int(attrs.get("ig2", 0) or 0)
                        ig3 = int(attrs.get("ig3", 0) or 0)
                        ig4 = int(attrs.get("ig4", 0) or 0)
                    return registry.get(grtyp).from_rpn(
                        ni, nj, ig1=ig1, ig2=ig2, ig3=ig3, ig4=ig4, ax=ax, ay=ay
                    )
                if ax.ndim == 1 and ay.ndim == 1:
                    # Geographic positional axes (no E poles on >>).
                    x_axis = monotonic_lon_axis(ax)
                    y_axis = np.asarray(ay, dtype=np.float64).reshape(-1)
                    lon, lat = np.meshgrid(x_axis, y_axis, indexing="xy")
                    if float(np.nanmin(x_axis)) < 0.0:
                        lon = wrap_longitude(lon)
                else:
                    lon = wrap_longitude(np.asarray(ax, dtype=np.float64))
                    lat = np.asarray(ay, dtype=np.float64)
                    if lon.shape != lat.shape and lon.T.shape == lat.shape:
                        lon = lon.T
                    x_axis = y_axis = None

        try:
            handler = registry.get(grtyp)
        except GridError:
            from aether.grids.protocol import BaseGridHandler

            handler = BaseGridHandler()
            handler.grtyp = grtyp

        return handler.from_dataset(
            obj, attrs=attrs, lon=lon, lat=lat, x_axis=x_axis, y_axis=y_axis
        )

    @classmethod
    def from_rpn(
        cls,
        grtyp: str,
        ni: int,
        nj: int,
        *,
        ig1: int = 0,
        ig2: int = 0,
        ig3: int = 0,
        ig4: int = 0,
        ax: Optional[np.ndarray] = None,
        ay: Optional[np.ndarray] = None,
        lon0: float = -180.0,
        lat0: float = -90.0,
        dlon: float = 0.25,
        dlat: float = 0.25,
        clat: Optional[float] = None,
        clon: Optional[float] = None,
        d60: Optional[float] = None,
        dgrw: float = 0.0,
        latin1: Optional[float] = None,
        latin2: Optional[float] = None,
        yaxislon: Optional[float] = None,
        yaxislat: Optional[float] = None,
        xlat11: Optional[float] = None,
        xlon11: Optional[float] = None,
        dx_km: Optional[float] = None,
        dy_km: Optional[float] = None,
        idx: Optional[np.ndarray] = None,
    ) -> "Grid":
        """Construct from RPN-style descriptors via the GridHandler registry."""
        from aether import registry

        return registry.get(grtyp).from_rpn(
            ni,
            nj,
            ig1=ig1,
            ig2=ig2,
            ig3=ig3,
            ig4=ig4,
            ax=ax,
            ay=ay,
            lon0=lon0,
            lat0=lat0,
            dlon=dlon,
            dlat=dlat,
            clat=clat,
            clon=clon,
            d60=d60,
            dgrw=dgrw,
            latin1=latin1,
            latin2=latin2,
            yaxislon=yaxislon,
            yaxislat=yaxislat,
            xlat11=xlat11,
            xlon11=xlon11,
            dx_km=dx_km,
            dy_km=dy_km,
            idx=idx,
        )

    def lon_periodic(self) -> bool:
        """True when longitude wraps (global L/A/B/G or ~360° lon axis)."""
        from aether import registry

        try:
            return registry.get(self.grtyp).lon_periodic(self)
        except GridError:
            from aether.grids.protocol import BaseGridHandler

            return BaseGridHandler().lon_periodic(self)

    def ll_to_xy(self, lon: np.ndarray, lat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Map geographic lon/lat → fractional (x, y) indices in [0, nx) × [0, ny)."""
        from aether import registry

        try:
            return registry.get(self.grtyp).ll_to_xy(self, lon, lat)
        except GridError:
            from aether.grids.protocol import BaseGridHandler

            return BaseGridHandler().ll_to_xy(self, lon, lat)

    def xy_to_ll(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Map fractional (x, y) indices → geographic lon/lat (degrees).

        Indices are 0-based in ``[0, nx) × [0, ny)``. Half-indices (``i±0.5``)
        are cell corners (SPI ``fstdfield stats -project`` / ``-gridcell``).
        """
        from aether import registry

        try:
            return registry.get(self.grtyp).xy_to_ll(self, x, y)
        except GridError:
            from aether.grids.protocol import BaseGridHandler

            return BaseGridHandler().xy_to_ll(self, x, y)

    def grd_typ_s(self) -> str:
        """GEM ``GRD_TYP_S``: ``GU`` if longitude wraps, else ``LU``."""
        return "GU" if self.lon_periodic() else "LU"

    def bounds(self) -> Tuple[float, float, float, float]:
        """Geographic bbox ``(west, south, east, north)`` of cell **edges**.

        Periodic (wrap) grids match SPI ``georef limit`` + ``GRID_WRAP``:
        ``(-180, -90, 180, 90)``. Otherwise min/max of the footprint ring,
        not centre-mesh ``fingerprint`` lon/lat.

        **Crude AABB** — unsafe for tile culling on rotated **E** / **Y** / **U**
        when the lon span exceeds 180° (continuous rotated frame) or the edge
        ring undersamples poles. Prefer :meth:`intersects_lonlat_bbox` for
        USGS-style tile filters.
        """
        if self.lon_periodic():
            return (-180.0, -90.0, 180.0, 90.0)
        ring = self.footprint_polygon()
        lon = ring[:, 0]
        lat = ring[:, 1]
        return (
            float(np.nanmin(lon)),
            float(np.nanmin(lat)),
            float(np.nanmax(lon)),
            float(np.nanmax(lat)),
        )

    def footprint_polygon(self) -> np.ndarray:
        """Closed ``(N, 2)`` lon/lat ring of cell edges at ``i±0.5``, ``j±0.5``.

        Walks the outer boundary (SPI ``-gridcell`` / georef ``GeoRef_Cell2OGR``).
        Longitudes may leave ``[-180, 180)`` so the ring stays continuous across
        the dateline; split into rings in the consumer if a MultiPolygon is needed.

        On rotated E the ring can span >180° lon and may truncate high latitudes
        vs the interior mesh — do not treat it as a safe geographic footprint
        for AABB tile intersection; use :meth:`intersects_lonlat_bbox`.
        """
        nx, ny = self.nx, self.ny
        i_lo = np.full(ny + 1, -0.5, dtype=np.float64)
        i_hi = np.full(ny + 1, nx - 0.5, dtype=np.float64)
        j_lo = np.full(nx + 1, -0.5, dtype=np.float64)
        j_hi = np.full(nx + 1, ny - 0.5, dtype=np.float64)
        i_bot = np.linspace(-0.5, nx - 0.5, nx + 1)
        j_left = np.linspace(-0.5, ny - 0.5, ny + 1)
        lon_b, lat_b = self.xy_to_ll(i_bot, j_lo)
        lon_r, lat_r = self.xy_to_ll(i_hi, j_left)
        lon_t, lat_t = self.xy_to_ll(i_bot[::-1], j_hi)
        lon_l, lat_l = self.xy_to_ll(i_lo, j_left[::-1])
        lon = np.concatenate([lon_b, lon_r[1:], lon_t[1:], lon_l[1:]])
        lat = np.concatenate([lat_b, lat_r[1:], lat_t[1:], lat_l[1:]])
        lon = _unwrap_ring_lon(lon)
        ring = np.column_stack([lon, lat])
        if ring.shape[0] == 0:
            return ring
        if ring[0, 0] != ring[-1, 0] or ring[0, 1] != ring[-1, 1]:
            ring = np.vstack([ring, ring[0]])
        return ring

    def intersects_lonlat_bbox(
        self,
        west: float,
        south: float,
        east: float,
        north: float,
        *,
        n_edge: int = 9,
    ) -> bool:
        """True if this grid may overlap a geographic lon/lat bbox.

        Projection hit-test (SPI-style): sample the query bbox (corners + edge
        points) with ``ll_to_xy`` and accept if any finite index lands in
        ``[0, nx) × [0, ny)``. Also accept if any dest footprint-edge sample
        falls inside the bbox (dateline-aware via ±360° lon shifts).

        Prefer this over :meth:`bounds` AABB tests for rotated E/Y/U tile culling.
        """
        nx, ny = int(self.nx), int(self.ny)
        if nx < 1 or ny < 1:
            return False
        w, s, e, n = float(west), float(south), float(east), float(north)
        if s > n:
            s, n = n, s
        n_edge = max(2, int(n_edge))
        ys = np.linspace(s, n, n_edge)
        if e >= w:
            xs = np.linspace(w, e, n_edge)
        else:
            # Dateline-crossing query: sample west→180 and -180→east.
            n1 = max(2, n_edge // 2)
            xs = np.concatenate(
                [np.linspace(w, 180.0, n1), np.linspace(-180.0, e, n_edge - n1 + 1)]
            )
        lon_q = np.concatenate(
            [xs, xs, np.full(ys.size, w), np.full(ys.size, e), [w, e, w, e]]
        )
        lat_q = np.concatenate(
            [
                np.full(xs.size, s),
                np.full(xs.size, n),
                ys,
                ys,
                [s, s, n, n],
            ]
        )
        for shift in (0.0, -360.0, 360.0):
            di, dj = self.ll_to_xy(lon_q + shift, lat_q)
            di = np.asarray(di, dtype=np.float64).ravel()
            dj = np.asarray(dj, dtype=np.float64).ravel()
            ok = (
                np.isfinite(di)
                & np.isfinite(dj)
                & (di >= 0.0)
                & (di < float(nx))
                & (dj >= 0.0)
                & (dj < float(ny))
            )
            if np.any(ok):
                return True

        ring = self.footprint_polygon()
        if ring.size == 0:
            return False
        rl = ring[:, 0]
        rlat = ring[:, 1]
        for shift in (0.0, -360.0, 360.0):
            lon_s = rl + shift
            if e >= w:
                inside = (lon_s >= w) & (lon_s <= e) & (rlat >= s) & (rlat <= n)
            else:
                inside = ((lon_s >= w) | (lon_s <= e)) & (rlat >= s) & (rlat <= n)
            if np.any(inside):
                return True
        return False

    def cell_edges_1d(self) -> Tuple[np.ndarray, np.ndarray]:
        """Rectilinear cell-edge axes ``(lon_e, lat_e)`` of length ``nx+1``, ``ny+1``."""
        from aether.conservative import cell_edges_1d
        from aether.grids._common import looks_rectilinear

        if self.x_axis is None or self.y_axis is None or not looks_rectilinear(
            self.lon, self.lat
        ):
            raise GridError(
                "cell_edges_1d requires rectilinear x_axis/y_axis",
                grtyp=self.grtyp,
            )
        return cell_edges_1d(self.x_axis, clamp_lat=False), cell_edges_1d(
            self.y_axis, clamp_lat=True
        )

    def cell_corners(self) -> np.ndarray:
        """Per-cell corners shaped ``(ny, nx, 4, 2)`` as ``(lon, lat)``.

        Corner order: SW, SE, NE, NW in index space (``i±0.5``, ``j±0.5``),
        via ``xy_to_ll`` (SPI ``-gridcell``). Rectilinear L also matches
        ``cell_edges_1d`` midpoints.
        """
        ny, nx = self.ny, self.nx
        ii = np.arange(nx, dtype=np.float64)[None, :]
        jj = np.arange(ny, dtype=np.float64)[:, None]
        corners = np.empty((ny, nx, 4, 2), dtype=np.float64)
        for k, (di, dj) in enumerate(
            ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))
        ):
            lon, lat = self.xy_to_ll(
                np.broadcast_to(ii + di, (ny, nx)).copy(),
                np.broadcast_to(jj + dj, (ny, nx)).copy(),
            )
            corners[:, :, k, 0] = lon
            corners[:, :, k, 1] = lat
        return corners

    def cut(
        self, start: Tuple[int, int], end: Tuple[int, int]
    ) -> "Grid":
        """Inclusive 0-based index window as a new RPN subgrid (not a remap)."""
        from aether.cut import cut_grid

        return cut_grid(self, start, end)

    def spacing(
        self,
        axis: Optional[str] = None,
        *,
        difference_type: str = "centered",
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Neighbour dx/dy in metres via haversine on ``xy_to_ll``.

        ``dx, dy = g.spacing(difference_type="centered")`` each ``(ny, nx)``.
        ``g.spacing(axis="x", difference_type="forward")`` returns one array.
        Unknown ``axis`` / ``difference_type`` raises ``GridError``.

        Earth radius: N/S ``attrs["ps_earth_radius"]`` or ``6.371e6``; else
        ``6371000.0`` (GeoRef / RPN). Y is never periodic; X wraps iff ``lon_periodic()``.
        """
        from aether.spacing import grid_spacing

        return grid_spacing(self, axis=axis, difference_type=difference_type)

    def fst_descriptors(self) -> Dict[str, Any]:
        """RPN identity for FST writers: ``grtyp``, ``ig1..ig4``, ``ni``, ``nj``, ``ax``, ``ay``.

        Does not write FST. ``ax``/``ay`` are ``>>``/``^^`` arrays when present.
        """
        ax = self.attrs.get("ax")
        ay = self.attrs.get("ay")
        if ax is None:
            ax = self.x_axis if self.x_axis is not None else self.lon
        if ay is None:
            ay = self.y_axis if self.y_axis is not None else self.lat
        return {
            "grtyp": self.grtyp,
            "ig1": int(self.attrs.get("ig1", 0)),
            "ig2": int(self.attrs.get("ig2", 0)),
            "ig3": int(self.attrs.get("ig3", 0)),
            "ig4": int(self.attrs.get("ig4", 0)),
            "ni": int(self.attrs.get("ni", self.nx)),
            "nj": int(self.attrs.get("nj", self.ny)),
            "ax": np.asarray(ax, dtype=np.float64),
            "ay": np.asarray(ay, dtype=np.float64),
        }


def _unwrap_ring_lon(lon: np.ndarray) -> np.ndarray:
    x = np.asarray(lon, dtype=np.float64).copy()
    if x.size <= 1:
        return x
    for i in range(1, x.size):
        while x[i] - x[i - 1] > 180.0:
            x[i] -= 360.0
        while x[i] - x[i - 1] < -180.0:
            x[i] += 360.0
    return x


class grids:
    """Namespace of common destination / source constructors."""

    @staticmethod
    def global_latlon(
        lon_min: float = -180.0,
        lon_max: float = 180.0,
        lat_min: float = -90.0,
        lat_max: float = 90.0,
        dlon: float = 0.25,
        dlat: float = 0.25,
    ) -> Grid:
        """Regular global lat-lon with lon in [lon_min, lon_max)."""
        if dlon <= 0 or dlat <= 0:
            raise GridError("dlon/dlat must be positive")
        nlon = int(np.floor((lon_max - lon_min) / dlon + 1e-9))
        nlat = int(np.floor((lat_max - lat_min) / dlat + 1e-9)) + 1
        if nlon < 1 or nlat < 1:
            raise GridError("empty global_latlon grid")
        lon1d = lon_min + dlon * np.arange(nlon, dtype=np.float64)
        lat1d = lat_min + dlat * np.arange(nlat, dtype=np.float64)
        lat1d = np.clip(lat1d, -90.0, 90.0)
        lon2d, lat2d = np.meshgrid(wrap_longitude(lon1d), lat1d, indexing="xy")
        return Grid(
            lon2d,
            lat2d,
            grtyp="L",
            attrs={"dlon": dlon, "dlat": dlat, "lon_min": lon_min, "lon_max": lon_max},
            x_axis=lon1d,
            y_axis=lat1d,
        )

    @staticmethod
    def latlon(
        lon: Sequence[float],
        lat: Sequence[float],
    ) -> Grid:
        lon1d = wrap_longitude(np.asarray(lon, dtype=np.float64))
        lat1d = np.asarray(lat, dtype=np.float64)
        lon2d, lat2d = np.meshgrid(lon1d, lat1d, indexing="xy")
        return Grid(lon2d, lat2d, grtyp="L", x_axis=lon1d, y_axis=lat1d)

    @staticmethod
    def wms_tile(
        west: float,
        south: float,
        east: float,
        north: float,
        width: int,
        height: int,
        *,
        sample: str = "origin",
        row0: str = "north",
        grtyp: str = "Y",
    ) -> Grid:
        """Destination mesh for a WMS GetMap tile (lon/lat degrees, EPSG:4326).

        ``sample="origin"`` (default; alias ``"spi"``) matches SPI/Tcl CMCDataServer
        GetMap/GetFeatureInfo: pixel ``(i, j)`` at the northwest corner of that
        pixel, ``lon = west + i/width * (east-west)`` (last sample at
        ``east - dx``, not the east edge). ``sample="endpoints"`` is inclusive
        linspace (bbox corners) and is **not** SPI. ``sample="centers"`` is OGC
        pixel centres.

        ``row0="north"`` puts image row 0 at ``north`` (PNG / WMS convention).
        Origin latitudes are ``north - j/height * (north-south)`` in that case;
        do not reverse a south-to-north ``arange``.

        Returned grid is a 2D query mesh. Default ``grtyp="Y"`` because this is not
        a regular L source with RPN ig1..ig4. ``x_axis``/``y_axis`` are set when the
        mesh is separable (always true for this constructor) so L-style
        ``ll_to_xy`` still works if ``grtyp="L"`` is requested.

        Longitude is wrapped to ``[-180, 180)`` (so ``+180`` becomes ``-180``).
        ``x_axis`` is wrapped the same way as ``lon``.
        """
        if int(width) < 1 or int(height) < 1:
            raise GridError("wms_tile width/height must be ≥ 1")
        sample_key = str(sample).strip().lower()
        if sample_key == "spi":
            sample_key = "origin"
        row0_key = str(row0).strip().lower()
        if row0_key not in ("north", "south"):
            raise GridError(f"unknown row0={row0!r}")
        w = int(width)
        h = int(height)
        west_f = float(west)
        south_f = float(south)
        east_f = float(east)
        north_f = float(north)
        if sample_key == "origin":
            xs = west_f + np.arange(w, dtype=np.float64) / float(w) * (
                east_f - west_f
            )
            dlat = north_f - south_f
            if row0_key == "north":
                ys = north_f - np.arange(h, dtype=np.float64) / float(h) * dlat
            else:
                ys = south_f + np.arange(h, dtype=np.float64) / float(h) * dlat
        elif sample_key == "endpoints":
            xs = np.linspace(west_f, east_f, w, dtype=np.float64)
            ys_s_to_n = np.linspace(south_f, north_f, h, dtype=np.float64)
            ys = ys_s_to_n[::-1].copy() if row0_key == "north" else ys_s_to_n
        elif sample_key == "centers":
            if north_f < south_f:
                raise GridError("wms_tile north must be ≥ south for sample='centers'")
            dx = (east_f - west_f) / float(w)
            dy = (north_f - south_f) / float(h)
            xs = west_f + dx * (np.arange(w, dtype=np.float64) + 0.5)
            ys_s_to_n = south_f + abs(dy) * (
                np.arange(h, dtype=np.float64) + 0.5
            )
            ys = ys_s_to_n[::-1].copy() if row0_key == "north" else ys_s_to_n
        else:
            raise GridError(f"unknown sample={sample!r}")
        xs_w = wrap_longitude(xs)
        lon2d, lat2d = np.meshgrid(xs_w, ys, indexing="xy")
        return Grid(
            lon2d,
            lat2d,
            grtyp=str(grtyp).strip().upper() or "Y",
            x_axis=xs_w,
            y_axis=ys,
            attrs={
                "wms_west": float(west),
                "wms_south": float(south),
                "wms_east": float(east),
                "wms_north": float(north),
                "wms_sample": sample_key,
                "wms_row0": row0_key,
            },
        )

    @staticmethod
    def reduced_gaussian(
        name: str = "N320",
        *,
        pl: Optional[Sequence[int]] = None,
    ) -> Grid:
        """ECMWF reduced Gaussian source grid (``N320``, ``O96``, …).

        Classic ``N*`` uses embedded Atlas ``pl`` tables (N16/N48/N320).
        Octahedral ``O*`` uses the ``20+4j`` formula. Pass ``pl=`` (length ``2N``,
        north→south) to override.
        """
        from aether.grids._reduced_gg import build_reduced_gg_grid

        return build_reduced_gg_grid(name, pl=pl)
