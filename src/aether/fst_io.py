"""Helpers for boreal-io ``open_fst`` results and positional ``>>``/``^^`` axes."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np

_AXIS_NOMVARS = frozenset({"^^", ">>", "^>", "!!", "!!SF", "HY", ">>^^"})
_POSITIONAL_GRTYPS = frozenset({"O", "X"})
_TIC_TAC_1D = frozenset({"Z", "#", "E", "Y", "L"})


@dataclass(frozen=True)
class HashTile:
    """One grtyp ``#`` window into a parent ``>>``/``^^`` mesh."""

    grid: Any
    field: np.ndarray
    ig3: int
    ig4: int
    nomvar: str = "ME"


def hash_tile_axes(
    ax_parent: np.ndarray,
    ay_parent: np.ndarray,
    ni: int,
    nj: int,
    ig3: int,
    ig4: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Slice parent ``>>``/``^^`` for a 1-based ``#`` window (``ig3``/``ig4`` origin).

    Returns length-``ni`` / ``nj`` axis views. Does **not** apply E-rotation —
    callers must build ``Grid.from_rpn("#", ..., ig1=0, ig2=0, ig3=0, ig4=0)``.
    """
    ax = np.asarray(ax_parent, dtype=np.float64).reshape(-1)
    ay = np.asarray(ay_parent, dtype=np.float64).reshape(-1)
    i0 = int(ig3) - 1
    j0 = int(ig4) - 1
    if i0 < 0 or j0 < 0:
        raise ValueError(f"hash window ig3/ig4 must be 1-based; got {ig3}, {ig4}")
    if i0 + int(ni) > ax.size or j0 + int(nj) > ay.size:
        raise ValueError(
            f"hash window [{i0}:{i0 + int(ni)}, {j0}:{j0 + int(nj)}] exceeds "
            f"parent axes ax={ax.size} ay={ay.size}"
        )
    return ax[i0 : i0 + int(ni)].copy(), ay[j0 : j0 + int(nj)].copy()


def grid_from_hash_window(
    ax_parent: np.ndarray,
    ay_parent: np.ndarray,
    ni: int,
    nj: int,
    ig3: int,
    ig4: int,
):
    """Build a ``#`` Grid for one USGS-style window (``ig*=0``, sliced axes)."""
    from aether.grid import Grid

    ax, ay = hash_tile_axes(ax_parent, ay_parent, ni, nj, ig3, ig4)
    # Nonzero ig on Z/# selects E-rotation — window origins must not be passed.
    return Grid.from_rpn("#", int(ni), int(nj), ax=ax, ay=ay, ig1=0, ig2=0, ig3=0, ig4=0)


def pick_open_dataset(datasets: Sequence[Any]):
    """Prefer the group with the largest ``vertical`` size.

    ``open_fst(..., nomvars=["TT"])`` often returns HYBRID (1 level) then
    PRESSURE (many levels). Taking ``datasets[0]`` silently regrids the
    singleton while still paying to build both groups.
    """
    if not datasets:
        raise ValueError("empty open_fst result")
    return max(datasets, key=lambda d: int(d.sizes.get("vertical", 0)))


def load_positional_axes_from_fst(
    path: Union[str, Path],
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Load 2D ``>>`` / ``^^`` lon/lat for positional grids (``O`` / ``X``).

    Positional records are often tagged ``datyp=0`` but store IEEE floats;
    unpack with ``datyp=5`` in that case (matches librmn/georef reads).
    """
    from boreal.io.xarray.decode import unpack_record_from_path
    from boreal.io.xarray.headers import index_headers

    path = Path(path)
    hdr = index_headers(str(path))
    axes: dict[str, np.ndarray] = {}
    ni = nj = 0
    for nom in (">>", "^^"):
        rows = hdr.loc[hdr.nomvar.astype(str).str.strip() == nom]
        if rows.empty:
            raise ValueError(f"{path}: missing positional {nom!r}")
        row = rows.iloc[0]
        ni = int(row.ni)
        nj = int(row.nj)
        datyp = int(row.datyp)
        if datyp == 0:
            datyp = 5
        payload = unpack_record_from_path(
            str(row.get("path", path)),
            addr=int(row.addr),
            lng=int(row.lng),
            ni=ni,
            nj=nj,
            nk=int(row.get("nk", 1) or 1),
            datyp=datyp,
            nbits=int(row.nbits),
        )
        axes[nom] = np.asarray(payload, dtype=np.float64).reshape(nj, ni)
    return axes[">>"], axes["^^"], ni, nj


def load_o_axes_from_fst(
    path: Union[str, Path],
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Alias for :func:`load_positional_axes_from_fst` (ORCA / tripole)."""
    return load_positional_axes_from_fst(path)


def grid_from_o_fst(path: Union[str, Path]):
    """Build an aether ``Grid`` (grtyp ``O``) from a live / CI FST file."""
    from aether.grid import Grid

    lon, lat, ni, nj = load_positional_axes_from_fst(path)
    return Grid.from_rpn("O", ni, nj, ax=lon, ay=lat)


def grid_from_x_fst(path: Union[str, Path]):
    """Build an aether ``Grid`` (grtyp ``X``) from a live / CI FST file."""
    from aether.grid import Grid

    lon, lat, ni, nj = load_positional_axes_from_fst(path)
    return Grid.from_rpn("X", ni, nj, ax=lon, ay=lat)


def attach_positional_lonlat(
    ds: Any,
    path: Optional[Union[str, Path]] = None,
    *,
    grtyps: frozenset = _POSITIONAL_GRTYPS,
) -> Any:
    """Attach 2D lon/lat coords when ``open_fst`` skipped positional axes.

    boreal-io skips ``>>``/``^^`` when they are 2D (not length-``ni``/``nj``
    1-D). Call after ``open_fst`` for ``grtyp`` in ``O`` / ``X``.
    """
    got = str(ds.attrs.get("grtyp", "")).strip().upper()
    if got not in grtyps:
        return ds
    if "lon" in ds.coords or "lon" in ds:
        return ds
    src = path
    if src is None:
        src = ds.attrs.get("fst_path") or ds.attrs.get("path")
    if src is None:
        raise ValueError("attach_positional_lonlat needs path= or ds.attrs fst_path")
    lon, lat, _ni, _nj = load_positional_axes_from_fst(src)
    if "y" in ds.dims and "x" in ds.dims:
        ysz, xsz = int(ds.sizes["y"]), int(ds.sizes["x"])
        if lon.shape != (ysz, xsz):
            if lon.T.shape == (ysz, xsz):
                lon, lat = lon.T, lat.T
            else:
                raise ValueError(
                    f"positional axes {lon.shape} incompatible with ds y,x {(ysz, xsz)}"
                )
        ds = ds.assign_coords(lon=(("y", "x"), lon), lat=(("y", "x"), lat))
    else:
        ds = ds.assign_coords(lon=(("j", "i"), lon), lat=(("j", "i"), lat))
    ds["lon"].attrs.update({"units": "degrees_east", "standard_name": "longitude"})
    ds["lat"].attrs.update({"units": "degrees_north", "standard_name": "latitude"})
    return ds


def attach_o_lonlat(
    ds: Any,
    path: Optional[Union[str, Path]] = None,
) -> Any:
    """Attach 2D lon/lat for ``grtyp=='O'`` (see :func:`attach_positional_lonlat`)."""
    return attach_positional_lonlat(ds, path=path, grtyps=frozenset({"O"}))


def attach_x_lonlat(
    ds: Any,
    path: Optional[Union[str, Path]] = None,
) -> Any:
    """Attach 2D lon/lat for ``grtyp=='X'`` (see :func:`attach_positional_lonlat`)."""
    return attach_positional_lonlat(ds, path=path, grtyps=frozenset({"X"}))


def _unpack_fst_record(path: Path, row: Any) -> np.ndarray:
    from boreal.io.xarray.decode import unpack_record_from_path

    ni = int(row.ni)
    nj = int(row.nj)
    datyp = int(row.datyp)
    if datyp == 0:
        datyp = 5
    payload = unpack_record_from_path(
        str(row.get("path", path)),
        addr=int(row.addr),
        lng=int(row.lng),
        ni=ni,
        nj=nj,
        nk=int(row.get("nk", 1) or 1),
        datyp=datyp,
        nbits=int(row.nbits),
    )
    arr = np.asarray(payload, dtype=np.float64)
    if nj <= 1 or ni <= 1:
        return arr.reshape(-1)
    return arr.reshape(nj, ni)


def _etiket_str(row: Any) -> str:
    return str(getattr(row, "etiket", "") or "").strip()


def pick_tac_for_tic(tac: Any, trow: Any) -> Any:
    """Return the ``^^`` row matching ``>>`` tip-tac ips, preferring same etiket.

    When several ``^^`` share ``(ip1, ip2, ip3)`` (e.g. ``E1`` vs
    ``E1REFORECAST``), pick the etiket that matches ``trow`` before ``iloc[0]``.
    """
    match = tac[(tac.ip1 == trow.ip1) & (tac.ip2 == trow.ip2) & (tac.ip3 == trow.ip3)]
    if match.empty:
        return None
    if len(match) == 1:
        return match.iloc[0]
    want = _etiket_str(trow)
    if want:
        same = match[match.etiket.astype(str).str.strip() == want]
        if not same.empty:
            return same.iloc[0]
    return match.iloc[0]


def _index_headers_or_raise(path: Path, *, api: str):
    """Load FST headers; fail clearly when the path or table is unusable.

    ``boreal-io`` ``index_headers`` returns an empty columnless DataFrame for a
    missing path, which would otherwise become ``AttributeError: nomvar``.
    """
    from aether.errors import GridError

    try:
        from boreal.io.xarray.headers import index_headers
    except ImportError as exc:
        raise ImportError(f"{api} requires boreal-io") from exc

    if not path.is_file():
        raise FileNotFoundError(f"{api}: FST not found: {path}")
    hdr = index_headers(str(path))
    if hdr.empty or "nomvar" not in getattr(hdr, "columns", ()):
        raise GridError(
            f"{path}: no usable FST headers (empty or missing nomvar column)",
            path=str(path),
        )
    return hdr


def grids_from_fst(path: Union[str, Path]) -> List[Any]:
    """One ``Grid`` per independent mesh in an FST gridfile (GenPhysX ``GridGet``).

    If ``>>``/``^^`` pairs exist: one Grid per unique ``(ip1, ip2, ip3)``
    (duplicate IPs warn and skip). Else: first **data** record (descriptors
    skipped). Yin and Yan are **not** merged into a U Grid.
    """
    from aether.errors import GridError
    from aether.grid import Grid

    path = Path(path)
    hdr = _index_headers_or_raise(path, api="grids_from_fst")
    nom = hdr.nomvar.astype(str).str.strip()
    tic = hdr.loc[nom == ">>"]
    tac = hdr.loc[nom == "^^"]
    out: List[Any] = []
    if not tic.empty and not tac.empty:
        seen: set[tuple[int, int, int]] = set()
        for _, trow in tic.iterrows():
            key = (int(trow.ip1), int(trow.ip2), int(trow.ip3))
            if key in seen:
                warnings.warn(
                    f"{path}: duplicate >> ip1/ip2/ip3={key}, skipping",
                    stacklevel=2,
                )
                continue
            seen.add(key)
            arow = pick_tac_for_tic(tac, trow)
            if arow is None:
                warnings.warn(
                    f"{path}: no ^^ matching >> ip{key}, skipping",
                    stacklevel=2,
                )
                continue
            ax = _unpack_fst_record(path, trow)
            ay = _unpack_fst_record(path, arow)
            gtyp = str(trow.grtyp).strip().upper() or "Z"
            ig = dict(
                ig1=int(trow.ig1),
                ig2=int(trow.ig2),
                ig3=int(trow.ig3),
                ig4=int(trow.ig4),
            )
            if ax.ndim == 2 or ay.ndim == 2:
                mesh = ax if ax.ndim == 2 else ay
                nj, ni = int(mesh.shape[0]), int(mesh.shape[1])
                if gtyp not in _POSITIONAL_GRTYPS:
                    gtyp = "X"
                out.append(Grid.from_rpn(gtyp, ni, nj, ax=ax, ay=ay, **ig))
            else:
                ni, nj = int(ax.size), int(ay.size)
                if gtyp not in _TIC_TAC_1D:
                    gtyp = "Z"
                out.append(Grid.from_rpn(gtyp, ni, nj, ax=ax, ay=ay, **ig))
        if out:
            return out
    data = hdr.loc[~nom.isin(_AXIS_NOMVARS)]
    if data.empty:
        raise GridError(f"{path}: no >>/^^ pair or data records", path=str(path))
    for _, row in data.iterrows():
        gtyp = str(row.grtyp).strip().upper() or "L"
        if gtyp == "U":
            continue
        return [
            Grid.from_rpn(
                gtyp,
                int(row.ni),
                int(row.nj),
                ig1=int(row.ig1),
                ig2=int(row.ig2),
                ig3=int(row.ig3),
                ig4=int(row.ig4),
            )
        ]
    raise GridError(
        f"{path}: Yin–Yang U dest is not built by grids_from_fst; "
        "generate Yin and Yan separately or use Regridder.from_yin_yang",
        path=str(path),
        grtyp="U",
    )


def grids_from_fst_hash_tiles(
    path: Union[str, Path],
    *,
    nomvar: str = "ME",
) -> List[HashTile]:
    """Expand grtyp ``#`` data windows into per-tile ``Grid`` + field.

    USGS topo FSTs store many ``#`` records that are windows into a parent
    ``>>``/``^^`` (often ``L``) mesh: ``ig1``/``ig2`` select the axis pair
    (matched to ``>>.ip1`` / ``^^.ip1``); **1-based** ``ig3``/``ig4`` are the
    window origin; ``ni``/``nj`` is the tile size.

    Each returned :class:`HashTile` uses ``Grid.from_rpn("#", ..., ig*=0)`` with
    sliced geographic axes. Passing the window ``ig3``/``ig4`` as E poles would
    corrupt lon/lat — do not do that.
    """
    from aether.errors import GridError

    path = Path(path)
    hdr = _index_headers_or_raise(path, api="grids_from_fst_hash_tiles")
    nom = hdr.nomvar.astype(str).str.strip()
    tic = hdr.loc[nom == ">>"]
    tac = hdr.loc[nom == "^^"]
    if tic.empty or tac.empty:
        raise GridError(f"{path}: need >>/^^ parent axes for # tiles", path=str(path))

    want = str(nomvar).strip()
    data = hdr.loc[(nom == want) & (hdr.grtyp.astype(str).str.strip() == "#")]
    if data.empty:
        # Fall back: any # data nomvar.
        data = hdr.loc[(~nom.isin(_AXIS_NOMVARS)) & (hdr.grtyp.astype(str).str.strip() == "#")]
    if data.empty:
        raise GridError(f"{path}: no grtyp # records", path=str(path), grtyp="#")

    # Cache parent axes by (ip1, ip2, ip3) and by ip1 alone (ig1/ig2 selectors).
    parents: dict[tuple[int, int, int], Tuple[np.ndarray, np.ndarray]] = {}
    by_ip1: dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for _, trow in tic.iterrows():
        key = (int(trow.ip1), int(trow.ip2), int(trow.ip3))
        match = tac[(tac.ip1 == trow.ip1) & (tac.ip2 == trow.ip2) & (tac.ip3 == trow.ip3)]
        if match.empty:
            continue
        ax = _unpack_fst_record(path, trow)
        ay = _unpack_fst_record(path, match.iloc[0])
        ax1 = np.asarray(ax, dtype=np.float64).reshape(-1)
        ay1 = np.asarray(ay, dtype=np.float64).reshape(-1)
        parents[key] = (ax1, ay1)
        by_ip1[int(trow.ip1)] = (ax1, ay1)

    out: List[HashTile] = []
    for _, row in data.iterrows():
        ig1, ig2 = int(row.ig1), int(row.ig2)
        ig3, ig4 = int(row.ig3), int(row.ig4)
        ni, nj = int(row.ni), int(row.nj)
        ax_parent = ay_parent = None
        # Common USGS: ig1/ig2 are ip1 of >> / ^^ (often same ip1).
        if ig1 in by_ip1:
            ax_parent, ay_parent = by_ip1[ig1]
        elif parents:
            ax_parent, ay_parent = next(iter(parents.values()))
        if ax_parent is None or ay_parent is None:
            warnings.warn(
                f"{path}: # tile ig1={ig1} ig2={ig2} has no parent >>/^^; skip",
                stacklevel=2,
            )
            continue
        try:
            grid = grid_from_hash_window(ax_parent, ay_parent, ni, nj, ig3, ig4)
        except ValueError as exc:
            warnings.warn(f"{path}: skip # window: {exc}", stacklevel=2)
            continue
        field = _unpack_fst_record(path, row)
        field = np.asarray(field, dtype=np.float64).reshape(nj, ni)
        out.append(
            HashTile(
                grid=grid,
                field=field,
                ig3=ig3,
                ig4=ig4,
                nomvar=str(row.nomvar).strip(),
            )
        )
    if not out:
        raise GridError(f"{path}: no usable # hash tiles", path=str(path), grtyp="#")
    return out
