"""Load d.cstintrp ``-uwgdir`` Fortran sequential-unformatted weight files.

Ops files (see ``intrp_getput_premap_wgt``) store::

    numwgt; nwgt(nx,ny); wgt(numwgt,nx,ny); iwgt; jwgt; mwgt(nx,ny)

as gfortran sequential records (4-byte markers). GESPS YY files on disk are
big-endian. Indices ``iwgt``/``jwgt`` are 1-based source ``(i,j)``.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from aether.errors import WeightError
from aether.weights import Weights


def _pack_i(n: int, endian: str) -> bytes:
    return struct.pack(endian + "i", int(n))


def write_fortran_record(buf: bytearray, payload: bytes, *, endian: str = ">") -> None:
    n = len(payload)
    buf.extend(_pack_i(n, endian))
    buf.extend(payload)
    buf.extend(_pack_i(n, endian))


def _read_marker(fh, endian: str) -> int:
    raw = fh.read(4)
    if len(raw) < 4:
        raise WeightError("truncated Fortran record marker")
    return int(struct.unpack(endian + "i", raw)[0])


def read_fortran_record(fh, *, endian: str, dtype: np.dtype, shape: Tuple[int, ...]):
    """Read one sequential-unformatted record into a Fortran-order array."""
    n = _read_marker(fh, endian)
    payload = fh.read(n)
    if len(payload) != n:
        raise WeightError(f"truncated Fortran record: want {n} got {len(payload)}")
    n2 = _read_marker(fh, endian)
    if n2 != n:
        raise WeightError(f"Fortran record marker mismatch {n} vs {n2}")
    arr = np.frombuffer(payload, dtype=dtype)
    expect = int(np.prod(shape))
    if arr.size != expect:
        raise WeightError(
            f"record size {arr.size} != shape {shape} ({expect})",
            n_src=shape[0] if shape else None,
        )
    return np.reshape(arr, shape, order="F").copy()


def detect_uwgdir_endian(path: Union[str, Path]) -> str:
    """First record is scalar ``numwgt`` (4-byte int) → marker length 4."""
    with open(path, "rb") as fh:
        raw = fh.read(4)
    if len(raw) < 4:
        raise WeightError(f"empty weight file: {path}")
    be = int(struct.unpack(">i", raw)[0])
    le = int(struct.unpack("<i", raw)[0])
    if be == 4:
        return ">"
    if le == 4:
        return "<"
    raise WeightError(f"unrecognised Fortran record marker in {path}: be={be} le={le}")


def parse_wgt_filename(name: str) -> Dict[str, int]:
    """Extract ni/nj and panel index from a ``wgt_*`` / ``wgta_*`` basename."""
    parts = Path(name).name.split("_")
    blocks: List[Dict[str, Any]] = []
    i = 0
    while i < len(parts):
        if parts[i] in {"U", "O"} and i + 7 <= len(parts):
            try:
                igs = [int(parts[i + k]) for k in range(1, 7)]
            except ValueError:
                i += 1
                continue
            blocks.append(
                {
                    "grtyp": parts[i],
                    "ni": igs[4],
                    "nj": igs[5],
                    "end": i + 7,
                }
            )
            i += 7
            continue
        i += 1
    if len(blocks) < 2:
        raise WeightError(f"cannot parse src/dst grids from {name}")
    src, dst = blocks[0], blocks[-1]
    trail: List[int] = []
    for p in parts[dst["end"] :]:
        try:
            trail.append(int(p))
        except ValueError:
            continue
    if not trail:
        raise WeightError(f"cannot parse panel index from {name}")
    if len(trail) >= 3:
        ip1, panel, extra = trail[-3], trail[-2], trail[-1]
    elif len(trail) == 2:
        ip1, panel, extra = 0, trail[0], trail[1]
    else:
        ip1, panel, extra = 0, trail[0], 1
    prefix = Path(name).name.split("_")[0]
    return {
        "src_ni": int(src["ni"]),
        "src_nj": int(src["nj"]),
        "dst_ni": int(dst["ni"]),
        "dst_nj": int(dst["nj"]),
        "src_grtyp": str(src["grtyp"]),
        "dst_grtyp": str(dst["grtyp"]),
        "prefix": prefix,
        "panel": int(panel),
        "extra": int(extra),
        "ip1": int(ip1),
    }


def read_cstintrp_wgt(
    path: Union[str, Path],
    *,
    src_ni: int,
    src_nj: int,
    dst_ni: int,
    dst_nj: int,
    endian: Optional[str] = None,
) -> Weights:
    """Parse one ``wgt_*`` file into dest-major COO ``Weights``.

    ``src_ni``/``dst_ni`` are Fortran ``nx`` (aether ``Grid.nx``).
    """
    path = Path(path)
    end = endian or detect_uwgdir_endian(path)
    i32 = np.dtype(end + "i4")
    f64 = np.dtype(end + "f8")
    with open(path, "rb") as fh:
        numwgt_a = read_fortran_record(fh, endian=end, dtype=i32, shape=(1,))
        numwgt = int(numwgt_a[0])
        nwgt = read_fortran_record(
            fh, endian=end, dtype=i32, shape=(dst_ni, dst_nj)
        )
        wgt = read_fortran_record(
            fh, endian=end, dtype=f64, shape=(numwgt, dst_ni, dst_nj)
        )
        iwgt = read_fortran_record(
            fh, endian=end, dtype=i32, shape=(numwgt, dst_ni, dst_nj)
        )
        jwgt = read_fortran_record(
            fh, endian=end, dtype=i32, shape=(numwgt, dst_ni, dst_nj)
        )
        mwgt = read_fortran_record(
            fh, endian=end, dtype=i32, shape=(dst_ni, dst_nj)
        )
    # Dest C-order (ny, nx) = (dst_nj, dst_ni); src same.
    n_src = int(src_ni) * int(src_nj)
    n_dst = int(dst_ni) * int(dst_nj)
    i_idx = np.arange(dst_ni, dtype=np.int64)[:, None]
    j_idx = np.arange(dst_nj, dtype=np.int64)[None, :]
    dest = j_idx * dst_ni + i_idx
    wet = np.asarray(mwgt, dtype=np.int32) != 0
    nw = np.asarray(nwgt, dtype=np.int32)
    row_parts: List[np.ndarray] = []
    col_parts: List[np.ndarray] = []
    val_parts: List[np.ndarray] = []
    for k in range(numwgt):
        ok = wet & (nw > k)
        is_ = np.asarray(iwgt[k], dtype=np.int64) - 1
        js = np.asarray(jwgt[k], dtype=np.int64) - 1
        wk = np.asarray(wgt[k], dtype=np.float64)
        ok = ok & (is_ >= 0) & (is_ < src_ni) & (js >= 0) & (js < src_nj) & (wk != 0.0)
        if not np.any(ok):
            continue
        row_parts.append(dest[ok])
        col_parts.append(js[ok] * src_ni + is_[ok])
        val_parts.append(wk[ok])
    if row_parts:
        rows = np.concatenate(row_parts)
        cols = np.concatenate(col_parts)
        vals = np.concatenate(val_parts)
    else:
        rows = np.empty(0, dtype=np.int64)
        cols = np.empty(0, dtype=np.int64)
        vals = np.empty(0, dtype=np.float64)
    return Weights(
        row=rows,
        col=cols,
        weight=vals,
        n_src=n_src,
        n_dst=n_dst,
        method="mixt",
        meta={
            "uwgdir": str(path),
            "numwgt": numwgt,
            "endian": end,
        },
    )


def write_cstintrp_wgt(
    path: Union[str, Path],
    weights: Weights,
    *,
    src_ni: int,
    src_nj: int,
    dst_ni: int,
    dst_nj: int,
    endian: str = ">",
    numwgt: Optional[int] = None,
) -> None:
    """Write COO weights as a cstintrp ``uwgdir`` file (tests / round-trip)."""
    n_src = src_ni * src_nj
    n_dst = dst_ni * dst_nj
    if weights.n_src != n_src or weights.n_dst != n_dst:
        raise WeightError(
            "Weights n_src/n_dst do not match grid sizes",
            n_src=weights.n_src,
            n_dst=weights.n_dst,
        )
    counts = np.bincount(weights.row, minlength=n_dst) if weights.row.size else np.zeros(
        n_dst, dtype=np.int64
    )
    nw_max = int(numwgt) if numwgt is not None else int(counts.max() if counts.size else 1)
    nw_max = max(nw_max, 1)
    nwgt = np.zeros((dst_ni, dst_nj), dtype=np.int32, order="F")
    mwgt = np.zeros((dst_ni, dst_nj), dtype=np.int32, order="F")
    wgt = np.zeros((nw_max, dst_ni, dst_nj), dtype=np.float64, order="F")
    iwgt = np.ones((nw_max, dst_ni, dst_nj), dtype=np.int32, order="F")
    jwgt = np.ones((nw_max, dst_ni, dst_nj), dtype=np.int32, order="F")
    slot = np.zeros((dst_ni, dst_nj), dtype=np.int32)
    for r, c, w in zip(weights.row, weights.col, weights.weight):
        j, i = divmod(int(r), dst_ni)
        js, is_ = divmod(int(c), src_ni)
        k = int(slot[i, j])
        if k >= nw_max:
            continue
        wgt[k, i, j] = float(w)
        iwgt[k, i, j] = is_ + 1
        jwgt[k, i, j] = js + 1
        slot[i, j] = k + 1
        nwgt[i, j] = k + 1
        mwgt[i, j] = 1
    buf = bytearray()
    write_fortran_record(buf, struct.pack(endian + "i", nw_max), endian=endian)

    def _arr_bytes(a: np.ndarray, dt: str) -> bytes:
        return np.asfortranarray(a).astype(endian + dt, copy=False).tobytes(order="F")

    write_fortran_record(buf, _arr_bytes(nwgt, "i4"), endian=endian)
    write_fortran_record(buf, _arr_bytes(wgt, "f8"), endian=endian)
    write_fortran_record(buf, _arr_bytes(iwgt, "i4"), endian=endian)
    write_fortran_record(buf, _arr_bytes(jwgt, "i4"), endian=endian)
    write_fortran_record(buf, _arr_bytes(mwgt, "i4"), endian=endian)
    Path(path).write_bytes(bytes(buf))


def list_uwgdir_files(uwgdir: Union[str, Path]) -> List[Path]:
    d = Path(uwgdir)
    if not d.is_dir():
        raise WeightError(f"uwgdir is not a directory: {uwgdir}")
    return sorted(p for p in d.iterdir() if p.is_file() and p.name.startswith(("wgt_", "wgta_")))


def match_uwgdir_panels(
    uwgdir: Union[str, Path],
    *,
    src_ni: int,
    src_nj: int,
    dst_ni: int,
    dst_nj: int,
    src_grtyp: Optional[str] = None,
    dst_grtyp: Optional[str] = None,
    prefer_prefix: Optional[str] = None,
) -> Dict[int, Path]:
    """Map panel index (1=yin, 2=yang, …) → weight file."""
    found: Dict[int, Path] = {}
    for p in list_uwgdir_files(uwgdir):
        try:
            meta = parse_wgt_filename(p.name)
        except WeightError:
            continue
        if prefer_prefix is not None and meta.get("prefix") != prefer_prefix:
            continue
        if src_grtyp is not None and meta.get("src_grtyp") != src_grtyp:
            continue
        if dst_grtyp is not None and meta.get("dst_grtyp") != dst_grtyp:
            continue
        if (
            meta["src_ni"] == src_ni
            and meta["src_nj"] == src_nj
            and meta["dst_ni"] == dst_ni
            and meta["dst_nj"] == dst_nj
        ):
            found[int(meta["panel"])] = p
    return found


def regridder_from_uwgdir_file(
    src_grid,
    dst_grid,
    path: Union[str, Path],
    *,
    method: str = "mixt",
):
    """``Regridder`` with injected COO from one cstintrp weight file."""
    from aether.regridder import Regridder

    w = read_cstintrp_wgt(
        path,
        src_ni=int(src_grid.nx),
        src_nj=int(src_grid.ny),
        dst_ni=int(dst_grid.nx),
        dst_nj=int(dst_grid.ny),
    )
    w.method = str(method)
    return Regridder(src_grid, dst_grid, method=method, weights=w, extrap="undef")


def match_uwgdir_file(
    uwgdir: Union[str, Path],
    *,
    src_ni: int,
    src_nj: int,
    dst_ni: int,
    dst_nj: int,
    src_grtyp: str = "O",
    dst_grtyp: str = "O",
) -> Path:
    """Pick one O→O weight file matching src/dest sizes.

    Prefer ``wgt_*`` (full mixt COO dump) over ``wgta_*`` (bilinear location
    arrays) and skip X-grid siblings in the same directory.
    """
    found = match_uwgdir_panels(
        uwgdir,
        src_ni=src_ni,
        src_nj=src_nj,
        dst_ni=dst_ni,
        dst_nj=dst_nj,
        src_grtyp=src_grtyp,
        dst_grtyp=dst_grtyp,
        prefer_prefix="wgt",
    )
    if not found:
        found = match_uwgdir_panels(
            uwgdir,
            src_ni=src_ni,
            src_nj=src_nj,
            dst_ni=dst_ni,
            dst_nj=dst_nj,
        )
    if not found:
        raise WeightError(
            f"uwgdir {uwgdir} has no wgt file for "
            f"src {src_ni}x{src_nj} dest {dst_ni}x{dst_nj}"
        )
    return found.get(1) or found[min(found)]


def regridder_from_uwgdir(
    src_grid,
    dst_grid,
    uwgdir: Union[str, Path],
    *,
    method: str = "mixt",
):
    """O→O ``Regridder`` from the matching ``wgta_O_*`` / ``wgt_*`` file."""
    path = match_uwgdir_file(
        uwgdir,
        src_ni=int(src_grid.nx),
        src_nj=int(src_grid.ny),
        dst_ni=int(dst_grid.nx),
        dst_nj=int(dst_grid.ny),
        src_grtyp=str(getattr(src_grid, "grtyp", "O") or "O").strip().upper()[:1] or "O",
        dst_grtyp=str(getattr(dst_grid, "grtyp", "O") or "O").strip().upper()[:1] or "O",
    )
    return regridder_from_uwgdir_file(src_grid, dst_grid, path, method=method)


def load_yy_uv_cache_from_uwgdir(
    cache,
    grid_in,
    grid_out,
    uwgdir: Union[str, Path],
    *,
    method: str = "mixt",
) -> None:
    """Fill :class:`~aether.uv.YyUvCache` panel remappers from ``uwgdir``.

    Ops YY filenames encode the **stacked U** ``ni×nj`` (e.g. 1249×834), while
    each file's donor indices are panel-local (``nj/2``). Match on stacked size;
    build remappers with panel ``nx×ny``.
    """
    from aether.grids.u import panel_footprint_mask, y_panel_from_u
    from aether.uv import _yy_yang_owned

    yin_ny = int(grid_in.attrs["yin_ny"])
    yin_pole = grid_in.attrs.get("yin_pole")
    yang_pole = grid_in.attrs.get("yang_pole")
    yin = y_panel_from_u(
        grid_in.lon[:yin_ny, :],
        grid_in.lat[:yin_ny, :],
        grid_in.attrs,
        yin_pole,
    )
    yang = y_panel_from_u(
        grid_in.lon[yin_ny:, :],
        grid_in.lat[yin_ny:, :],
        grid_in.attrs,
        yang_pole,
    )
    # Filename uses stacked U dims; payload is panel-local.
    # Group by stem so multiple igs pairs (same ni×nj) are not collapsed.
    stacked_candidates = [
        (int(grid_in.nx), int(grid_in.ny)),
        (int(yin.nx), int(yin.ny) + int(yang.ny)),
        (int(yin.nx), int(yin.ny)),
    ]
    dst_ni, dst_nj = int(grid_out.nx), int(grid_out.ny)
    yin_files: Dict[int, Path] = {}
    yang_files: Dict[int, Path] = {}
    for sni, snj in stacked_candidates:
        by_stem: Dict[str, Dict[int, Path]] = {}
        for path in list_uwgdir_files(uwgdir):
            try:
                meta = parse_wgt_filename(path.name)
            except WeightError:
                continue
            if meta.get("src_grtyp") != "U":
                continue
            if (
                meta["src_ni"] != sni
                or meta["src_nj"] != snj
                or meta["dst_ni"] != dst_ni
                or meta["dst_nj"] != dst_nj
            ):
                continue
            parts = path.name.rsplit("_", 2)
            stem = parts[0] if len(parts) >= 3 else path.name
            by_stem.setdefault(stem, {})[int(meta["panel"])] = path
        # Prefer full mixt ``wgt_`` dumps over ``wgta_`` location arrays.
        pairs = [
            m
            for _stem, m in by_stem.items()
            if 1 in m and 2 in m and Path(m[1]).name.startswith("wgt_")
        ]
        if not pairs:
            pairs = [m for m in by_stem.values() if 1 in m and 2 in m]
        if pairs:
            chosen = sorted(pairs, key=lambda m: m[1].name)[0]
            yin_files = {1: chosen[1]}
            yang_files = {2: chosen[2]}
            break
    f_yin = yin_files.get(1)
    f_yang = yang_files.get(2)
    if f_yin is None or f_yang is None:
        raise WeightError(
            f"uwgdir {uwgdir} missing yin/yang panels for "
            f"yin {yin.nx}x{yin.ny} yang {yang.nx}x{yang.ny} "
            f"(stacked {grid_in.nx}x{grid_in.ny}) dest {grid_out.nx}x{grid_out.ny}"
        )
    cache.method = str(method)
    cache.yin = yin
    cache.yang = yang
    cache.mask_yin = panel_footprint_mask(
        yin.lon, yin.lat, grid_out.lon, grid_out.lat, yin_pole
    )
    cache.mask_yang = panel_footprint_mask(
        yang.lon, yang.lat, grid_out.lon, grid_out.lat, yang_pole
    )
    from aether.grids.u import footprint_restrict_regridder

    rg_yin_full = regridder_from_uwgdir_file(yin, grid_out, f_yin, method=method)
    rg_yang_full = regridder_from_uwgdir_file(yang, grid_out, f_yang, method=method)
    cache.rg_yin = footprint_restrict_regridder(rg_yin_full, grid_out, cache.mask_yin)
    cache.rg_yang = footprint_restrict_regridder(
        rg_yang_full, grid_out, cache.mask_yang
    )
    cache.yin_ny = yin_ny
    lon = np.asarray(grid_out.lon, dtype=np.float64)
    lat = np.asarray(grid_out.lat, dtype=np.float64)
    cache.yang_owned = _yy_yang_owned(yin, yang, grid_out, lon, lat)
