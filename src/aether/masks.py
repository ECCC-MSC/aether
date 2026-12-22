"""Ocean land / source-mask helpers (d.cstintrp ``mtrsh`` / ``zland`` / ``landval`` / ``nsprd``).

Convention: wet = True / 1, land = False / 0. Destination cell is wet iff
``dst_mask >= mtrsh`` (default ``0.5``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np

from aether.constants import LANDVAL_MEAN, LANDVAL_NOOP, MTRSH_DEFAULT
from aether.errors import AetherError

# cstintrp sentinel aliases (kept for local readability / re-export stability)
_LANDVAL_NOOP = LANDVAL_NOOP
_LANDVAL_MEAN = LANDVAL_MEAN

# 4-adjacency (N/S/E/W) — matches mapospread_direct ispp/jspp
_DI = (-1, 1, 0, 0)
_DJ = (0, 0, -1, 1)


@dataclass(frozen=True)
class LandOpts:
    """Normalized land / mask options (inactive when all defaults)."""

    src_mask: Optional[np.ndarray]  # bool, flat or shaped; True = wet
    dst_mask: Optional[np.ndarray]  # float/bool; wet if >= mtrsh
    mtrsh: float
    zland: bool
    landval: float
    nsprd: int

    @property
    def active(self) -> bool:
        return (
            self.src_mask is not None
            or self.dst_mask is not None
            or self.zland
            or float(self.landval) != _LANDVAL_NOOP
            or int(self.nsprd) > 0
        )


def effective_zland_landval(
    zland: bool, landval: float
) -> Tuple[bool, float]:
    """Match d.cstintrp ``check_arguments`` coupling for ``zland`` / ``landval``."""
    lv = float(landval)
    zl = bool(zland)
    if zl:
        lv = 0.0
    if lv == _LANDVAL_NOOP:
        zl = False
    else:
        zl = True
    return zl, lv


def normalize_nsprd(nsprd: int, *, cubic: bool = False) -> int:
    """Clamp ``nsprd``; when spreading is requested, cubic methods floor at 2."""
    n = max(0, int(nsprd))
    if cubic and n > 0 and n < 2:
        return 2
    return n


def normalize_land_opts(
    *,
    src_mask: Optional[np.ndarray] = None,
    dst_mask: Optional[np.ndarray] = None,
    mtrsh: float = MTRSH_DEFAULT,
    zland: bool = False,
    landval: float = LANDVAL_NOOP,
    nsprd: int = 0,
    cubic: bool = False,
    n_src: Optional[int] = None,
    n_dst: Optional[int] = None,
    src_shape: Optional[Tuple[int, ...]] = None,
    dst_shape: Optional[Tuple[int, ...]] = None,
) -> LandOpts:
    """Validate and normalize ctor land options."""
    zl, lv = effective_zland_landval(zland, landval)
    sm = _as_bool_mask(src_mask, n=n_src, shape=src_shape, name="src_mask")
    dm = _as_float_mask(dst_mask, n=n_dst, shape=dst_shape, name="dst_mask")
    return LandOpts(
        src_mask=sm,
        dst_mask=dm,
        mtrsh=float(mtrsh),
        zland=zl,
        landval=lv,
        nsprd=normalize_nsprd(nsprd, cubic=cubic),
    )


def _as_bool_mask(
    mask: Optional[np.ndarray],
    *,
    n: Optional[int],
    shape: Optional[Tuple[int, ...]],
    name: str,
) -> Optional[np.ndarray]:
    if mask is None:
        return None
    arr = np.asarray(mask)
    if arr.dtype == np.bool_ or arr.dtype == bool:
        out = arr.astype(np.bool_, copy=False)
    else:
        out = np.asarray(arr, dtype=np.float64) > 0.5
    if shape is not None and out.shape == shape:
        return np.ascontiguousarray(out)
    if n is not None and out.size == n:
        return np.ascontiguousarray(out.reshape(-1))
    if shape is not None and out.size == int(np.prod(shape)):
        return np.ascontiguousarray(out.reshape(shape))
    raise AetherError(
        f"{name} size/shape mismatch",
        shape=getattr(mask, "shape", None),
        n_src=n if name == "src_mask" else None,
        n_dst=n if name == "dst_mask" else None,
    )


def _as_float_mask(
    mask: Optional[np.ndarray],
    *,
    n: Optional[int],
    shape: Optional[Tuple[int, ...]],
    name: str,
) -> Optional[np.ndarray]:
    if mask is None:
        return None
    arr = np.asarray(mask, dtype=np.float64)
    if shape is not None and arr.shape == shape:
        return np.ascontiguousarray(arr)
    if n is not None and arr.size == n:
        return np.ascontiguousarray(arr.reshape(-1))
    if shape is not None and arr.size == int(np.prod(shape)):
        return np.ascontiguousarray(arr.reshape(shape))
    raise AetherError(
        f"{name} size/shape mismatch",
        shape=getattr(mask, "shape", None),
        n_dst=n,
    )


def near_coast_spread(
    field: np.ndarray,
    wet: np.ndarray,
    nsprd: int,
    *,
    nearest: bool = False,
    bdy: Optional[Any] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fill dry fringe cells from wet 4-neighbors (cstintrp ``mapospread_direct``).

    When ``bdy`` is inactive, domain-clamps (no wrap). With ``OceanBdy``, uses
    :func:`aether.ocean_bdy.ocean_neighbor` for E–W / T/F folds.
    ``nsprd <= 0`` returns copies unchanged.

    Each pass only visits the dry ring adjacent to currently-wet cells (not
    every dry cell), which keeps GESPS ``@@``-sparse O025 spreads cheap.
    """
    from aether.ocean_bdy import OceanBdy, ocean_neighbor

    n = max(0, int(nsprd))
    f = np.asarray(field, dtype=np.float64)
    m = np.asarray(wet, dtype=np.bool_)
    if f.ndim != 2 or m.shape != f.shape:
        raise AetherError(
            "near_coast_spread expects 2-D field and wet mask of equal shape",
            shape=getattr(field, "shape", None),
        )
    if n == 0:
        return f.copy(), m.copy()

    ob = bdy if isinstance(bdy, OceanBdy) else None
    use_bdy = ob is not None and ob.active

    out = f.copy()
    ms = m.copy()
    ny, nx = out.shape
    # 4-neighbor structuring element (no diagonals).
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    try:
        from scipy.ndimage import binary_dilation
    except ImportError:  # pragma: no cover
        binary_dilation = None

    for _ in range(n):
        if binary_dilation is not None and not use_bdy:
            fringe = binary_dilation(ms, structure=cross) & ~ms
        elif binary_dilation is not None and use_bdy and ob is not None and ob.webdy and not ob.nbdy:
            # E–W wrap only: dilate on rolled pad.
            pad = np.pad(ms, ((1, 1), (0, 0)), mode="constant", constant_values=False)
            pad = np.pad(pad, ((0, 0), (1, 1)), mode="wrap")
            dil = binary_dilation(pad, structure=cross)
            fringe = dil[1:-1, 1:-1] & ~ms
        else:
            # Topology folds (T/F/N) or no scipy: scan dry cells next to wet
            # via a cheap dilated estimate then verify with ocean_neighbor.
            if binary_dilation is not None:
                cand = binary_dilation(ms, structure=cross) & ~ms
                js, is_ = np.nonzero(cand)
            else:
                js, is_ = np.nonzero(~ms)
            fringe_list_j: list[int] = []
            fringe_list_i: list[int] = []
            for j, i in zip(js, is_):
                for di, dj in zip(_DI, _DJ):
                    if use_bdy:
                        ii, jj = ocean_neighbor(i, j, di, dj, nx, ny, ob)
                    else:
                        ii, jj = i + di, j + dj
                        if ii < 0 or ii >= nx or jj < 0 or jj >= ny:
                            continue
                    if ms[jj, ii]:
                        fringe_list_j.append(int(j))
                        fringe_list_i.append(int(i))
                        break
            fringe = (np.asarray(fringe_list_j, dtype=np.intp), np.asarray(fringe_list_i, dtype=np.intp))

        if isinstance(fringe, tuple):
            js, is_ = fringe
        else:
            js, is_ = np.nonzero(fringe)
        if js.size == 0:
            break

        mtmp = ms.copy()
        for j, i in zip(js, is_):
            neigh_vals: list[float] = []
            last_wet = 0.0
            for di, dj in zip(_DI, _DJ):
                if use_bdy:
                    ii, jj = ocean_neighbor(int(i), int(j), di, dj, nx, ny, ob)
                else:
                    ii, jj = int(i) + di, int(j) + dj
                    if ii < 0 or ii >= nx or jj < 0 or jj >= ny:
                        continue
                if ms[jj, ii]:
                    last_wet = float(out[jj, ii])
                    neigh_vals.append(last_wet)
            if not neigh_vals:
                continue
            if nearest:
                out[j, i] = last_wet
            else:
                out[j, i] = float(sum(neigh_vals) / len(neigh_vals))
            mtmp[j, i] = True
        ms = mtmp
    return out, ms


def spread_stacked_u(
    field: np.ndarray,
    wet: np.ndarray,
    nsprd: int,
    yin_ny: int,
    *,
    nearest: bool = False,
    bdy: Optional[Any] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply :func:`near_coast_spread` independently on Yin and Yang panels.

    Stacked U is ``(yin_ny + yang_ny, nx)``. Spreading the stitch as one mesh
    would leak across panels; ops ``mapospread_direct`` runs per subgrid.
    """
    f = np.asarray(field, dtype=np.float64)
    m = np.asarray(wet, dtype=np.bool_)
    ny_tot = int(f.shape[-2]) if f.ndim >= 2 else int(f.shape[0])
    yin_ny = int(yin_ny)
    if yin_ny <= 0 or yin_ny >= ny_tot:
        raise AetherError(
            "spread_stacked_u requires 0 < yin_ny < stacked ny",
            shape=getattr(field, "shape", None),
        )
    if f.ndim == 2:
        fy, my = near_coast_spread(
            f[:yin_ny], m[:yin_ny], nsprd, nearest=nearest, bdy=bdy
        )
        fa, ma = near_coast_spread(
            f[yin_ny:], m[yin_ny:], nsprd, nearest=nearest, bdy=bdy
        )
        return np.concatenate([fy, fa], axis=0), np.concatenate([my, ma], axis=0)
    if f.ndim > 2:
        lead = f.shape[:-2]
        flat = f.reshape((-1,) + f.shape[-2:])
        out_flat = np.empty_like(flat)
        wet2 = None
        for i in range(flat.shape[0]):
            fi, wet2 = spread_stacked_u(
                flat[i], m, nsprd, yin_ny, nearest=nearest, bdy=bdy
            )
            out_flat[i] = fi
        return out_flat.reshape(lead + f.shape[-2:]), wet2
    raise AetherError(
        "spread_stacked_u requires at least a 2-D horizontal field",
        shape=getattr(field, "shape", None),
    )


def _as_apply_float(arr: Any) -> np.ndarray:
    """Preserve float32/float64; upcast everything else to float64."""
    data = np.asarray(arr)
    if data.dtype == np.float32 or data.dtype == np.float64:
        return data
    return np.asarray(arr, dtype=np.float64)


def src_valid_from_field(
    field: Any,
    ctor_src_mask: Optional[np.ndarray],
    *,
    src_shape: Tuple[int, ...],
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Unwrap ``numpy.ma`` / ctor mask → ``(data float32|float64, valid bool or None)``.

    Float32 inputs stay float32 so ``Regridder`` auto-dtype can follow them.
    If both ctor mask and ``ma`` are present, they must agree (wet cells).
    """
    n_src = int(np.prod(src_shape))
    if np.ma.isMaskedArray(field):
        data = _as_apply_float(np.ma.getdata(field))
        valid = ~np.ma.getmaskarray(field)
        if data.shape[-2:] == src_shape or data.shape == src_shape:
            pass
        elif data.size == n_src:
            data = data.reshape(src_shape) if data.ndim == 1 else data
        valid = np.asarray(valid, dtype=np.bool_)
        if valid.shape != data.shape and valid.size == data.size:
            valid = valid.reshape(data.shape)
        # Spatial validity: AND over leading dims if present
        if valid.ndim > 2:
            spatial = valid.reshape((-1,) + src_shape)
            valid_2d = np.all(spatial, axis=0)
        elif valid.shape == src_shape:
            valid_2d = valid
        else:
            valid_2d = valid.reshape(src_shape)
        if ctor_src_mask is not None:
            ctor = np.asarray(ctor_src_mask, dtype=np.bool_).reshape(src_shape)
            if not np.array_equal(ctor, valid_2d):
                raise AetherError(
                    "numpy.ma mask disagrees with Regridder src_mask",
                    shape=src_shape,
                )
        return data, valid_2d

    data = _as_apply_float(field)
    if ctor_src_mask is None:
        return data, None
    return data, np.asarray(ctor_src_mask, dtype=np.bool_).reshape(src_shape)


def dest_valid(
    touched: np.ndarray,
    *,
    dst_mask: Optional[np.ndarray],
    mtrsh: float,
    dst_shape: Tuple[int, ...],
) -> np.ndarray:
    """Wet destination cells: touched AND (optional) ``dst_mask >= mtrsh``."""
    valid = np.asarray(touched, dtype=np.bool_).reshape(dst_shape)
    if dst_mask is None:
        return valid
    dm = np.asarray(dst_mask, dtype=np.float64).reshape(dst_shape)
    return valid & (dm >= float(mtrsh))


def apply_land_fill(
    field: np.ndarray,
    valid: np.ndarray,
    *,
    zland: bool,
    landval: float,
) -> np.ndarray:
    """Post-interp land fill (cstintrp ``get_mean_val_and_apply``).

    No-op when ``zland`` is False (``landval == -999.9`` path).
    """
    if not zland:
        return field
    out = np.array(field, dtype=np.float64, copy=True)
    wet = np.asarray(valid, dtype=np.bool_)
    if wet.shape != out.shape[-2:] and wet.size == int(np.prod(out.shape[-2:])):
        wet = wet.reshape(out.shape[-2:])
    if out.ndim > 2:
        land = ~wet
        if float(landval) == _LANDVAL_MEAN:
            flat = out.reshape((-1,) + out.shape[-2:])
            for i in range(flat.shape[0]):
                w = wet & np.isfinite(flat[i])
                fill = float(np.mean(flat[i][w])) if np.any(w) else 0.0
                flat[i][land] = fill
            return flat.reshape(out.shape)
        fill = 0.0 if float(landval) == 0.0 else float(landval)
        out[..., land] = fill
        return out

    land = ~wet
    if float(landval) == _LANDVAL_MEAN:
        w = wet & np.isfinite(out)
        fill = float(np.mean(out[w])) if np.any(w) else 0.0
    else:
        fill = float(landval)
    out[land] = fill
    return out


def masks_equal(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return bool(np.array_equal(np.asarray(a), np.asarray(b)))
