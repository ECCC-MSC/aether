"""Type×type gallery representatives (one FST / synthetic per family)."""

from __future__ import annotations

from aether.site_config import join as site_join
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from aether.errors import GridError
from aether.ops_catalog.defaults import DEFAULT_CATALOG, DEFAULT_OUT_SUITES
from aether.ops_catalog.paths import _checkpoint_index, resolve_product_path

logger = logging.getLogger(__name__)

_AXIS_NOMVARS = frozenset({"^^", ">>", "^>", "!!", "!!SF", "HY", ">>^^"})
_FIELD_NOMVAR_RANK = (
    "TT",
    "WH",
    "P0",
    "PN",
    "GZ",
    "HR",
    "UU",
    "VV",
    "ES",
    "HU",
    "SSH",
    "TM",
    "DZ",
    "DIVI",
    "BIAS",
)

# Ordered type ids for the coverage matrix.
TYPE_REP_IDS: Tuple[str, ...] = (
    "U_global",
    "Z_global",
    "Z_regional",
    "L_global",
    "L_regional",
    "B_global",
    "G_global",
    "A_global",
    "N_regional",
    "O_regional",
    "X_regional",
)

# (type_id, grtyp, extent, preferred [(product_key, nomvar), ...], max_npix, min_npix)
_TYPE_REP_SPECS: Tuple[dict, ...] = (
    {
        "id": "U_global",
        "grtyp": "U",
        "extent": "global",
        "kind": "fst",
        # Prefer atmospheric TT: WH (GEWPS) is NaN over land/ice and remaps look
        # like horizontal white bands on global A/B/G targets.
        "preferred": (
            ("geps_20260317_e1_gridpt_prog_ens_pres", "TT"),
            ("gewps_20260317_forecast_gridpt_prog_wave", "WH"),
        ),
        "max_npix": 2_500_000,
        "min_npix": 50_000,
    },
    {
        "id": "Z_global",
        "grtyp": "Z",
        "extent": "global",
        "kind": "fst",
        # Prefer atmospheric TT: WH is NaN over land/ice and remaps look striped.
        "preferred": (
            ("gdps_20260519_g1_gridpt_usr_prog_pres", "TT"),
            ("geps_20260317_e1_gridpt_prog_ens_pres", "TT"),
            ("gewps_20260317_forecast_gridpt_usr_prog_wave", "WH"),
            ("gdwps_20260317_forecast_gridpt_usr_prog_wave", "WH"),
        ),
        "max_npix": 3_000_000,
        "min_npix": 400_000,
    },
    {
        "id": "Z_regional",
        "grtyp": "Z",
        "extent": "regional",
        "kind": "fst",
        "preferred": (
            ("rdwps_20260317_forecast_gridpt_prog_wave_nwa", "WH"),
            ("wcps_20260317_wf_gridpt_prog_pres", "TT"),
            ("rdwps_20260317_forecast_gridpt_prog_wave_hum", "WH"),
            ("reps_20260317_forecast_gridpt_prog_wave", "WH"),
        ),
        "max_npix": 1_500_000,
        "min_npix": 200_000,
        "suite_hint": ("rdwps", "wcps", "reps", "hrdps", "raqdps"),
    },
    {
        "id": "L_global",
        "grtyp": "L",
        "extent": "global",
        "kind": "synthetic",
        "preferred": (),
        "max_npix": 0,
        "min_npix": 0,
    },
    {
        "id": "L_regional",
        "grtyp": "L",
        "extent": "regional",
        "kind": "fst",
        "preferred": (
            ("ciops_east_20260317_forecast_gridpt_usr_prog_ciops", "SSH"),
            ("gdps_20260519_g1_gridpt_usr_prog_oce", "TM"),
            ("ciops_west_20260317_forecast_gridpt_usr_prog_ciops", "SSH"),
        ),
        "max_npix": 2_500_000,
        "min_npix": 50_000,
        "suite_hint": ("ciops", "riops", "wcps", "gdps"),
    },
    {
        "id": "B_global",
        "grtyp": "B",
        "extent": "global",
        "kind": "fst",
        "preferred": (
            ("geps_20260317_e2_gridpt_naefs_cmc_prog_biasadjusted_ncepreanal_cfsr", "TT"),
            ("gdps_20260317_g6_gridpt_anal_sfc", "BIAS"),
        ),
        "max_npix": 800_000,
        "min_npix": 5_000,
    },
    {
        "id": "G_global",
        "grtyp": "G",
        "extent": "global",
        "kind": "fst",
        "preferred": (
            ("gdps_20260317_g0_gridpt_anal_sfc", "PN"),
            ("gdps_20260317_g1_gridpt_anal_sfc", "PN"),
            ("geps_20260317_e2_gridpt_trial_ens_hyb-interpolated", "TT"),
        ),
        "max_npix": 1_500_000,
        "min_npix": 2_000,
    },
    {
        "id": "A_global",
        "grtyp": "A",
        "extent": "global",
        "kind": "fst",
        # ens.diag stores GZ/DZ under CF names; prefer larger live map_stdev files.
        "preferred": (
            ("geps_20260317_e1_gridpt_prog_ens_diag", "GZ"),
            ("geps_20260317_e2_gridpt_naefs_allcenters_prog_ens_diag", "GZ"),
        ),
        "max_npix": 200_000,
        "min_npix": 5_000,
        "prefer_small": False,
    },
    {
        "id": "N_regional",
        "grtyp": "N",
        "extent": "regional",
        "kind": "fst",
        "preferred": (
            ("gdps_20260317_g1_gridpt_prog_std", "PN"),
            ("gdps_20260317_g0_gridpt_prog_asep_aiv", "TT"),
            ("gdps_20260519_g0_gridpt_prog_asep_aiv", "TT"),
        ),
        "max_npix": 100_000,
        "min_npix": 1_000,
    },
    {
        "id": "O_regional",
        "grtyp": "O",
        "extent": "regional",
        "kind": "fst",
        # CIOPS prog meshes are true grtyp O (usr grids may be L).
        "preferred": (
            ("ciops_east_20260317_forecast_gridpt_prog_ciops", "TM"),
            ("ciops_east_20260317_forecast_gridpt_prog_ciops", "SSH"),
            ("ciops_west_20260317_forecast_gridpt_prog_ciops", "TM"),
            ("ciops_west_20260317_forecast_gridpt_prog_ciops", "SSH"),
        ),
        "max_npix": 2_000_000,
        "min_npix": 100_000,
        "suite_hint": ("ciops", "riops"),
        # Always-on fallback when site7 ops FSTs are unavailable.
        "ci_fallback": (str(site_join("georef_ci_grids", "O.fstd") or ".cmc-no-site-root")),
    },
    {
        "id": "X_regional",
        "grtyp": "X",
        "extent": "regional",
        "kind": "fst",
        # Rare as product grtyp; CI X.fstd ≡ O.fstd mesh (positional tag).
        "preferred": (),
        "max_npix": 2_000_000,
        "min_npix": 100_000,
        "suite_hint": ("ciops", "riops"),
        "ci_fallback": (str(site_join("georef_ci_grids", "X.fstd") or ".cmc-no-site-root")),
    },
)


def _type_spec(type_id: str) -> dict:
    for spec in _TYPE_REP_SPECS:
        if spec["id"] == type_id:
            return spec
    raise KeyError(f"unknown type rep id: {type_id!r}; known={list(TYPE_REP_IDS)}")


def _probe_type_fst(
    path: Path,
    *,
    nomvar: str,
    grtyp: str,
) -> Optional[str]:
    """Return a nomvar that opens with a 2-D field + buildable Grid, else None."""
    from boreal.io import open_fst

    from aether.grid import Grid

    def _pick_var(ds, preferred: Optional[str]) -> str:
        """Local open helper; gallery ``_pick_field_var`` owns shared semantics."""
        if preferred:
            if preferred in ds.data_vars:
                return preferred
            pref = preferred.strip().upper()
            for name, da in ds.data_vars.items():
                if "grid_mapping_name" in da.attrs:
                    continue
                nv = str(da.attrs.get("nomvar", name)).strip().upper()
                if nv == pref or str(name).upper().startswith(pref):
                    return str(name)
        for name, da in ds.data_vars.items():
            if getattr(da, "ndim", 0) >= 2 and "grid_mapping_name" not in da.attrs:
                return str(name)
        raise ValueError("no 2-D field")

    candidates: List[Optional[str]] = [nomvar]
    for nv in _FIELD_NOMVAR_RANK:
        if nv not in candidates:
            candidates.append(nv)
    candidates.append(None)  # unrestricted open

    want = str(grtyp).strip().upper()
    for nv in candidates:
        kwargs: dict = {"prefer_mojo": True, "chunks": False}
        if nv is not None:
            kwargs["nomvars"] = [nv]
        try:
            dss = open_fst([str(path)], **kwargs)
        except (OSError, ValueError, KeyError, ImportError, GridError) as exc:
            logger.debug("open_fst failed for %s: %s", path, exc)
            continue
        if not dss:
            continue
        for ds in dss:
            g = str(ds.attrs.get("grtyp", "")).strip().upper()
            if want and g and g != want:
                continue
            try:
                if want in {"O", "X"}:
                    from aether.fst_io import attach_positional_lonlat

                    ds = attach_positional_lonlat(ds, path=path)
                var = _pick_var(ds, nv)
                Grid.from_dataset(ds)
            except (OSError, ValueError, KeyError, ImportError, GridError) as exc:
                logger.debug("type-rep probe skip %s: %s", path, exc)
                continue
            da = ds[var]
            if da.ndim < 2:
                continue
            if nv is not None:
                return str(nv)
            got = str(da.attrs.get("nomvar", var)).strip().upper()
            return got or str(var)
    return None


def pick_type_rep(
    type_id: str,
    *,
    catalog: Path = DEFAULT_CATALOG,
    out_suites: Path = DEFAULT_OUT_SUITES,
    index: Optional[Dict[str, List[str]]] = None,
) -> dict:
    """Resolve one representative for a type×type matrix cell.

    Returns dict with keys: ``id``, ``grtyp``, ``extent``, ``kind`` (``fst``|
    ``synthetic``), ``product_key``, ``nomvar``, ``path`` (None if synthetic),
    ``ni``, ``nj``, ``source``.
    """
    spec = _type_spec(type_id)
    if spec["kind"] == "synthetic":
        return {
            "id": type_id,
            "grtyp": str(spec["grtyp"]),
            "extent": str(spec["extent"]),
            "kind": "synthetic",
            "product_key": "aether.grids.global_latlon",
            "nomvar": "analytic",
            "path": None,
            "ni": 180,
            "nj": 91,
            "source": "synthetic",
        }

    idx = index if index is not None else _checkpoint_index(out_suites)
    grtyp = str(spec["grtyp"]).upper()
    prefer_small = bool(spec.get("prefer_small", True))

    for pk, nv in spec.get("preferred") or ():
        path = resolve_product_path(pk, out_suites=out_suites, index=idx, prefer_small=prefer_small)
        if path is None:
            continue
        ok_nv = _probe_type_fst(path, nomvar=str(nv), grtyp=grtyp)
        if ok_nv is None:
            continue
        return {
            "id": type_id,
            "grtyp": grtyp,
            "extent": str(spec["extent"]),
            "kind": "fst",
            "product_key": pk,
            "nomvar": ok_nv,
            "path": path,
            "source": "preferred",
        }

    import pandas as pd

    cat = Path(catalog)
    if cat.is_file():
        cols = [
            "product_key",
            "nomvar",
            "grtyp",
            "ni",
            "nj",
            "suite",
            "ig1",
            "ig2",
            "ig3",
            "ig4",
        ]
        df = pd.read_parquet(cat, columns=cols)
        sub = df[df["grtyp"].astype(str).str.strip().str.upper() == grtyp].copy()
        sub = sub[(sub["ni"].astype(int) > 1) & (sub["nj"].astype(int) > 1)]
        sub = sub[~sub["nomvar"].astype(str).str.strip().isin(_AXIS_NOMVARS)]
        sub["npix"] = sub["ni"].astype(int) * sub["nj"].astype(int)
        sub = sub[(sub["npix"] >= int(spec["min_npix"])) & (sub["npix"] <= int(spec["max_npix"]))]
        hints = tuple(spec.get("suite_hint") or ())
        if hints:
            pat = "|".join(hints)
            hinted = sub[sub["suite"].astype(str).str.contains(pat, case=False, na=False)]
            if not hinted.empty:
                sub = hinted
        sub["_rank"] = (
            sub["nomvar"]
            .astype(str)
            .str.strip()
            .map({n: i for i, n in enumerate(_FIELD_NOMVAR_RANK)})
            .fillna(99)
        )
        sub = sub.sort_values(["_rank", "npix"])
        seen = set()
        for _, row in sub.iterrows():
            pk = str(row["product_key"])
            if pk in seen:
                continue
            seen.add(pk)
            path = resolve_product_path(
                pk, out_suites=out_suites, index=idx, prefer_small=prefer_small
            )
            if path is None:
                continue
            nv0 = str(row["nomvar"]).strip()
            ok_nv = _probe_type_fst(path, nomvar=nv0, grtyp=grtyp)
            if ok_nv is None:
                continue
            return {
                "id": type_id,
                "grtyp": grtyp,
                "extent": str(spec["extent"]),
                "kind": "fst",
                "product_key": pk,
                "nomvar": ok_nv,
                "path": path,
                "ni": int(row["ni"]),
                "nj": int(row["nj"]),
                "source": "catalog",
            }

    ci_fb = spec.get("ci_fallback")
    if ci_fb:
        ci_path = Path(str(ci_fb))
        if ci_path.is_file():
            # Geometry-only CI mesh (no field); gallery uses analytic field.
            return {
                "id": type_id,
                "grtyp": grtyp,
                "extent": str(spec["extent"]),
                "kind": "fst",
                "product_key": f"ci_fallback_{grtyp}",
                "nomvar": "GRID",
                "path": ci_path,
                "source": "ci_fallback",
            }

    if not cat.is_file():
        raise FileNotFoundError(f"catalog missing: {cat}")
    raise FileNotFoundError(f"no resolvable type rep for {type_id!r}")


def pick_all_type_reps(
    *,
    catalog: Path = DEFAULT_CATALOG,
    out_suites: Path = DEFAULT_OUT_SUITES,
    type_ids: Optional[Tuple[str, ...]] = None,
) -> Dict[str, dict]:
    """Resolve all type reps; missing ones are omitted with no raise."""
    ids = type_ids or TYPE_REP_IDS
    index = _checkpoint_index(out_suites)
    out: Dict[str, dict] = {}
    for tid in ids:
        try:
            out[tid] = pick_type_rep(tid, catalog=catalog, out_suites=out_suites, index=index)
        except (FileNotFoundError, KeyError):
            continue
    return out
