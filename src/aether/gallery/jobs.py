"""Job matrix construction for gallery runners."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def default_gdps_jobs(
    *,
    methods: Sequence[str] = ("nearest", "bilinear", "cubic"),
    dest_specs: Sequence[Mapping[str, Any]] | None = None,
    suite: str = "gdps_g1",
    var: str = "TT",
) -> list[dict]:
    """Build default GDPS → global-L triptych job list."""
    if dest_specs is None:
        dest_specs = (
            {"id": "L1deg", "dlon": 1.0, "dlat": 1.0},
            {"id": "L2deg", "dlon": 2.0, "dlat": 2.0},
        )
    jobs: list[dict] = []
    for method in methods:
        for dest in dest_specs:
            did = str(dest["id"])
            key = f"{suite}/{var}/{method}/{did}"
            jobs.append(
                {
                    "key": key,
                    "method": method,
                    "var": var,
                    "dest_id": did,
                    "dlon": float(dest["dlon"]),
                    "dlat": float(dest["dlat"]),
                }
            )
    return jobs


def default_cross_jobs(
    *,
    methods: Sequence[str] = ("bilinear",),
) -> list[dict]:
    """Operational remaps from catalog: U↔Z, U→L, Z→L."""
    kinds = (
        ("U_to_Z", "u_to_z", "U", "Z"),
        ("Z_to_U", "z_to_u", "Z", "U"),
        ("U_to_L", "u_to_l", "U", "L"),
        ("Z_to_L", "z_to_l", "Z", "L"),
    )
    jobs: list[dict] = []
    for method in methods:
        for label, kind, src_g, dst_g in kinds:
            jobs.append(
                {
                    "key": f"ops/{label}/{method}",
                    "kind": kind,
                    "method": method,
                    "src_grtyp": src_g,
                    "dst_grtyp": dst_g,
                }
            )
    return jobs


def default_synthetic_cross_jobs(
    *,
    methods: Sequence[str] = ("bilinear", "nearest"),
) -> list[dict]:
    """Synthetic rotated E ↔ L and U ↔ L (no site7)."""
    kinds = (
        ("E_to_L", "e_to_l"),
        ("L_to_E", "l_to_e"),
        ("U_to_L", "u_to_l"),
        ("L_to_U", "l_to_u"),
    )
    jobs: list[dict] = []
    for method in methods:
        for label, kind in kinds:
            jobs.append(
                {
                    "key": f"cross/{label}/{method}",
                    "kind": kind,
                    "method": method,
                    "var": "analytic",
                }
            )
    return jobs


def default_type_matrix_jobs(
    *,
    methods: Sequence[str] = ("bilinear",),
    type_ids: Sequence[str] | None = None,
) -> list[dict]:
    """Full cross product of type reps (src != dst), bilinear by default."""
    from aether.ops_catalog import TYPE_REP_IDS

    ids = list(type_ids) if type_ids is not None else list(TYPE_REP_IDS)
    jobs: list[dict] = []
    for method in methods:
        for src_id in ids:
            for dst_id in ids:
                if src_id == dst_id:
                    continue
                jobs.append(
                    {
                        "key": f"types/{src_id}_to_{dst_id}/{method}",
                        "kind": f"{src_id}_to_{dst_id}",
                        "method": method,
                        "src_type": src_id,
                        "dst_type": dst_id,
                    }
                )
    return jobs
