"""CF / FST attribute harvesting for :meth:`aether.grid.Grid.from_dataset`."""

from __future__ import annotations

from typing import Any, Dict

import xarray as xr

# Scalar / metadata attrs copied from Dataset.attrs when present.
_DATASET_ATTR_KEYS = (
    "ig1",
    "ig2",
    "ig3",
    "ig4",
    "ni",
    "nj",
    "grid",
    "vctype",
    "kind",
    "N",
    "n",
    "pl",
    "reduced_gg",
)


def harvest_cf_fst_attrs(obj: xr.Dataset) -> Dict[str, Any]:
    """Collect RPN/CF grid attrs from a Dataset (rotated_pole, polar_stereo, …)."""
    attrs: Dict[str, Any] = {
        k: obj.attrs[k] for k in _DATASET_ATTR_KEYS if k in obj.attrs
    }
    for k in (
        "ps_pi",
        "ps_pj",
        "ps_d60",
        "ps_dlon",
        "xlat1",
        "xlon1",
        "xlat2",
        "xlon2",
        "grtyp",
    ):
        if k in obj.attrs and k not in attrs:
            attrs[k] = obj.attrs[k]
    for pole_name in ("rotated_pole", "rotated_pole_yin", "rotated_pole_yang"):
        if pole_name not in obj:
            continue
        pa = obj[pole_name].attrs
        for dst_k, src_k in (
            ("xlat1", "fst_xlat1"),
            ("xlon1", "fst_xlon1"),
            ("xlat2", "fst_xlat2"),
            ("xlon2", "fst_xlon2"),
        ):
            if src_k in pa and dst_k not in attrs:
                attrs[dst_k] = float(pa[src_k])
        if pole_name == "rotated_pole_yin" and "fst_xlat1" in pa:
            attrs["yin_pole"] = (
                float(pa["fst_xlat1"]),
                float(pa["fst_xlon1"]),
                float(pa["fst_xlat2"]),
                float(pa["fst_xlon2"]),
            )
            if "fst_y_slice_stop" in pa:
                attrs["yin_ny"] = int(pa["fst_y_slice_stop"])
        if pole_name == "rotated_pole_yang" and "fst_xlat1" in pa:
            attrs["yang_pole"] = (
                float(pa["fst_xlat1"]),
                float(pa["fst_xlon1"]),
                float(pa["fst_xlat2"]),
                float(pa["fst_xlon2"]),
            )
    if "polar_stereo" in obj:
        pa = obj["polar_stereo"].attrs
        if "fst_pi" in pa:
            attrs["ps_pi"] = float(pa["fst_pi"])
        if "fst_pj" in pa:
            attrs["ps_pj"] = float(pa["fst_pj"])
        if "fst_d60" in pa:
            attrs["ps_d60"] = float(pa["fst_d60"])
        # ps_dlon is librmn dgrw, not the CF straight-vertical longitude:
        # llfxy uses lon = atan2(y, x) - dgrw, so dgrw = -(svl + 90).
        if "fst_dgrw" in pa:
            attrs["ps_dlon"] = float(pa["fst_dgrw"])
        elif "straight_vertical_longitude_from_pole" in pa:
            svl = float(pa["straight_vertical_longitude_from_pole"])
            attrs["ps_dlon"] = -(svl + 90.0)
        if "earth_radius" in pa:
            attrs["ps_earth_radius"] = float(pa["earth_radius"])
    return attrs
