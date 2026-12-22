"""Geometry-only compare for ECMWF→ETA FST outputs vs a GDPS ETA reference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_AXIS_NOMVARS = frozenset({">>", "^^"})


@dataclass(frozen=True)
class GeomReport:
    ok: bool
    messages: tuple[str, ...]

    def raise_if_failed(self) -> None:
        if not self.ok:
            raise AssertionError("; ".join(self.messages))


def _row_key(row: Mapping[str, Any]) -> tuple[str, int, int, int, int, int, int]:
    return (
        str(row["nomvar"]).strip(),
        int(row["ni"]),
        int(row["nj"]),
        int(row["ig1"]),
        int(row["ig2"]),
        int(row["ig3"]),
        int(row["ig4"]),
    )


def _axis_rows(pdf: Any) -> Any:
    nom = pdf["nomvar"].astype(str).str.strip()
    return pdf.loc[nom.isin(_AXIS_NOMVARS)].copy()


def _first_data_row(pdf: Any) -> Any:
    nom = pdf["nomvar"].astype(str).str.strip()
    data = pdf.loc[~nom.isin(_AXIS_NOMVARS | {"LA", "LO", "!!", "HY", "!!SF"})]
    if data.empty:
        raise ValueError("no data records in FST")
    return data.iloc[0]


def compare_fst_geometry(
    output: str | Path,
    eta_ref: str | Path,
    *,
    atol_axis: float = 1e-4,
) -> GeomReport:
    """Compare horizontal FST geometry of ``output`` to ``eta_ref``.

    Checks ``>>`` / ``^^`` ``(ni,nj,ig1..ig4,grtyp)`` and the first data
    record's ``(ni,nj,ig*)``. When both files expose unpackable axes, also
    checks ``max|Δax|`` / ``max|Δay|``.
    """
    from boreal.io import scan

    out_pdf = scan(str(output)).to_pandas()
    ref_pdf = scan(str(eta_ref)).to_pandas()
    msgs: list[str] = []

    out_ax = _axis_rows(out_pdf)
    ref_ax = _axis_rows(ref_pdf)
    for nom in (">>", "^^"):
        o = out_ax.loc[out_ax["nomvar"].astype(str).str.strip() == nom]
        r = ref_ax.loc[ref_ax["nomvar"].astype(str).str.strip() == nom]
        if o.empty or r.empty:
            msgs.append(f"missing {nom!r} axis in {'output' if o.empty else 'ref'}")
            continue
        ok = _row_key(o.iloc[0]) == _row_key(r.iloc[0]) and str(o.iloc[0]["grtyp"]).strip() == str(
            r.iloc[0]["grtyp"]
        ).strip()
        if not ok:
            msgs.append(
                f"{nom} mismatch out={_row_key(o.iloc[0])}+{o.iloc[0]['grtyp']!r} "
                f"ref={_row_key(r.iloc[0])}+{r.iloc[0]['grtyp']!r}"
            )

    try:
        od = _first_data_row(out_pdf)
        rd = _first_data_row(ref_pdf)
        for key in ("ni", "nj", "ig1", "ig2", "ig3", "ig4"):
            if int(od[key]) != int(rd[key]):
                msgs.append(f"data {key}: out={od[key]} ref={rd[key]}")
    except ValueError as exc:
        msgs.append(str(exc))

    # Optional axis array compare via aether grids_from_fst
    try:
        from aether.fst_io import grids_from_fst

        go = grids_from_fst(output)[0]
        gr = grids_from_fst(eta_ref)[0]
        if go.grtyp != gr.grtyp or go.nx != gr.nx or go.ny != gr.ny:
            msgs.append(
                f"Grid identity out=({go.grtyp},{go.nx},{go.ny}) "
                f"ref=({gr.grtyp},{gr.nx},{gr.ny})"
            )
        else:
            if go.x_axis is not None and gr.x_axis is not None:
                dax = float(np.max(np.abs(np.asarray(go.x_axis) - np.asarray(gr.x_axis))))
                if dax > atol_axis:
                    msgs.append(f"max|Δax|={dax:g} > {atol_axis:g}")
            if go.y_axis is not None and gr.y_axis is not None:
                day = float(np.max(np.abs(np.asarray(go.y_axis) - np.asarray(gr.y_axis))))
                if day > atol_axis:
                    msgs.append(f"max|Δay|={day:g} > {atol_axis:g}")
            dlon = float(np.nanmax(np.abs(go.lon - gr.lon)))
            dlat = float(np.nanmax(np.abs(go.lat - gr.lat)))
            if dlon > atol_axis or dlat > atol_axis:
                msgs.append(f"max|Δlon|={dlon:g} max|Δlat|={dlat:g} (atol={atol_axis:g})")
    except Exception as exc:  # noqa: BLE001 — geometry helper stays best-effort
        msgs.append(f"axis/lonlat compare skipped: {exc}")

    if msgs:
        return GeomReport(ok=False, messages=tuple(msgs))
    return GeomReport(ok=True, messages=("geometry matches ETA reference",))


def summarize_scan(path: str | Path, *, n: int = 8) -> Sequence[str]:
    from boreal.io import scan

    pdf = scan(str(path)).to_pandas()
    lines = []
    for _, row in pdf.head(n).iterrows():
        lines.append(
            f"{str(row.nomvar).strip():4s} ni={int(row.ni):4d} nj={int(row.nj):4d} "
            f"grtyp={str(row.grtyp).strip()} ig={int(row.ig1)}/{int(row.ig2)}/"
            f"{int(row.ig3)}/{int(row.ig4)}"
        )
    return lines
