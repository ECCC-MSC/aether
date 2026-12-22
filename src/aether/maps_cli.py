"""CLI: coastline + mesh maps for grids / regrid results."""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="aether-maps")
    p.add_argument("--out", type=Path, default=Path("out/aether_map.png"))
    p.add_argument("--dlon", type=float, default=1.0)
    p.add_argument("--dlat", type=float, default=1.0)
    p.add_argument("--mesh-stride", type=int, default=8)
    p.add_argument("--input", type=Path, default=None, help="Optional netCDF to regrid+plot")
    p.add_argument("--method", default="bilinear")
    p.add_argument("--var", default=None, help="Variable name to plot")
    p.add_argument(
        "--triptych",
        action="store_true",
        help="Three panels: native / regridded / target grid (requires --input)",
    )
    p.add_argument(
        "--fst",
        type=Path,
        default=None,
        help="Optional FST path (uses boreal-io open_fst, chunks=False)",
    )
    p.add_argument("--nomvar", default="TT")
    args = p.parse_args(argv)

    from aether import Regridder, grids
    from aether.viz import plot_grid_extent, plot_regrid, plot_regrid_triptych

    dst = grids.global_latlon(dlon=args.dlon, dlat=args.dlat)

    if args.fst is not None:
        from boreal.io import open_fst

        from aether.fst_io import pick_open_dataset

        ds = pick_open_dataset(
            open_fst(
                [str(args.fst)], prefer_mojo=True, nomvars=[args.nomvar], chunks=False
            )
        )
        var = args.var
        if var is None:
            var = next(
                n
                for n, da in ds.data_vars.items()
                if da.ndim >= 2 and "grid_mapping_name" not in da.attrs
            )
        rg = Regridder(ds, dst, method=args.method, extrap="undef")
        out = rg(ds[[var]])
        plot_regrid_triptych(
            ds[var],
            out[var],
            src_grid=rg.grid_in,
            dst_grid=dst,
            out=args.out,
            sources={
                "src": str(args.fst),
                "dst": f"aether.grids.global_latlon(dlon={args.dlon}, dlat={args.dlat})",
            },
            extra={"var": var, "method": args.method},
            mesh_stride_src=max(args.mesh_stride * 4, 20),
            mesh_stride_dst=max(args.mesh_stride, 10),
        )
        print(f"wrote {args.out}")
        return 0

    if args.input is None:
        plot_grid_extent(dst, out=args.out, mesh_stride=args.mesh_stride)
        print(f"wrote {args.out}")
        return 0

    import xarray as xr

    ds = xr.open_dataset(args.input)
    rg = Regridder(ds, dst, method=args.method)
    out = rg(ds)
    name = args.var or list(out.data_vars)[0]
    if args.triptych:
        plot_regrid_triptych(
            ds[name] if name in ds else ds[list(ds.data_vars)[0]],
            out[name],
            src_grid=rg.grid_in,
            dst_grid=dst,
            out=args.out,
            sources={
                "src": str(args.input),
                "dst": f"aether.grids.global_latlon(dlon={args.dlon}, dlat={args.dlat})",
            },
            extra={"var": name, "method": args.method},
            mesh_stride_src=max(args.mesh_stride * 2, 8),
            mesh_stride_dst=args.mesh_stride,
        )
    else:
        plot_regrid(
            out[name],
            src_grid=rg.grid_in,
            dst_grid=dst,
            title=f"aether {args.method}",
            out=args.out,
            mesh_stride=args.mesh_stride,
        )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
