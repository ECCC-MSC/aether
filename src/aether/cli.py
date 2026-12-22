"""CLI: regrid an input dataset (netCDF / via xarray) to a global L grid."""

from __future__ import annotations

import argparse
from pathlib import Path


def _split_csv(value: str | None) -> list[str] | None:
    if value is None:
        return None
    names = [part.strip() for part in value.split(",") if part.strip()]
    return names or None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="aether-regrid", description="Regrid with aether")
    p.add_argument("input", type=Path, help="Input netCDF / Zarr / path openable by xarray")
    p.add_argument("-o", "--output", type=Path, required=True, help="Output netCDF")
    p.add_argument("-m", "--method", default="bilinear")
    p.add_argument(
        "--dst",
        type=Path,
        default=None,
        help="Destination grid dataset (default: global lat/lon via --dlon/--dlat)",
    )
    p.add_argument("--dlon", type=float, default=0.25)
    p.add_argument("--dlat", type=float, default=0.25)
    p.add_argument(
        "--lon",
        default=None,
        help="Source longitude variable/coord name (e.g. nav_lon)",
    )
    p.add_argument(
        "--lat",
        default=None,
        help="Source latitude variable/coord name (e.g. nav_lat)",
    )
    p.add_argument(
        "--dst-lon",
        default=None,
        help="Destination longitude variable/coord name when using --dst",
    )
    p.add_argument(
        "--dst-lat",
        default=None,
        help="Destination latitude variable/coord name when using --dst",
    )
    p.add_argument(
        "--variables",
        default=None,
        help="Comma-separated data variables to remap (default: grid-shaped vars)",
    )
    p.add_argument(
        "--exclude",
        default=None,
        help="Comma-separated data variables to skip (e.g. time_counter_bounds)",
    )
    p.add_argument("--weights", type=Path, default=None, help="Parquet weights path")
    p.add_argument("--reuse-weights", action="store_true")
    p.add_argument("--extrap", default="undef")
    args = p.parse_args(argv)

    import xarray as xr

    from aether import Regridder, grids

    ds = xr.open_dataset(args.input)
    if args.dst is not None:
        dst: xr.Dataset | object = xr.open_dataset(args.dst)
    else:
        dst = grids.global_latlon(dlon=args.dlon, dlat=args.dlat)
    rg = Regridder(
        ds,
        dst,
        method=args.method,
        filename=args.weights,
        reuse_weights=args.reuse_weights,
        extrap=args.extrap,
        lon_name=args.lon,
        lat_name=args.lat,
        dst_lon_name=args.dst_lon,
        dst_lat_name=args.dst_lat,
    )
    out = rg(
        ds,
        variables=_split_csv(args.variables),
        exclude=_split_csv(args.exclude),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_netcdf(args.output)
    print(f"wrote {args.output}  method={args.method}  shape={rg.grid_out.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
