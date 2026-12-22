# Horizontal remapping

How aether remaps fields from one lon/lat grid onto another. Recipes and kwargs:
[usage.md](usage.md). Backend trees: [architecture/overview.md](../architecture/overview.md).
Pitfalls: [gotchas.md](gotchas.md).

## What it changes

Horizontal remap **interpolates field values** onto destination lon/lat points. It
does not only rewrite coordinates: each output sample is a weighted combination
of source neighbours (or an overlap integral for conservative). Leading dims
such as time or vertical are kept; only the spatial dims are replaced with the
target `y` / `x` (plus `lon` / `lat` coords).

## Session model (`Regridder`)

xESMF-shaped API: construct once, apply many times.

```python
from aether import Regridder, grids

dst = grids.global_latlon(lon_min=-180, lon_max=180, dlon=0.25, dlat=0.25)
rg = Regridder(ds, dst, method="bilinear", filename="weights.parquet")
out = rg(ds)  # Dataset / DataArray / ndarray
```

| Step | What happens |
|------|----------------|
| Construct | Resolve src/dst `Grid` from Dataset attrs or an explicit `Grid`; build or load weights |
| Call `rg(indata)` | Apply those weights to each spatial field |

Constructor inputs may be `xr.Dataset`, `xr.DataArray`, or `Grid`. Apply accepts
the same, plus raw `ndarray` (then you own shapes).

## Data flow

```text
Dataset / Grid attrs
        │
        ▼
  Grid (lon/lat, grtyp handler)
        │
        ▼
  build_weights  ── stencil / conservative / proxy
        │            Mojo if n_dst large, else NumPy
        ▼
  Weights (COO → CSR cache)  ↔  Parquet reuse
        │
        ▼
  apply_weights  ── Mojo CSR (default) / SciPy CSR
        │
        ▼
  remapped Dataset (+ attrs provenance)
```

Weights depend only on **geometry and method**, not on the field values. That
is why the same `Regridder` can remap many variables / times cheaply after one
build.

## Methods

| Kind | Names | Behaviour |
|------|-------|-----------|
| Stencil | `nearest`, `bilinear` / `linear`, `cubic`, `subnearest`, `sublinear` | Real COO builders from source neighbours |
| Conservative | `conservative`, `normalized_conservative`, `iv_conservative`, `iv_normalized_conservative` | Real spherical overlap (L/A/B rect + Z/E/#/O/X polygon; Mojo clip @ `n_dst≥50k`) |
| Aggregates | `average` / `aggr` | Real reverse-locate + Chebyshev box (`nwgt`, `naggrmax`); equal `1/N` weights |
| Mixed | `mixt` / `mixtbc` | Per-dest blend: aggregation if donors ≥5 / ≥13, else linear / cubic |
| Other AGG / geometry proxies | `maximum`, `sum`, … and length/point `IV_*` | Dispatch to nearest or bilinear **proxies** |
| Special | `nop`, `buffer`, `weightindex` | No normal build / special apply paths |

Coverage matrix: [parity/feature-matrix.md](../parity/feature-matrix.md).

## Wind components (UU / VV)

Scalar `rg(uu)` is **not** enough on rotated grids. Use::

```python
uu_out, vv_out = rg.apply_uv(uu, vv)              # mode="auto"
uu_out, vv_out = rg.apply_uv(uu, vv, mode="interpuv")
w = rg.weights.with_uv_angles(cosa, sina)         # length n_dst
rg2 = Regridder(src, dst, weights=w, ...)
uu_out, vv_out = rg2.apply_uv(uu, vv, mode="weightindex")
```

Dataset apply remaps **UU+VV together** via `apply_uv` when both are present
(`name` or `fst_nomvar`/`nomvar`). A lone UU or VV is a scalar remap. Wind
direction (`WD`) is skipped unless `method="nearest"` (Spooki aborts otherwise).
Do not treat a UV-modulus field as a vector.

Point destinations (`grtyp="Y"`, including `(1, n)` / `(n, 1)`)::

```python
from aether import Grid, Regridder

dst = Grid.from_lonlat(lon[None, :], lat[None, :], grtyp="Y")
rg = Regridder(src, dst, method="bilinear", extrap="nearest")
out = rg(ds)  # UU/VV via apply_uv
```

- **interpuv** — SpMV then `UV2WD(src)` → `WD2UV(dst)` (L/A/B/G + E / Z#E + N/S + O/X mesh bases + M as EN)
- **weightindex** — SpMV then per-dest `cosa`/`sina` rotate (georef coupling)
- **auto** — weightindex if angles present, else interpuv
- **U (Yin-Yang)** — on-grid `uv2wd`/`wd2uv` split Yin/Yang and run the E path; remap uses `from_yin_yang` + InterpYYUV-style MaskYY merge of speed/direction (interpuv only)
- **on-grid E / U `uv2wd`** — same Mojo `e_uv2wd_compact` as compact InterpUV dest samples (ravel 2-D/3-D; NumPy fallback)
- **on-grid L/A/B/G / N/S `uv2wd`** — Mojo `labg_uv2wd_compact` / `n_uv2wd_compact` / `s_uv2wd_compact` (fused hypot + meteorological direction). Direction-only: `uv2dir` (WindDirection). Pass `g.lat`/`g.lon` (already wrapped); L ignores them. Build `Grid.from_dataset` **once per cube**. E/U: `rlat=g.rlat, rlon=g.rlon` (cached).

```python
from aether import Grid, Regridder
from aether.uv import uv2dir, uv2wd

g = Grid.from_dataset(ds)  # once per cube, not per plugin compute()
wd = uv2dir(g, uu, vv, g.lat, g.lon)
spd, wd = uv2wd(g, uu, vv, g.lat, g.lon, rlat=g.rlat, rlon=g.rlon)  # E/U

# Same Grid for Coriolis / remaps — avoid re-harvesting lon/lat (#40):
lat = g.lat  # already materialised; O(1) field access
rg = Regridder(g, dst, method="bilinear", extrap="nearest")  # prefer Grid over Dataset
```

**Grid reuse (#40):** build `Grid.from_dataset` **once per cube**. Pass that `Grid` into
`Regridder(src=g, …)` instead of the raw Dataset when the same cube is remapped
repeatedly. One-shot `grid.lat` consumers (Coriolis) pay construction once; do not
rebuild per plugin `compute()`. Curvilinear KD trees are cached on the `Grid`
instance after the first `ll_to_xy`.
- **true-north UUN/VVN** — `grid_uv_to_en(g, uu, vv)` (ezscint `gdlluvfuv` / georef UV2UV). Not `uv2wd` then L `wd2uv`.

Visual smoke (GDPS ops UU/VV by default; ``--synth`` for E→L)::

    pixi run -e dev gallery-uv   # → out/uv_quiver_gallery/uv_GDPS_Z_to_L_bilinear.png

H2: `test_georef_uv_field_parity` (analytic EN→grid wind vs georef `InterpUV`).

## Extrapolation

Off-grid destination points (outside the source domain):

| `extrap` | Effect |
|----------|--------|
| `undef` (default) | Fill with `extrap_value` (default NaN) |
| `value` | Clamp stencil to the source edge (bilinear/cubic stay interpolants) |
| `nearest` | Interior keeps the method; dests outside the source box take the nearest source cell (weight 1) |
| `abort` | Raise if any destination needs extrap |

## Ocean land masks (d.cstintrp-style)

Opt-in on `Regridder` (defaults leave H0–H3 unchanged):

| Kwarg | Default | Effect |
|-------|---------|--------|
| `src_mask` / `numpy.ma` | none | Wet=1/True; dry donors dropped + row renorm |
| `dst_mask` | none | Dest wet iff `dst_mask >= mtrsh` |
| `mtrsh` | `0.5` | Dest-mask threshold |
| `zland` / `landval` | `F` / `-999.9` | Post-fill land: `zland`⇒0; `-999.9`⇒no fill; `999.9`⇒mean of wet |
| `nsprd` | `0` | Near-coast field fill iterations before remap (non-U needs source mask; U panels: finite wet if omitted; cubic ≥2) |
| `snbdy` / `sebdy` / `snrep` / `serep` | inactive | Src topology → `Grid.attrs` (NEMO: T/F⇒`nrepeat=1`, `sebdy`⇒`werepeat=2`) |
| `dnbdy` / `debdy` / `dnrep` / `derep` | inactive | Dest topology attrs |
| `nbdyf` | `0` | Dest rim extrapolate (copy inward) after SpMV |

```python
rg = Regridder(
    src, dst, method="bilinear",
    dst_mask=ocean, zland=True, nsprd=2,
    sebdy=True, snbdy="T",  # NEMO-like E–W + T-fold
    nbdyf=1,
)
out = rg(np.ma.masked_where(land, field))
```

See [gotchas.md](gotchas.md).

## Weight reuse (Parquet)

Weights are geometry-only sparse coefficients. **Build** can dominate (large
dest, Yin–Yang → dense L, etc.); **apply** is cheap and reusable across
variables, times, and forecasts on the same grid pair.

```python
# 1) Build + save
rg = Regridder(ds, dst, method="bilinear", filename="weights.parquet")
out = rg(ds)  # writes Parquet as a side effect of construct

# 2) Later process / next lead — load + apply only
rg = Regridder(
    ds, dst, method="bilinear",
    filename="weights.parquet",
    reuse_weights=True,  # requires existing file
)
out = rg(ds)
```

You can also write explicitly after construct:
`rg.weights.to_parquet(path)` or the xESMF-shaped alias `rg.to_netcdf(path)`
(Parquet, despite the name).

**Benefit:** amortize build cost over many applies; keep Parquet next to the
suite and pass `--reuse-weights` / `reuse_weights=True` on subsequent runs.
Change method, extrap geometry, or src/dst resolution → rebuild (new file or
omit `reuse_weights`).

`reuse_weights=True` without a readable `filename` raises. Vertical APIs do not
save coefficients. See [usage.md](usage.md).

## Neighbourhood mean (`spatial_weighted_average`)

Spooki **SpatialWeightedAveraging** on a single `Grid` (not a remap): for each
cell, mean neighbours within `search_radius` (POINTS index-space or KM via
librmn ``c_ez_calcdist``, R=6370997 m), UNIFORM or GAUSSIAN weights, optional
ME/MG/SLX gates and `exclude_edges` / `force_global`. Mojo-parallel by default
(`AETHER_SPATIAL_BACKEND`).

```python
from aether import Grid, spatial_weighted_average

out = spatial_weighted_average(
    grid, field, search_radius=5.0, distance_type="km", kernel_type="uniform",
    exclude_edges=True,
)
```

**Spooki parity (#33):** KM distance uses pure-aether ``_ez_calcdist_m`` (spherical
law of cosines, R=6370997 — same formula as librmn ``ez_calcdist``). ``exclude_edges``
uses Spooki ``rayonPts = round(r_km / dy0)`` from the same distance.
``Grid.from_index(ni, nj, grtyp="X")`` supports TYPE_X / ReaderCsv cubes with no
lon/lat for ``distance_type="points"``. Global repeated-longitude grids wrap when
``grid.lon_periodic()`` or ``force_global=True`` (Z/# detect repeated seam columns
on 2-D curvilinear meshes).

**Product-path lon/lat (boreal-io):** ``Grid.from_dataset(ds)`` uses ``lon``/``lat``
coordinates on the cube. For KM parity on NAT Z / G / L, boreal-io must attach
Spooki-equivalent geographic meshes (see
[boreal-io spatial-weighted lon/lat](../parity/boreal-io-spatial-weighted-lonlat.md)).
Aether has no librmn runtime dependency.

Golden harness (test oracle gdll when SSM loaded):
``SPOOKI_DIR=... pytest tests/horizontal/test_spatial_weighted_spooki.py``.

## Digital filter (`stenfilt`)

PGSM / Spooki **FilterDigital** on a 2-D slab (not a remap, no `Grid`): odd-length
weights, normalize, **X then Y** per pass, truncated/renormalized near edges
(`h = min(i, n-1-i, L//2)`). Border indices `0` and `n-1` along the filtered
axis are not written in that pass (Fortran `I=2..NI-1`). Length-1 weights zero
interiors (Fortran empty facteur); corners keep the input. Mojo by default
(`AETHER_STENFILT_BACKEND`).

```python
from aether import stenfilt

out = stenfilt(uu, weights=(1, 1, 1), repetitions=1)
out3 = stenfilt(uu, weights=(2, 4, 2), repetitions=3)
```

Spatial dims last: `(..., ny, nx)`. Dataset / etiket wrapping stays in the
consumer (boreal-postproc FilterDigital). Goldens:
``SPOOKI_DIR=... pytest tests/horizontal/test_stenfilt.py``.

## Yin–Yang (U)

Two panels must be stitched before remapping to a single target:

```python
rg = Regridder.from_yin_yang(ds_yin, ds_yang, dst, method="bilinear")
out = rg(ds_yin)
```

Flat “Y-grid” lon/lat alone is not enough for U field parity — use this helper.
With panel poles + rotated axes, overlap merge uses MaskYY yin-priority; without
poles, closer-panel KD. Details: [gotchas.md](gotchas.md).

## Defaults that matter

- **Apply:** Mojo CSR when `aether_kernels` loads; SciPy CSR fallback.
- **Stencil build:** Mojo when `n_dst ≥ 65_536` (else NumPy), unless env overrides.
- **Conservative build:** Mojo when `n_dst ≥ 50_000` (rectilinear + polygon); cell quads stay NumPy.
- Multi-var Datasets can apply variables concurrently (`var_workers` /
  `AETHER_APPLY_VAR_WORKERS`).

Env / kwargs: [flags.md](flags.md). Speed: [performance.md](../performance.md).

## CLI

```bash
aether-regrid input.nc -o out.nc -m bilinear --dlon 0.25 --dlat 0.25 \
  --weights weights.parquet --reuse-weights --extrap undef
```

Gallery / maps / coverage CLIs: [usage.md](usage.md).

Next: [vertical.md](vertical.md) · [usage.md](usage.md) · [gotchas.md](gotchas.md)
