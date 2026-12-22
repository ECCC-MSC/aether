# Use case: ECMWF GRIB to GDPS ETA

Convert ECMWF **GRIB** (hybrid model levels and/or surface) onto the **GDPS G0
ETA** horizontal grid. Hybrid fields are also remapped onto sigma/ETA vertical
levels for WEonG-style contingency post-processing; surface fields are
horizontal-only 2D writes.

Ops discussion suggested `grib_decode` → PGSM → intxfer. Aether already consumes
xarray, so this path **opens GRIB with cfgrib**, remaps with aether, and **writes
FST with boreal-io** — no intermediate `grib_decode` / PGSM.

| Artifact | Path |
|----------|------|
| Remap + write script | [`scripts/ecmwf_grib_to_eta.py`](../../scripts/ecmwf_grib_to_eta.py) |
| Geometry check | [`scripts/grib_eta_geometry.py`](../../scripts/grib_eta_geometry.py) |
| Coastline gallery | [`scripts/plot_ecmwf_grib_to_eta.py`](../../scripts/plot_ecmwf_grib_to_eta.py) |
| Gallery PNGs | [`assets/grib-to-eta/`](assets/grib-to-eta/) |

## Run with published SSM (operators)

aether’s **SSM overlay** ships the library + Mojo kernels on shared loadpy312.
It does **not** ship this use-case script (that stays in the git tree) and does
**not** ship `boreal-io` (separate SSM — required for FST read of `--eta-ref` and
FST write). Shared py312 already provides `cfgrib` / `eccodes`.

| Role | SSM domain (CalVer) |
|------|---------------------|
| Python | ``ssm_python` in site.local.yaml` |
| aether | `a site-local path` |
| boreal-io (FST read/write) | `a site-local path` (≥**2026.9.4** for SPI/`fstluk` select-bit fix, [boreal-io#22](the project repository |

Packaging background: [packaging.md](../packaging.md), [hpc.md](../hpc.md),
[guide/install.md](../guide/install.md).

### Full product (all shortNames → one FST)

```bash
# 1) Load stack (order matters: py312, then overlays)
. r.load.dot "${CMC_SSM_PYTHON:-}"
# optional SSM package prefix: . r.load.dot "$PIXI_SSM"
# optional SSM package prefix: . r.load.dot "$PIXI_SSM"

python -c "import aether, boreal.io, cfgrib; print(aether.__version__, boreal.io.__version__)"

# 2) Script lives in the aether checkout (not inside the SSM domain)
cd /path/to/aether   # git clone / existing tree with scripts/

mkdir -p out
# Hybrid model levels (T1D…): H+V → ETA
python scripts/ecmwf_grib_to_eta.py \
  --grib /path/to/ECMWF_model_level_data/T1D09081200090814001 \
  --eta-ref "" \
  --output out/ecmwf_tt_eta_T1D09081200090814001.std \
  --weights out/ecmwf_ll_to_g0_eta.parquet \
  --reuse-weights
```

(`--vars` / discovery defaults to **all** shortNames in the GRIB. Subset with
`--include` / `--exclude`.)

**Surface-only feed (T2D…)** — no hybrid `t`; horizontal remap only:

```bash
python scripts/ecmwf_grib_to_eta.py \
  --grib /path/to/ECMWF_model_level_data/T2D09080000091021001 \
  --eta-ref "" \
  --output out/ecmwf_sfc_T2D.std \
  --weights out/ecmwf_ll_to_g0_eta.parquet \
  --include 2t,10u,10v
```

**Expected output** (hybrid T1D; geometry check prints `geometry matches ETA reference`):

| Item | Value |
|------|--------|
| File | `out/ecmwf_tt_eta_T1D09081200090814001.std` (~1.4 GiB) |
| Records | `>>` / `^^` + **62×** each of `TT`, `UU`, `VV`, `WW`, `HU` (312 total) |
| Grid | G0 ETA `Z`/`E` 1140×1045, `vctype=SIGMA_1001` |
| Wall (login, cached weights) | ~4 min (UV horizontal ~50 s, Visint `videfset` ~90 s, write ~12 s) |

### Smoke (geometry / write only)

Visint needs **≥2** source hybrids (`FindPos`). Do not use `--max-levels 1`.

```bash
python scripts/ecmwf_grib_to_eta.py \
  --grib /path/to/ECMWF_model_level_data/T1D09081200090814001 \
  --eta-ref "" \
  --max-levels 2 --max-dst-levels 4 \
  --output out/ecmwf_multi_smoke.std \
  --weights out/ecmwf_ll_to_g0_eta.parquet
```

### Field map (GRIB → FST)

Hall7 **hybrid** feeds (T1D…) carry five model-level shortNames. **Surface** feeds
(T2D…) carry 2 m / 10 m / precip diagnostics with no hybrid `t`. Values are written
in **ECMWF native units** (no K→°C or m/s→knots); convert in WEonG post-processing.

| GRIB `shortName` | `typeOfLevel` | FST `nomvar` | Units written | Notes |
|------------------|---------------|--------------|---------------|--------|
| `t` | hybrid | `TT` | K | Visint → ETA |
| `u` / `v` | hybrid | `UU` / `VV` | m/s | `apply_uv` |
| `w` | hybrid | `WW` | Pa/s | |
| `q` | hybrid | `HU` | kg/kg | |
| `2t` | surface | `TT` | K | H-only 2D |
| `10u` / `10v` | surface | `UU` / `VV` | m/s | `apply_uv`, H-only |

Default discovery remaps **every** shortName in the file. Subset with
`--include 2t,10u` or `--exclude tp,sp`, or `--vars t,u,v`. Unmapped shortNames
get a synthesized nomvar (`shortName.upper()[:4]`) and clone FST meta from a
donor ETA field (e.g. `TT` / `P0`).

### CLI flags

| Flag | Default | Meaning |
|------|---------|---------|
| `--grib` | **required** | Source GRIB |
| `--eta-ref` | **required** | Dest grid + sigma + `P0` + FST meta |
| `--vars` | `all` | Discover all shortNames, or comma list (alias for `--include`) |
| `--include` | unset | Allowlist of shortNames (mutually exclusive with `--vars` non-`all`) |
| `--exclude` | unset | Drop shortNames after discovery / include |
| `--output` | `out/ecmwf_tt_eta.std` | Destination FST |
| `--weights` | `out/ecmwf_ll_to_g0_eta.parquet` | Horizontal weight cache |
| `--max-levels` | all | Cap **leading** source hybrids (1 = model top; need ≥2 for Visint) |
| `--max-dst-levels` | all | Cap dest sigma levels written |
| `--horizontal-only` | off | Skip Visint for hybrid fields |
| `--fill-value` | unset (keep NaN) | Optional finite OOB sentinel (e.g. `-999`) |
| `--compare` | on | Geometry check vs `--eta-ref` |

### Outside the source domain (OOB)

Regional hall7 GRIBs do not cover all of G0. Remap always uses aether
`extrap="undef"` → **NaN** outside the source box (~29% of G0).

| Tool | Default OOB |
|------|-------------|
| **PGSM → ezscint** | `MAXIMUM` fill (`valmax + 5%` band); also edge extend / fixed / abort — **no NaN-hole mode** |
| **georef** | `ER_VALUE` + `NoData=NAN` |
| **aether** | `extrap="undef"` → NaN (this script) |
| **this script write** | keep NaN by default; `--fill-value -999` for SPI/librmn typvar `P` without `@@` |

Naming trap: aether `extrap="value"` means **edge-clamp**, not georef’s constant `NoData`.

## How it works

```text
ECMWF GRIB
    │  discover all shortNames (--vars all / --include / --exclude)
    │  cfgrib (filter shortName + typeOfLevel)
    ▼
xarray hypercubes (hybrid and/or surface)
    │  aether Grid.from_lonlat  (src L)
    │  aether grids_from_fst(eta)  (dst E/Z)
    │  Regridder linear  (+ apply_uv for wind pairs)
    ▼
    ├─ hybrid → Visint → ETA 3D
    └─ surface → 2D on G0
    ▼
xarray Dataset (ETA template attrs, >>/^^ only)
    │  boreal.io.write_fst (IEEE; NaN kept unless --fill-value)
    ▼
.std  +  geometry compare (>> ^^ ig* axes)
```

| Step | Tool | Choice |
|------|------|--------|
| GRIB → Dataset | `cfgrib` (on py312) | Direct xarray; skips `grib_decode` |
| Horizontal | `aether.Regridder` (SSM) | PGSM-like stencil; `extrap="undef"` |
| Winds | `Regridder.apply_uv` | Geographic U/V → GEM grid UU/VV |
| Vertical | `VerticalInterpolator.videfset` | Hybrid only; Tier-3 Visint |
| Surface pressure | ETA `P0` | Hybrid feeds often have **no** `sp`/`lnsp` |
| FST write | `boreal.io.write_fst` (boreal-io SSM) | ETA template attrs / stripped `fst_meta_records` |
| Validation | Geometry only | No intxfer field goldens in this use case |

### Code map (`scripts/ecmwf_grib_to_eta.py`)

1. **`discover_short_names` / `resolve_field_specs`** — scan eccodes for all
   shortNames; `--include` / `--exclude` / `--vars`; known map → CMC nomvars;
   others synthesized.
2. **`open_grib_field`** — one cfgrib hypercube per shortName + typeOfLevel.
3. **`hybrid_ab_from_grib`** — eccodes `pv` → full-level A (Pa) / B midpoints;
   Visint path converts A to mb to match ETA `P0`.
4. **`grid_from_regular_ll` / `grids_from_fst`** — source `L`, dest G0 from `>>`/`^^`.
5. **`Regridder`** — Parquet weight cache; scalars via SpMV; wind pairs via
   `apply_uv`.
6. **`_make_visint` + `vertical_to_eta`** — hybrid only: one `videfset`, then
   `visint` per field (vcode **1001**: `P = A + B·P0`).
7. **`build_output_dataset` + `write_fst`** — multi-nomvar Dataset; donor clone;
   SPI-friendly meta (`>>`/`^^` only); optional NaN→`--fill-value`.
8. **`compare_fst_geometry`** — acceptance bar vs ETA ref.

## Visual validation (coastlines)

Developer path (pixi + cartopy). Regenerate::

```bash
. r.load.dot "${PIXI_SSM:-}"
cd /path/to/aether
pixi run -e dev python scripts/plot_ecmwf_grib_to_eta.py --copy-docs
```

### Source footprint

Hall7 feed is a **regional NH** regular lat/lon cube (`lat≈8–90°`, `lon≈185–336°`),
not a global ECMWF field. Coastlines line up with the GRIB lon/lat mesh:

![ECMWF source footprint near-surface](assets/grib-to-eta/source_footprint_near_surface.png)

### Horizontal remap (near-surface hybrid → G0)

Left = GRIB, middle = aether linear on G0 ETA grid, right = finite mask.
Coverage on G0 is **~71%** because the source domain does not fill the full
GDPS grid (Pacific / Asia / SH stay NaN with `extrap="undef"`):

![Near-surface triptych](assets/grib-to-eta/triptych_near_surface_hyb137.png)

Same remapped field, Canada crop:

![Remapped near-surface](assets/grib-to-eta/remapped_near_surface_hyb137.png)

Mid-atmosphere hybrid for pattern check:

![Mid-level triptych](assets/grib-to-eta/triptych_mid_hyb069.png)

### Visint smoke FST (geometry demo — read the caveat)

The smoke FST from `ecmwf_grib_to_eta.py --max-levels 2` took **ECMWF model-top**
hybrids (levels 1–2) and Visint-mapped them onto **near-surface sigma** using
ETA `P0`. Temperatures ~200 K are therefore **upper-atmosphere values sitting
on surface sigma slots** — useful for geometry / write checks, **not** a
physical near-surface product:

![Visint smoke sigma≈1](assets/grib-to-eta/visint_smoke_sigma_00.png)

For physical vertical products, remap the **full** hybrid column (omit
`--max-levels`) before Visint.

## Paths

`--grib` and `--eta-ref` are **required** CLI arguments (no hardcoded defaults).

| Role | Example |
|------|---------|
| Source hybrid GRIB (T1D) | `/path/to/ECMWF_model_level_data/T1D09081200090814001` |
| Source surface GRIB (T2D) | `/path/to/ECMWF_model_level_data/T2D09080000091021001` |
| ETA reference (G0) | `a site-local path` |
| Output FST | `out/ecmwf_tt_eta_T1D09081200090814001.std` |
| Weight cache | `out/ecmwf_ll_to_g0_eta.parquet` |

## Developer alternative (pixi)

Editable tree + `boreal-io` / `cfgrib` from the `dev` feature (no SSM overlays):

```bash
. r.load.dot "${PIXI_SSM:-}"
cd /path/to/aether
pixi install -e dev
pixi run -e dev python scripts/ecmwf_grib_to_eta.py \
  --grib /path/to/ECMWF_model_level_data/T1D09081200090814001 \
  --eta-ref "" \
  --output out/ecmwf_tt_eta_T1D09081200090814001.std
```

## Site7 smoke

```bash
pixi run -e dev pytest -q tests/horizontal/test_ecmwf_grib_to_eta.py -m site7
```

## Ops mapping

| Ops suggestion | This path |
|----------------|-----------|
| `grib_decode` | cfgrib → xarray |
| PGSM horizontal | `aether.Regridder` (SSM) |
| UV rotation | `Regridder.apply_uv` |
| intxfer ETA vertical | Visint `videfset` (Tier-3) |
| `editfst` packaging | `boreal.io.write_fst` (boreal-io SSM) |

## Missing / known gaps

| Gap | Impact | Next step |
|-----|--------|-----------|
| No `sp`/`lnsp` in this GRIB feed | Visint uses ETA `P0` → wrong column pressures for ECMWF hybrids | Need GRIB with surface pressure, or derive lnsp |
| `--max-levels N` takes **top** hybrids | Easy to accidentally Visint TOA into surface sigma | Add `--hybrid-slice` / bottom-N selector |
| Regional source vs global G0 | ~71% finite on dest; SH/Pacific empty | Expected for this feed; document for WEonG |
| No intxfer field goldens | Geometry-only validation | Generate ops golden once, then RMSE |
| Tier-1 has no hybrid→ETA | Script uses Visint Tier-3 | Optional later wire into `VerticalRemapper` |
| UV goldens | `apply_uv` shipped (m/s); no intxfer compare | Add RMSE vs ops UV |
| Full 137×62 ×5-var cost | ~1.4 GiB FST; ~4 min on login with cached weights | Prefer compute node for production |
| G0 vs G1 ETA ref | Locked to G0 for Canada coverage | Re-run with G1 if needed |
| Script not in aether SSM | Operators need a git checkout for `scripts/` | Optional later: console entry point in wheel |
| OpenData vs nomvar naming | boreal-io may emit `AirTemp` vs `TT` | `fst_nomvar` set on write |
| SPI / `c_fstluk` | Fixed in **boreal-io ≥2026.9.4** (select/valid bit 0x01); also write `>>`/`^^` only; optional `--fill-value` | Load boreal-io CalVer with the fix |

## Design choices (why)

- **cfgrib over `grib_decode`:** aether’s contract is xarray in / xarray out; decode→temp FST is pure I/O tax for RPN tools.
- **SSM overlay + separate boreal-io:** aether deliberately does not write FST (`Grid.fst_descriptors()` only); operators load py312 → aether → boreal-io.
- **`extrap="undef"`; NaN by default on write:** matches georef `NoData=NAN` (not PGSM `MAXIMUM`). Pass `--fill-value -999` when SPI/librmn need finite typvar `P` without `@@`.
- **Full-file discovery + `--include`/`--exclude`:** T1D hybrid and T2D surface feeds share one script; no hard-coded `t,u,v,w,q`.
- **No `LA`/`LO` in output meta:** SPI builds Z/E from `>>`/`^^`; re-packing ops `LA`/`LO` broke `c_fstluk` while boreal-io still read them.
- **Geometry-only gate:** matches the agreed acceptance bar until an intxfer/WEonG field golden exists.
- **ETA `P0` fallback:** unblocks the vertical path on hybrid feeds without `sp`/`lnsp`; must be replaced for science use.
