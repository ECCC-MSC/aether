# boreal-io ticket: Spooki-parity lon/lat for SpatialWeightedAveraging (#33)

**Copy to boreal-io GitLab when opening the ticket.**

## Title

Spooki-parity lon/lat meshes for SpatialWeightedAveraging (#33 product path)

## Problem

boreal-postproc builds `Grid.from_dataset(ds)` from boreal-io cubes and calls aether
`spatial_weighted_average`. Without Spooki-identical geographic meshes, KM +
`exclude_edges` on NAT Z mis-masks (~15k `-1` cells on catalog test_1 vs ~41 in
the aether Spooki harness with test-oracle gdll).

aether **does not** call librmn at runtime (SSM/librmn is test-oracle only).
POINTS global Z wrap (catalog test_9) is fixed in aether via Z `lon_periodic`;
remaining KM gaps on the product path are **cube lon/lat quality**.

## Ask

Ensure boreal-io cubes carry `lon`/`lat` equivalent to Spooki
`getLatLon2dVector` / librmn `gdll` for:

| grtyp | Fixture | Notes |
|-------|---------|-------|
| **Z** (NAT rotated) | `input_nat.eta` | 2-D `lon(y,x)` / `lat(y,x)` from E-pole + `rlon`/`rlat` (float32 round-trip) |
| **G** | `GlbHyb_gridG_reduit.std` | Gaussian lat/lon mesh |
| **L** | `GlbPres_gridL*.std` | Regular lat-lon from ig* or explicit 2-D coords |

## Suggested cube contract

**Dataset attrs:** `grtyp`, `ig1`–`ig4`, `ni`, `nj`

**Coordinates (one of):**

- 2-D `lon(y,x)`, `lat(y,x)` — preferred on product path, or
- 1-D `rlon`/`rlat` + `rotated_pole` (or `fst_xlat1` … `fst_xlon2` on pole var)

**Optional traceability:** `fst_source_path` (debug only; aether will not open FST
via librmn)

## Acceptance

boreal-postproc catalog `SpatialWeightedAveraging.yaml` cases **test_1**, **test_11**,
**test_16**, **test_17**, **test_18** pass at `atol=rtol=0.1` with plain
`Grid.from_dataset(ds)` — no gdll flag, no aether FST sidecar.

## Out of scope

- **test_12** NaN vs `-999` (boreal-postproc WriterStd)
- **test_13** Spooki #120 expected fail

## aether side (done)

- Kernel parity: KM `ez_calcdist` formula, exclude_edges, wrap, gates, TYPE_X
- Z/# `lon_periodic` for global POINTS wrap
- Spooki harness uses test-only librmn gdll oracle when SSM loaded

## Related

- aether GitLab **#33**
- boreal-postproc `tests/catalog/SpatialWeightedAveraging.yaml`
