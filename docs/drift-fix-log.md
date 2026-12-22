# Drift-fix log

Choices and struggles while fixing confirmed aether bugs against aether-spec.
aether-spec vectors and tolerances were not edited.

Neon can read this file while reviewing.

## Kept on purpose

- `c5_last_row_donor`: keep `near_coast_spread`. The Fortran pull-back of an index that lands on `n` stays an `AUDIT_DRIFT`. Confirmed by the user.
- `e8_kd_tie`: keep the minimum flat index. Fortran `nint` picking 1-based column 2 stays an `AUDIT_DRIFT`. Confirmed by the user.

Also left unchanged: `g1_e`, `q1b_l_coarsen`, `g4_conservative`, `g4_normalized`, `c6_tfold_oob`, `d_f_zerosum`, `e8_far_gate`, and 5001 support (`v1_5001_refused`).

## Fixes

### `d_p3_knot` — AGREE

`src/aether/barbs.py`: `_KT_PER_MS = 3600.0 / 1852.0`. No Mojo barb kernel had `0.514444`. `tests/horizontal/test_barbs.py` used the old factor and was updated.

### `m1_linear_despite_cubic_entry` — AGREE

`src/aether/mir_matrix.py` `find_mir_entry`: the requested method is still validated up front. An index row whose method is not a known alias is skipped. `m1_cubic_unsupported` stays AGREE.

### `i2_nearest_tie` — AGREE

`src/aether/vertical/_numpy.py` and `src/aether_kernel_parts/vertical.mojo`: float64 strict `<`, so a tie keeps the upper sample.

Struggle: the old comment said float32 `<=` was deliberate so Visint lnP ties match Spooki IV/51. The spec lock is stock `Interp1D_NearestNeighbour_X8`. `tests/vertical/test_vertical.py` expected the lower sample (`10`) and now expects `20`.

### `d_p2_tie`, `d_p2_boundary` — AGREE

`src/aether/extrema.py` and `src/aether_kernel_parts/extrema.mojo`: all 8 neighbours must be finite, highs are strict `>`, lows are strict `<`. A non-periodic border cell is not an extremum.

Struggle: that rule also dropped the dateline low in `test_extrema_dateline_min_periodic` (column `i=0` on a periodic L grid). Choice: `flags_numpy` stays non-periodic for the spec adapter. `extrema()` on a `lon_periodic()` grid uses a NumPy path that wraps `i` and still requires a full strict neighbourhood. The Mojo flag kernel stays the non-periodic rule.

### `c2_nint_half`, `d_e_nearest_n` — AGREE

Fortran `NINT` (`floor(x+0.5)` for `x>=0`, `ceil(x-0.5)` for `x<0`) replaced `np.rint` only in `src/aether/aggregation.py` and the nearest locate in `src/aether/vectorized.py`. The Mojo aggregation kernel and `_clip_nearest_ij` use the same half-away-from-zero rule. `np.rint` in transect and extrema centroids was left alone.

### `d_f_mojo_ulp` — AGREE

`src/aether_kernel_parts/stenfilt.mojo`. A split mul/add in registers was still contracted. Choice: store each product through the temp buffer, then add the reloaded float32, so the multiply rounds before the add. The audit was still red until `src/aether_kernels.so` was rebuilt; the loader prefers that `.so` over the `.mojo` source. `d_f_zerosum` still raises `ValueError`.

### `v2_5100_missing_sfc_ls` — AGREE

`src/aether/vertical/_levels.py`: vcode 5100 with no `p0_ls` raises `5100 requires two surface fields`. The same guard is in `src/aether/_mojo/vertical.py`. Callers that want the old P0 copy must pass `p0_ls=p0`.

### `v2_21001_mels_missing` — still AUDIT

Struggle: `levels_numpy` now takes `ref_namel` and raises `sfc_ls is required` only when that name is non-blank. The spec adapter calls `levels_numpy` and does not pass `ref_namel` or the rcoefs, so MELS and the blank-name copy look the same from aether. Raising on every missing `p0_ls` for 21001 would turn the agreeing `v2_21001_blank_ref_copies` vector into a drift. Left the default as "blank, copy" so that vector stays AGREE. This one needs the spec adapter to forward `ref_namel` before it can become AGREE. aether-spec was not edited.

### `v1_5001_refused` — still AUDIT, on purpose

Removed the `max(|A|) < 2000` then `A *= 100` branch in `levels_numpy`. 5001 is still computed. The extract refuses it because hybrid pressure is fst-spec L6, so the id stays `AUDIT`.

### `g1_l` — AGREE

`Grid.__post_init__` wraps every longitude. Setting the axis in `LHandler.from_rpn` was not enough. Choice: `lon0 >= 0` sets `attrs["lon_convention"] = "0_360"`, `__post_init__` skips the wrap, and `LHandler.xy_to_ll` does not wrap that axis. `lon0 < 0` (the pm180 sample, and the default `-180`) still wraps. Other grtyp handlers were not changed.

### `m3_row_lon_o2_r0` — AGREE

`reduced_gg_lonlat` returns `k * 360 / pl[row]` and no longer calls `wrap_longitude`. Other grids and WMS tiles still wrap.
