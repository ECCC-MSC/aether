---
name: aether
description: Regrid and vertically interpolate CMC and CF xarray fields with aether (Regridder, grids, Yin-Yang, to_pressure, Parquet weights). Not FST I/O.
---

# aether

Mojo-accelerated xarray-in / xarray-out remapping for CMC and CF grids. Import `aether`.

Does **not** read or write FST. Open and write files with boreal-io.

## Install

```bash
pixi install && pixi install -e dev
pixi run test-synthetic
```

Published builds: `pixi add -c conda-forge -c https://conda.modular.com/max-nightly aether`.

Operational files: set `ops_suites_root` in `site.local.yaml`. Examples below use placeholders.

## Common jobs

Put fields on a global lat/lon grid:

```python
from aether import Regridder, grids

dst = grids.global_latlon(dlon=0.25, dlat=0.25)
out = Regridder(ds, dst, method="bilinear")(ds)
```

Vertical remap onto pressure:

```python
from aether import to_pressure

out = to_pressure(ds, [1000, 850, 500, 250])
```

Reuse weights:

```python
regridder = Regridder(ds, dst, method="bilinear")
regridder.weights.to_parquet("/path/to/weights.parquet")
```

## Non-goals

No FST scan/decode/write (boreal-io). No meteorological plugins (boreal-postproc). No plotting (boreal-plots).
