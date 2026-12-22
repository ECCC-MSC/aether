# Inspiration

Gitignored clones under `inspiration/` (do not commit). The import and distro name stay `aether`. Canonical GitLab project: `CMDS/aether`.

## Upstream trees

| Tree | Role |
|------|------|
| `georef` | Primary horizontal oracle (H2). BSD-style algorithmic inspiration; product license is LGPL-3.0-or-later. |
| `librmn` / ezscint | H1 geometry (`gdll`) and H3 field oracle. Not a runtime dependency. |
| `ezinterpv`, `vgrid` | Vertical interpolation (Interp1D / Visint). |
| `d.cstintrp` | Ocean / curvilinear cases. |
| `SPI` | WMS grid usage. |
| `earthkit-regrid` | MIR / N320 reference. |
| `xESMF`, `scipy`, `xarray` | API patterns and SciPy fallbacks. Not copied verbatim. |
| `fst-classifier-mojo`, `fst-tools`, `fst-xarray-dataset` | Grid coverage and descriptor references. |

Spooki geometry helpers (barbs, isolines, extrema) are ports of those algorithms. There is no Spooki clone in this tree.

## Where the comparison is written down

- [ported-tools-parity-report.md](ported-tools-parity-report.md)
- [parity/](parity/) horizontal and vertical matrices
- Architecture code map under `docs/architecture/`

FST read and write are boreal-io, not this package.
