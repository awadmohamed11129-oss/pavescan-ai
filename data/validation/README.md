# data/validation/ — Lane V validation inputs

Version-controlled inputs for the "validation without the drive" work.

- `SOURCES-LICENCE.txt` — provenance and licence for every external source
  (Toronto capital works, Mapillary imagery, DC DDOT PCI, DataSF PCI).
  This is a **tracked copy** of `data/ground_truth/LICENCE.txt`, which lives in a
  git-ignored directory. A validation study's provenance must survive in git.
- `toronto_route/route.csv` + `route.gpx` — the 50-block Toronto correlation route
  as generated on 2026-08-28 by `scripts/build_correlation_route.py`
  (`--as-of 2026-08-28`, defaults otherwise). Committed so the block list is fixed
  before any imagery is seen. `route.html` is regenerable and deliberately not tracked.

**Downloaded imagery is never committed here.** Mapillary images cache to
`data/validation/mapillary/`, which is git-ignored.
