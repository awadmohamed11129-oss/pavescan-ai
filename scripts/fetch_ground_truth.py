"""Download and cache the City of Toronto capital-works ground truth.

Two datasets stand in for the pavement condition Toronto measures but does not
publish: the Road Resurfacing Program and the Road Reconstruction Program. This
fetches both, caches them, writes a provenance note, and prints how the blocks
fall into RENEWED / SCHEDULED / AMBIGUOUS for a given date.

Run it before a correlation test to refresh the cache, or on its own to see how
much usable contrast the City's plan offers around a drive date. The class split
is what decides whether a test is even possible -- fewer than five blocks per
class and the scorer will (correctly) refuse to produce a statistic.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.validation.ground_truth import (
    DEFAULT_CACHE,
    PORTAL_LICENCE,
    load_projects,
    write_licence_note,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--as-of",
        default=dt.datetime.now().astimezone().date().isoformat(),
        help="date to classify against (YYYY-MM-DD); use the drive date",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="re-download even if a cached copy exists",
    )
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
    args = parser.parse_args()

    as_of = dt.date.fromisoformat(args.as_of)
    cache_dir = Path(args.cache_dir)

    projects = load_projects(as_of=as_of, cache_dir=cache_dir, refresh=args.refresh)
    licence = write_licence_note(cache_dir)

    print("=" * 68)
    print("Toronto capital-works ground truth")
    print("=" * 68)
    print(f"cache dir     : {cache_dir.resolve()}")
    print(f"classified as of : {as_of}")
    print(f"licence note  : {licence.resolve()}")
    print(f"portal terms  : {PORTAL_LICENCE}")
    print("-" * 68)
    for source, count in projects["source"].value_counts().items():
        print(f"{source:>16} : {count} blocks")
    print(f"{'TOTAL':>16} : {len(projects)} blocks")
    print("-" * 68)
    for klass, count in projects["gt_class"].value_counts().items():
        print(f"{klass:>16} : {count}")
    print("-" * 68)
    total_km = projects["length_m"].sum() / 1000
    print(f"total geometry : {total_km:.1f} km of road")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
