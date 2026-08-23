"""City of Toronto capital-works projects as pavement-condition ground truth.

Toronto computes its own PCI on the ASTM D6433 basis (Pavement Design and
Rehabilitation Guideline) but does NOT publish it -- the open-data catalogue
returns nothing for "pavement condition". What it does publish is the capital
plan: which road blocks are getting resurfaced or reconstructed, and when.

That plan is a *proxy* for condition, and the timing is what makes it usable.
Relative to the date a scan was driven, a block is either:

  RENEWED    work finished before the drive  -> fresh asphalt, expect HIGH PCI
  SCHEDULED  work not started at drive time  -> worn out, expect LOW PCI
  AMBIGUOUS  construction spans the drive    -> unusable, excluded

RENEWED is the positive control. A detector that cannot tell new asphalt from a
block the City has given up on is not measuring condition, and no rank statistic
computed downstream would reveal that on its own.

Data: City of Toronto Open Data. Neither package declares a licence in CKAN --
both return license_id "notspecified" (checked 2026-08-23) -- so reuse is
governed by the portal-wide Open Data Licence rather than by dataset metadata.
write_licence_note() records both facts verbatim beside the cache instead of
asserting one licence, because a dataset published without a licence field is
worth flagging before anyone republishes results from it.

Refreshed "as available", so the cached copy is stamped and reused rather than
re-fetched on every run.
"""

from __future__ import annotations

import datetime as dt
import html
import json
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from urllib.request import urlopen

import geopandas as gpd
import pandas as pd

# Toronto Open Data (CKAN). GeoJSON in EPSG:4326.
SOURCES = {
    "resurfacing": (
        "https://ckan0.cf.opendata.inter.prod-toronto.ca/dataset/"
        "a0ca21b7-9ee0-4ffa-8bde-d538037ad8ba/resource/"
        "c5ba749e-11c5-4899-8f90-d23ada8664b8/download/"
        "road-resurfacing-program-4326.geojson"
    ),
    "reconstruction": (
        "https://ckan0.cf.opendata.inter.prod-toronto.ca/dataset/"
        "0de9b414-6966-4a96-997b-1e261de9239f/resource/"
        "b6178842-4268-4251-8905-d00ab1ca4d14/download/"
        "road-reconstruction-program-4326.geojson"
    ),
}

# CKAN package ids behind those download URLs, for the metadata/licence lookup.
PACKAGE_IDS = {
    "resurfacing": "a0ca21b7-9ee0-4ffa-8bde-d538037ad8ba",
    "reconstruction": "0de9b414-6966-4a96-997b-1e261de9239f",
}

CKAN_PACKAGE_SHOW = (
    "https://ckan0.cf.opendata.inter.prod-toronto.ca/api/3/action/package_show?id="
)

# Portal-level terms. The datasets themselves declare no licence, so this is the
# only statement that covers them -- and it is a site policy, not dataset
# metadata, which is why the note keeps the two apart.
PORTAL_LICENCE = "Open Data Licence - City of Toronto"
PORTAL_LICENCE_URL = "https://open.toronto.ca/open-data-licence/"

# Statute Plane Ontario MTM zone 10 -- metres, correct for the Toronto area.
# All distance work happens here; EPSG:4326 degrees are not metres.
METRIC_CRS = 2952

DEFAULT_CACHE = Path("data/ground_truth")


class GroundTruthClass(str, Enum):
    RENEWED = "RENEWED"
    SCHEDULED = "SCHEDULED"
    AMBIGUOUS = "AMBIGUOUS"


@dataclass(frozen=True)
class Timeline:
    """Construction window parsed from the free-text timeline field."""

    start: dt.date | None
    end: dt.date | None

    def classify(self, as_of: dt.date) -> GroundTruthClass:
        if self.end is not None and self.end < as_of:
            return GroundTruthClass.RENEWED
        if self.start is not None and self.start > as_of:
            return GroundTruthClass.SCHEDULED
        return GroundTruthClass.AMBIGUOUS


# "Q2 2024 - Q3 2025 (Carry-Over)", "Q2 2026 - Q4 2026", "2026", "Q2 2027 - Q4 2028"
_QUARTER_RE = re.compile(r"(?:Q([1-4])\s*)?((?:19|20)\d{2})")
_QUARTER_START = {1: (1, 1), 2: (4, 1), 3: (7, 1), 4: (10, 1)}
_QUARTER_END = {1: (3, 31), 2: (6, 30), 3: (9, 30), 4: (12, 31)}


def parse_timeline(text: str | None) -> Timeline:
    """Free-text construction timeline -> (start, end) dates.

    Absent a quarter the year is taken whole: Jan 1 for a start, Dec 31 for an
    end. That is deliberately the widest reading, so an unquantified year lands
    in AMBIGUOUS rather than being asserted as renewed or scheduled.
    """
    if not text or str(text).strip().lower() in {"nan", "none", ""}:
        return Timeline(None, None)
    matches = _QUARTER_RE.findall(str(text))
    if not matches:
        return Timeline(None, None)

    def _date(match: tuple[str, str], *, end: bool) -> dt.date:
        quarter, year = match
        table = _QUARTER_END if end else _QUARTER_START
        month, day = table[int(quarter)] if quarter else ((12, 31) if end else (1, 1))
        return dt.date(int(year), month, day)

    start = _date(matches[0], end=False)
    end = _date(matches[-1], end=True)
    if end < start:
        start, end = end, start
    return Timeline(start, end)


_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)


def parse_location(text: str | None) -> tuple[str, str, str]:
    """'EXBURY RD<br> From: CALVINGTON DR<br> To: TROUTBROOKE DR' -> parts.

    The field arrives HTML-escaped ('&lt;br&gt;'), so it is unescaped first.
    Returns (street, from_street, to_street); missing parts come back empty.
    """
    if not text:
        return ("", "", "")
    parts = [p.strip() for p in _BR_RE.split(html.unescape(str(text))) if p.strip()]
    street = parts[0] if parts else ""
    from_st = to_st = ""
    for part in parts[1:]:
        low = part.lower()
        if low.startswith("from:"):
            from_st = part[5:].strip()
        elif low.startswith("to:"):
            to_st = part[3:].strip()
    return (street, from_st, to_st)


def _cached(name: str, url: str, cache_dir: Path, refresh: bool) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{name}.geojson"
    if refresh or not path.exists():
        with urlopen(url, timeout=120) as response:
            path.write_bytes(response.read())
    return path


def fetch_dataset_metadata(package_id: str) -> dict:
    """CKAN package_show for one dataset."""
    with urlopen(CKAN_PACKAGE_SHOW + package_id, timeout=60) as response:
        return json.loads(response.read())["result"]


def write_licence_note(cache_dir: Path | str = DEFAULT_CACHE) -> Path:
    """Write LICENCE.txt beside the cache: what CKAN says, then the portal terms.

    The two are reported separately on purpose. Claiming the datasets are
    licensed when their own metadata says otherwise would be inventing
    provenance, and provenance is the whole point of a ground-truth cache.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "Ground-truth source data - provenance and licence",
        f"Retrieved: {dt.datetime.now().astimezone().date().isoformat()}",
        "",
        "Per-dataset licence as declared by the City's CKAN API:",
    ]
    for name, package_id in PACKAGE_IDS.items():
        try:
            meta = fetch_dataset_metadata(package_id)
        except OSError as exc:  # offline: say so rather than omit the section
            lines += [f"  {name}: metadata unavailable ({exc})"]
            continue
        lines += [
            f"  {name} - {meta.get('title')}",
            f"    package id     : {package_id}",
            f"    license_id     : {meta.get('license_id')!r}",
            f"    license_title  : {meta.get('license_title')!r}",
            f"    last_refreshed : {meta.get('last_refreshed')}",
            f"    refresh_rate   : {meta.get('refresh_rate')}",
            f"    download       : {SOURCES[name]}",
        ]
    lines += [
        "",
        "Neither dataset declares a licence of its own. Reuse is therefore",
        f"governed by the portal-wide terms: {PORTAL_LICENCE}",
        f"  {PORTAL_LICENCE_URL}",
        "",
        "That is a site policy, not dataset metadata. Confirm it with the City",
        "before republishing anything derived from these files.",
    ]
    path = cache_dir / "LICENCE.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def load_projects(
    as_of: dt.date,
    cache_dir: Path | str = DEFAULT_CACHE,
    refresh: bool = False,
    sources: dict[str, str] | None = None,
) -> gpd.GeoDataFrame:
    """Load Toronto capital-works projects, classified relative to `as_of`.

    Returns a GeoDataFrame in METRIC_CRS with added columns: source, street,
    from_street, to_street, window_start, window_end, gt_class, length_m.
    """
    sources = sources or SOURCES
    cache_dir = Path(cache_dir)
    # Provenance travels with the cache: a stamped copy of someone else's data
    # with no record of where it came from is not evidence.
    if refresh or not (cache_dir / "LICENCE.txt").exists():
        write_licence_note(cache_dir)
    frames = []
    for name, url in sources.items():
        gdf = gpd.read_file(_cached(name, url, cache_dir, refresh))
        gdf["source"] = name
        frames.append(gdf)

    combined = gpd.GeoDataFrame(
        pd.concat(frames, ignore_index=True), crs=frames[0].crs
    ).to_crs(METRIC_CRS)

    located = combined["LOCATION"].map(parse_location)
    combined["street"] = [x[0] for x in located]
    combined["from_street"] = [x[1] for x in located]
    combined["to_street"] = [x[2] for x in located]

    timeline_col = "DURATION/ Construction Timeline"
    timelines = combined.get(timeline_col, pd.Series([None] * len(combined))).map(
        parse_timeline
    )
    # START_YEAR is the fallback when the timeline text is unparseable: it is the
    # only other date signal, and STATUS is ~99% "Active" so it discriminates
    # nothing (1626 of 1644 resurfacing rows, measured 2026-08-22).
    fallback = combined.get("START_YEAR", pd.Series([None] * len(combined)))
    resolved = []
    for timeline, start_year in zip(timelines, fallback, strict=True):
        if timeline.start is None and str(start_year).isdigit():
            year = int(start_year)
            timeline = Timeline(dt.date(year, 1, 1), dt.date(year, 12, 31))
        resolved.append(timeline)

    combined["window_start"] = [t.start for t in resolved]
    combined["window_end"] = [t.end for t in resolved]
    combined["gt_class"] = [t.classify(as_of).value for t in resolved]
    combined["length_m"] = combined.geometry.length
    combined["project_id"] = (
        combined["source"].str[:5] + "_" + combined.index.astype(str)
    )
    return combined
