"""Hand a finished scan to a GIS: GeoJSON, CSV and GeoPackage.

A PDF is something a city reads. A GIS layer is something a city *works* with
-- joins to its own road inventory, filters by priority, hands to a contractor.
Until now PaveScan had no way out at all, which meant every number in the
report was trapped in the report.

Three formats, each doing the job it is actually good at:

* **GeoJSON** -- the universal interchange. One point per scored, located
  defect. Written with the standard library, because a FeatureCollection is
  a dict and pulling in a GIS stack to serialise one would be silly.
* **CSV** -- the flat table, for the half of municipal work that happens in a
  spreadsheet. Same attributes, plus explicit latitude/longitude columns. No
  nested JSON in a cell.
* **GeoPackage** -- the GIS-native container, and the only one of the three
  that can hold more than one layer. It carries the defects, the segment lines,
  and a one-row `metadata` table recording what was scored and what was
  excluded, so the counts in the file can be checked against the page without
  anyone having to remember them.

`geopandas` is imported lazily, inside `build_geopackage` alone. Everything on
the Report page's ordinary render path stays clear of it -- the same rule
`src/mapping/streets.py` follows for osmnx.

Coordinates are lon/lat, EPSG:4326, in that order. GeoJSON is x,y; a lat,lon
feature lands in the Indian Ocean and nothing warns you.
"""

from __future__ import annotations

import csv
import io
import json
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.reporting.segments import build_chainage, split_runs

# Order matters: it is the CSV's column order and the GeoPackage's field order,
# and both are read by people. Identity first, then how bad, then where.
DEFECT_FIELDS = (
    "class_name",
    "safety_priority",
    "severity",
    "severity_score",
    "confidence",
    "width_px",
    "area_px",
    "n_sightings",
    "street",
    "best_frame",
    "recommended_action",
)

SEGMENT_FIELDS = (
    "segment_id",
    "street",
    "start_m",
    "end_m",
    "length_m",
    "pci",
    "pci_exact",
    "rating",
    "n_defects",
)


def _feature(geometry: dict | None, properties: dict) -> dict:
    return {"type": "Feature", "geometry": geometry, "properties": properties}


def defect_features(
    defects: Sequence[Mapping[str, Any]],
    street_names: Mapping[str, str] | None = None,
) -> list[dict]:
    """One GeoJSON Point feature per scored defect that has a position.

    `defects` are the deduped scan defects **after** cover exclusion -- the same
    list the Report page counts and scores, so the export cannot disagree with
    the page it was downloaded from.

    A defect whose frames never got a GPS fix is left out: it has no place on a
    map. It is still scored and still in the PDF, and the GeoPackage's metadata
    layer records both counts so the difference is explainable.
    """
    names = street_names or {}
    features = []
    for d in defects:
        lat, lon = d.get("lat"), d.get("lon")
        if lat is None or lon is None:
            continue
        frame = d.get("best_frame")
        features.append(
            _feature(
                {"type": "Point", "coordinates": [float(lon), float(lat)]},
                {
                    "class_name": d.get("class_name"),
                    "safety_priority": d.get("safety_priority", "routine"),
                    "severity": d.get("severity"),
                    "severity_score": round(float(d.get("severity_score", 0.0)), 3),
                    "confidence": round(float(d.get("confidence", 0.0)), 4),
                    "width_px": round(float(d.get("width_pixels", 0.0)), 1),
                    "area_px": int(d.get("area_pixels", 0)),
                    "n_sightings": int(d.get("n_sightings", 1)),
                    "street": names.get(frame),
                    "best_frame": frame,
                    "recommended_action": d.get("recommended_action", ""),
                },
            )
        )
    return features


def segment_features(
    segments: Sequence[Mapping[str, Any]],
    coords: Mapping[str, tuple[float | None, float | None]],
) -> list[dict]:
    """One GeoJSON line per segment, drawn along the frames it covers.

    Works for both cuts of the route. Street segments and the fixed-length
    reporting segments share one chainage axis, so the line follows the road
    that was actually driven rather than a straight chord -- with one catch
    that has to be handled or the chord comes back far worse.

    That axis is a *concatenation*. `build_chainage` credits a recording break
    as 0 m, so the next clip's first frame sits at exactly the same metre mark
    as the previous clip's last, and the two can be kilometres apart. Selecting
    frames by chainage alone therefore hands a segment a point from the wrong
    clip: on the demo scan four 100 m rows drew 989, 2837, 7766 and 10385 m,
    and one 286 m street drew 10570 m straight across the city.

    So frames are collected **by run**, not by chainage equality. A run that
    merely abuts this segment contributes nothing (abutting is not
    overlapping); a segment genuinely spanning a seam -- a street the drive
    returns to in a later clip -- becomes a MultiLineString of the stretches it
    really covers, with no line drawn between them.

    Within a run the interval is closed at both ends, so neighbouring segments
    meet at their shared frame and each draws its full claimed length.

    A segment with fewer than two located frames in any run is skipped: one
    point is not a line, and a degenerate geometry breaks readers that a
    missing row does not.
    """
    chainage = build_chainage(coords)
    runs = [
        placed
        for frames in split_runs(coords)
        if (placed := [(f, chainage[f]) for f in frames if f in chainage])
    ]

    features = []
    for i, s in enumerate(segments):
        start, end = float(s["start_m"]), float(s["end_m"])
        parts = []
        for run in runs:
            if min(end, run[-1][1]) - max(start, run[0][1]) <= 0:
                continue
            part = [
                [float(coords[f][1]), float(coords[f][0])]
                for f, pos in run
                if start <= pos <= end
            ]
            if len(part) >= 2:
                parts.append(part)
        if not parts:
            continue
        geometry = (
            {"type": "LineString", "coordinates": parts[0]}
            if len(parts) == 1
            else {"type": "MultiLineString", "coordinates": parts}
        )
        pci_exact = s.get("pci_exact")
        features.append(
            _feature(
                geometry,
                {
                    "segment_id": int(s.get("index", i)) + 1,
                    "street": s.get("name"),
                    "start_m": round(start, 1),
                    "end_m": round(end, 1),
                    "length_m": round(float(s.get("length_m", end - start)), 1),
                    "pci": s.get("pci"),
                    "pci_exact": (
                        round(float(pci_exact), 2) if pci_exact is not None else None
                    ),
                    "rating": s.get("rating"),
                    "n_defects": int(s.get("n_defects", 0)),
                },
            )
        )
    return features


def build_geojson(features: Sequence[Mapping[str, Any]]) -> bytes:
    """A FeatureCollection, UTF-8, ready for `st.download_button`.

    No `crs` member: RFC 7946 fixed GeoJSON at WGS84 lon/lat and deprecated the
    member, and readers that still honour one disagree about what it means.
    """
    doc = {"type": "FeatureCollection", "features": list(features)}
    return json.dumps(doc, ensure_ascii=False, indent=1).encode("utf-8")


def build_csv(features: Sequence[Mapping[str, Any]]) -> bytes:
    """The same features as a flat table, with the position spelled out.

    Built from the features rather than from the defects so that the CSV and
    the GeoJSON cannot describe different things.
    """
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer,
        fieldnames=[*DEFECT_FIELDS, "latitude", "longitude"],
        extrasaction="ignore",
    )
    writer.writeheader()
    for f in features:
        lon, lat = f["geometry"]["coordinates"]
        writer.writerow({**f["properties"], "latitude": lat, "longitude": lon})
    return buffer.getvalue().encode("utf-8")


def build_geopackage(
    defects: Sequence[Mapping[str, Any]],
    segments: Sequence[Mapping[str, Any]],
    metadata: Mapping[str, Any],
) -> bytes:
    """Defects, segments and a metadata row in one GeoPackage, as bytes.

    A GeoPackage is a SQLite file and the driver writes to a path, not a
    buffer, so it is built in a temporary directory and read back. A layer with
    nothing in it is omitted rather than written empty -- an empty layer reads
    as "we surveyed and found nothing", which is a different claim.
    """
    import geopandas as gpd
    import pandas as pd
    import pyogrio

    with tempfile.TemporaryDirectory(prefix="pavescan-gpkg-") as tmp:
        path = Path(tmp) / "pavescan.gpkg"

        for layer, features in (("defects", defects), ("segments", segments)):
            if not features:
                continue
            frame = gpd.GeoDataFrame.from_features(features, crs="EPSG:4326")
            frame.to_file(path, layer=layer, driver="GPKG")

        # Non-spatial: an attributes-only GeoPackage table, which is where a
        # count like "8 excluded" can live. GeoJSON and CSV have nowhere to put
        # it, which is most of why the GeoPackage is offered at all. A None has
        # nothing to write and would land its column in object dtype, so the
        # field is left out instead -- which says the same thing.
        row = {k: v for k, v in metadata.items() if v is not None}
        pyogrio.write_dataframe(
            pd.DataFrame([row]),
            path,
            layer="metadata",
            driver="GPKG",
            append=path.exists(),
        )
        return path.read_bytes()


# --- Work orders ------------------------------------------------------------
#
# A GeoJSON layer is what a GIS analyst wants. A work order is what the person
# who actually sends a crew wants: one line per street per urgency, with the
# count, the worst thing on it, the frames to look at, and the deadline the law
# attaches. Everything above this point describes defects; this describes jobs.
#
# Built from the same `features` as build_csv and build_geojson, for the same
# reason they are built from each other: three downloads off one page must not
# be able to describe different scans. That means a defect whose frames never
# got a GPS fix is absent here too -- it has no street to file a job under. The
# GeoPackage metadata layer records n_scored against n_located, so the gap is
# explainable rather than silent.

WORK_ORDER_FIELDS = (
    "street",
    "safety_priority",
    "n_defects",
    "worst_severity",
    "first_frame",
    "last_frame",
    "recommended_action",
    "mms_provision",
    "mms_applies_if",
    "mms_repair_days_by_class",
    "mms_note",
)

# Frames with no street match still need somewhere to go. They get one row per
# priority under this label, which is a statement about the match, not a place.
NO_STREET = "(no street match)"

_SEVERITY_RANK = {"high": 0, "medium": 1, "low": 2}
_PRIORITY_RANK = {"critical": 0, "urgent": 1, "monitor": 2, "routine": 3}


def _binding_standard(class_names: set[str]):
    """The strictest MMS standard among the classes in one row, or None.

    A crew reads one deadline, so a row that mixes potholes and cracks is
    governed by the shorter of the two clocks. "Shorter" is unambiguous here:
    the pothole timeline is at or below the crack timeline at every highway
    class, so comparing the Class 1 entry orders them the same way any class
    would.
    """
    from src.reporting import mms

    # Keyed by section rather than collected into a set: `Standard` holds a
    # dict of per-class days, which makes it unhashable.
    standards = {
        s.section: s for s in (mms.lookup(c) for c in class_names) if s is not None
    }
    if not standards:
        return None
    return min(standards.values(), key=lambda s: s.days_by_class[1])


def work_orders(features: Sequence[Mapping[str, Any]]) -> list[dict]:
    """One row per (street, safety priority), worst first.

    `features` are `defect_features` output -- the located, cover-excluded
    defects the Report page counts.
    """
    from src.reporting import mms

    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for f in features:
        p = f["properties"]
        key = (p.get("street") or NO_STREET, p.get("safety_priority") or "routine")
        groups.setdefault(key, []).append(p)

    rows = []
    for (street, priority), members in groups.items():
        frames = sorted(str(m.get("best_frame") or "") for m in members)
        worst = min(
            members,
            key=lambda m: (
                _SEVERITY_RANK.get(m.get("severity"), 9),
                -float(m.get("severity_score") or 0.0),
            ),
        )
        classes = {str(m.get("class_name")) for m in members}
        standard = _binding_standard(classes)
        uncovered = sum(
            1 for m in members if mms.lookup(str(m.get("class_name"))) is None
        )

        rows.append(
            {
                "street": street,
                "safety_priority": priority,
                "n_defects": len(members),
                "worst_severity": worst.get("severity", ""),
                "first_frame": frames[0] if frames else "",
                "last_frame": frames[-1] if frames else "",
                # The action already on the defect, taken from the worst one in
                # the row -- the reason the row has the priority it has.
                "recommended_action": worst.get("recommended_action", ""),
                "mms_provision": (
                    f"{standard.section} ({standard.heading})" if standard else ""
                ),
                "mms_applies_if": standard.condition if standard else "",
                "mms_repair_days_by_class": (
                    mms.days_by_class_compact(standard) if standard else ""
                ),
                "mms_note": (
                    f"{uncovered} of {len(members)} defect(s) in this row have no "
                    f"repair standard under {mms.CITATION}."
                    if uncovered
                    else ""
                ),
            }
        )

    rows.sort(
        key=lambda r: (
            _PRIORITY_RANK.get(r["safety_priority"], 9),
            -r["n_defects"],
            r["street"],
        )
    )
    return rows


def build_work_order_csv(features: Sequence[Mapping[str, Any]]) -> bytes:
    """The work-order table as CSV bytes, ready for a download button."""
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer, fieldnames=list(WORK_ORDER_FIELDS), extrasaction="ignore"
    )
    writer.writeheader()
    writer.writerows(work_orders(features))
    return buffer.getvalue().encode("utf-8")
