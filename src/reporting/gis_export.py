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

from src.reporting.segments import build_chainage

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
    "deterioration_risk",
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
        deterioration = d.get("deterioration_risk") or {}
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
                    "deterioration_risk": deterioration.get("warning", ""),
                },
            )
        )
    return features


def segment_features(
    segments: Sequence[Mapping[str, Any]],
    coords: Mapping[str, tuple[float | None, float | None]],
) -> list[dict]:
    """One GeoJSON LineString per segment, drawn along the frames it covers.

    Works for both cuts of the route. Street segments and the fixed-length
    reporting segments share one chainage axis, so a segment's frames are
    simply the located frames whose chainage falls inside `[start_m, end_m)` --
    no branch on which kind of segment it is, and the line follows the road
    that was actually driven rather than a straight chord.

    A segment with fewer than two located frames is skipped: one point is not a
    line, and a degenerate geometry breaks readers that a missing row does not.
    """
    chainage = build_chainage(coords)
    ordered = list(chainage.items())

    features = []
    for i, s in enumerate(segments):
        start, end = float(s["start_m"]), float(s["end_m"])
        line = [
            [float(coords[f][1]), float(coords[f][0])]
            for f, pos in ordered
            if start <= pos < end
        ]
        if len(line) < 2:
            continue
        pci_exact = s.get("pci_exact")
        features.append(
            _feature(
                {"type": "LineString", "coordinates": line},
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
