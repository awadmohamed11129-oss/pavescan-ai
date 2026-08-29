"""GIS export: GeoJSON, CSV and GeoPackage from a finished scan.

A city cannot act on a PDF. These are the files that go into ArcGIS or QGIS,
so the tests grade the two things a GIS actually cares about -- geometry in
lon/lat order, and a schema that survives a round trip -- plus the counts,
because an export that quietly drops defects is worse than no export.

GeoJSON and CSV are built with the standard library. Only the GeoPackage needs
geopandas, and only inside the function that writes one.
"""

from __future__ import annotations

import csv
import io
import json
from itertools import pairwise

import pytest

from src.mission import haversine
from src.reporting.gis_export import (
    build_csv,
    build_geojson,
    build_geopackage,
    defect_features,
    segment_features,
)
from src.reporting.segments import build_chainage

# ~5 m apart, heading north, in the part of Scarborough the demo scan drives.
_COORDS = {f"f{i:05d}.jpg": (43.7500 + i * 0.000045, -79.3000) for i in range(20)}

# Two clips ~2.2 km apart on ONE chainage axis. build_chainage refuses to credit
# the jump, so the second clip's first frame sits at exactly the same chainage as
# the first clip's last frame -- which is the tie every `start <= pos < end`
# lookup in this codebase used to get wrong.
_SEAM_COORDS = {
    **{f"a{i:05d}.jpg": (43.7500 + i * 0.000045, -79.3000) for i in range(20)},
    **{f"b{i:05d}.jpg": (43.7700 + i * 0.000045, -79.3000) for i in range(20)},
}


def _drawn_length_m(feature) -> float:
    """Metres the feature actually draws on a map, LineString or Multi."""
    geom = feature["geometry"]
    parts = (
        geom["coordinates"]
        if geom["type"] == "MultiLineString"
        else [geom["coordinates"]]
    )
    return sum(
        haversine(lat1, lon1, lat2, lon2)
        for part in parts
        for (lon1, lat1), (lon2, lat2) in pairwise(part)
    )


def _defect(frame, **over):
    d = {
        "class_name": "Pothole",
        "confidence": 0.62,
        "severity": "high",
        "severity_score": 0.81,
        "safety_priority": "urgent",
        "area_pixels": 1200,
        "width_pixels": 44.0,
        "n_sightings": 3,
        "best_frame": frame,
        "recommended_action": "Fill within 48 hours",
        "lat": _COORDS[frame][0],
        "lon": _COORDS[frame][1],
    }
    d.update(over)
    return d


def _segment(start_m, end_m, **over):
    s = {
        "start_m": start_m,
        "end_m": end_m,
        "length_m": end_m - start_m,
        "pci": 72,
        "pci_exact": 72.4,
        "rating": "Satisfactory",
        "color": "#66BB6A",
        "n_defects": 2,
    }
    s.update(over)
    return s


# --------------------------------------------------------------------------
# Defect features
# --------------------------------------------------------------------------


def test_defect_features_are_points_in_lon_lat_order():
    """GeoJSON is x,y -- a lat,lon feature lands in the Indian Ocean."""
    feats = defect_features([_defect("f00000.jpg")])

    assert len(feats) == 1
    assert feats[0]["type"] == "Feature"
    assert feats[0]["geometry"]["type"] == "Point"
    lon, lat = feats[0]["geometry"]["coordinates"]
    assert lon == pytest.approx(-79.3000)
    assert lat == pytest.approx(43.7500)


def test_defect_features_carry_the_attributes_a_city_would_filter_on():
    props = defect_features([_defect("f00003.jpg")])[0]["properties"]

    assert props["class_name"] == "Pothole"
    assert props["safety_priority"] == "urgent"
    assert props["severity"] == "high"
    assert props["n_sightings"] == 3
    assert props["best_frame"] == "f00003.jpg"
    assert props["recommended_action"] == "Fill within 48 hours"
    assert props["confidence"] == pytest.approx(0.62)


def test_defect_features_drop_the_ones_that_never_got_a_fix():
    """A defect with no position has no place in a map layer.

    It is still scored and still in the PDF; the metadata layer records the
    difference so the two counts are explainable rather than mysterious.
    """
    feats = defect_features(
        [
            _defect("f00000.jpg"),
            _defect("f00001.jpg", lat=None, lon=None),
        ]
    )

    assert len(feats) == 1


def test_defect_features_attach_the_street_the_frame_was_matched_to():
    feats = defect_features(
        [_defect("f00002.jpg"), _defect("f00009.jpg")],
        street_names={"f00002.jpg": "Neilson Road"},
    )

    assert feats[0]["properties"]["street"] == "Neilson Road"
    # Unmatched road is not credited to a street, on the map as in the report.
    assert feats[1]["properties"]["street"] is None


# --------------------------------------------------------------------------
# Segment features
# --------------------------------------------------------------------------


def test_segment_features_are_linestrings_along_the_driven_route():
    feats = segment_features([_segment(0.0, 50.0)], _COORDS)

    assert len(feats) == 1
    geom = feats[0]["geometry"]
    assert geom["type"] == "LineString"
    assert len(geom["coordinates"]) >= 2
    lon, lat = geom["coordinates"][0]
    assert lon == pytest.approx(-79.3000)
    assert lat == pytest.approx(43.7500, abs=1e-3)


def test_segment_features_split_the_route_between_them():
    """Each segment draws its own stretch, meeting at the boundary and nowhere else.

    Counting points and asserting the total is no larger than the route was
    tautological -- almost any bug satisfies it, including drawing a chord
    across a clip seam.
    """
    chainage = build_chainage(_COORDS)
    cut = chainage["f00008.jpg"]
    feats = segment_features([_segment(0.0, cut), _segment(cut, 200.0)], _COORDS)

    assert len(feats) == 2
    first = {tuple(c) for c in feats[0]["geometry"]["coordinates"]}
    second = {tuple(c) for c in feats[1]["geometry"]["coordinates"]}

    # They abut, so they share the boundary frame -- and only that one, or a
    # segment is drawing road that belongs to its neighbour.
    assert len(first & second) == 1
    assert len(first | second) == len(_COORDS)


def test_a_segment_never_draws_a_chord_across_a_clip_seam():
    """What is drawn has to be the length the row claims, at every seam.

    The chainage axis is a concatenation: the next clip's first frame sits at
    the same metre mark as the previous clip's last. Selecting a segment's
    frames by chainage alone therefore hands the second segment a point 2 km
    away, and the map draws a straight line across the city that no one drove.
    On the demo scan that was 100 m rows drawing 989, 2837, 7766 and 10385 m.
    """
    chainage = build_chainage(_SEAM_COORDS)
    seam, end = chainage["a00019.jpg"], chainage["b00019.jpg"]

    feats = segment_features([_segment(0.0, seam), _segment(seam, end)], _SEAM_COORDS)

    assert len(feats) == 2
    for f in feats:
        assert _drawn_length_m(f) == pytest.approx(
            f["properties"]["length_m"], rel=0.05
        )


def test_a_segment_straddling_a_seam_draws_both_stretches_and_no_chord():
    """A street row that recurs in two clips is two places, not one line."""
    chainage = build_chainage(_SEAM_COORDS)
    feat = segment_features([_segment(0.0, chainage["b00019.jpg"])], _SEAM_COORDS)[0]

    assert feat["geometry"]["type"] == "MultiLineString"
    assert len(feat["geometry"]["coordinates"]) == 2
    assert _drawn_length_m(feat) == pytest.approx(
        feat["properties"]["length_m"], rel=0.05
    )


def test_segment_features_carry_the_street_name_when_there_is_one():
    feats = segment_features([_segment(0.0, 50.0, name="Neilson Road")], _COORDS)

    assert feats[0]["properties"]["street"] == "Neilson Road"
    assert feats[0]["properties"]["pci"] == 72
    assert feats[0]["properties"]["rating"] == "Satisfactory"


def test_segment_features_skip_a_stretch_with_no_line_to_draw():
    """One point is not a line. Emitting a degenerate geometry breaks readers."""
    feats = segment_features([_segment(5000.0, 5100.0)], _COORDS)

    assert feats == []


# --------------------------------------------------------------------------
# Serialisation
# --------------------------------------------------------------------------


def test_geojson_is_a_valid_feature_collection():
    feats = defect_features([_defect(f) for f in list(_COORDS)[:5]])
    doc = json.loads(build_geojson(feats).decode("utf-8"))

    assert doc["type"] == "FeatureCollection"
    assert len(doc["features"]) == 5


def test_csv_has_one_row_per_feature_and_a_lat_lon_column():
    feats = defect_features([_defect(f) for f in list(_COORDS)[:4]])
    rows = list(csv.DictReader(io.StringIO(build_csv(feats).decode("utf-8"))))

    assert len(rows) == 4
    assert rows[0]["latitude"] and rows[0]["longitude"]
    assert rows[0]["class_name"] == "Pothole"
    # A spreadsheet is the point: no nested JSON in a cell.
    assert all("{" not in v for v in rows[0].values())


def test_geopackage_carries_all_three_layers_in_epsg_4326(tmp_path):
    gpd = pytest.importorskip("geopandas")

    defects = defect_features([_defect(f) for f in list(_COORDS)[:6]])
    segments = segment_features([_segment(0.0, 50.0, name="Neilson Road")], _COORDS)
    blob = build_geopackage(
        defects, segments, {"n_scored": 6, "n_excluded": 8, "network_pci": 85}
    )

    path = tmp_path / "scan.gpkg"
    path.write_bytes(blob)

    d = gpd.read_file(path, layer="defects")
    s = gpd.read_file(path, layer="segments")
    m = gpd.read_file(path, layer="metadata")

    assert len(d) == 6
    assert d.crs.to_epsg() == 4326
    assert set(d.geom_type) == {"Point"}
    assert len(s) == 1
    assert s.crs.to_epsg() == 4326
    assert set(s.geom_type) == {"LineString"}
    assert m.iloc[0]["n_scored"] == 6
    assert m.iloc[0]["n_excluded"] == 8


def test_geopackage_without_segments_still_writes_the_defect_layer(tmp_path):
    """No street data and no route is the fail-open case, not an error."""
    gpd = pytest.importorskip("geopandas")

    blob = build_geopackage(
        defect_features([_defect("f00000.jpg")]), [], {"n_scored": 1, "n_excluded": 0}
    )
    path = tmp_path / "scan.gpkg"
    path.write_bytes(blob)

    assert len(gpd.read_file(path, layer="defects")) == 1


def test_geopackage_metadata_is_exactly_one_row(tmp_path):
    """One scan, one metadata row -- however many spatial layers came with it."""
    gpd = pytest.importorskip("geopandas")

    blob = build_geopackage(
        defect_features([_defect(f) for f in list(_COORDS)[:3]]),
        segment_features([_segment(0.0, 50.0)], _COORDS),
        {"n_scored": 3, "n_excluded": 8},
    )
    path = tmp_path / "scan.gpkg"
    path.write_bytes(blob)

    assert len(gpd.read_file(path, layer="metadata")) == 1


def test_geopackage_drops_metadata_fields_with_no_value(tmp_path):
    """A None column would land the whole table in object dtype."""
    gpd = pytest.importorskip("geopandas")

    blob = build_geopackage(
        defect_features([_defect("f00000.jpg")]),
        [],
        {"n_scored": 1, "route_len_m": None},
    )
    path = tmp_path / "scan.gpkg"
    path.write_bytes(blob)

    meta = gpd.read_file(path, layer="metadata")
    assert "route_len_m" not in meta.columns
    assert meta.iloc[0]["n_scored"] == 1


# --------------------------------------------------------------------------
# The Street PCI table the PDF grows when street data is available
# --------------------------------------------------------------------------


def _street_row(name, pci, **over):
    row = {
        "name": name,
        "start_m": 0.0,
        "end_m": 500.0,
        "length_m": 500.0,
        "pci": pci,
        "pci_exact": float(pci),
        "rating": "Good" if pci >= 85 else "Fair",
        "color": "#00C853",
        "n_defects": 4,
    }
    row.update(over)
    return row


def test_report_grows_a_street_table_only_when_streets_were_matched():
    from src.reporting.generator import generate_report_html

    segments = [
        {
            "index": 0,
            "start_m": 0.0,
            "end_m": 100.0,
            "length_m": 100.0,
            "pci": 90,
            "pci_exact": 90.0,
            "rating": "Good",
            "color": "#00C853",
            "n_defects": 1,
            "method": "density",
        }
    ]

    without = generate_report_html([], None, {}, segments=segments)
    with_streets = generate_report_html(
        [],
        None,
        {},
        segments=segments,
        street_segments=[_street_row("Neilson Road", 90)],
    )

    assert "Street PCI" not in without
    assert "Street PCI" in with_streets
    assert "Neilson Road" in with_streets


def test_street_table_leads_with_the_worst_street():
    """A maintenance budget is spent from the bottom of the list up."""
    from src.reporting.generator import generate_report_html

    html = generate_report_html(
        [],
        None,
        {},
        segments=[
            {
                "index": 0,
                "start_m": 0.0,
                "end_m": 100.0,
                "length_m": 100.0,
                "pci": 90,
                "rating": "Good",
                "color": "#00C853",
                "n_defects": 0,
                "method": "density",
            }
        ],
        street_segments=[
            _street_row("Neilson Road", 90),
            _street_row("Leslie Street", 69),
        ],
    )

    assert html.index("Leslie Street") < html.index("Neilson Road")


def test_street_names_are_escaped_before_they_reach_the_pdf():
    """Street names come from OpenStreetMap, which anyone can edit."""
    from src.reporting.generator import generate_report_html

    html = generate_report_html(
        [],
        None,
        {},
        segments=[
            {
                "index": 0,
                "start_m": 0.0,
                "end_m": 100.0,
                "length_m": 100.0,
                "pci": 90,
                "rating": "Good",
                "color": "#00C853",
                "n_defects": 0,
                "method": "density",
            }
        ],
        street_segments=[_street_row("<script>alert(1)</script>", 40)],
    )

    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html
