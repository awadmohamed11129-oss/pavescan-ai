"""A photo with no GPS produces no position and no condition index.

B-Phase 7 gate G3. Two inventions used to meet on this path and reinforce each
other:

* `geo.generate_demo_coordinates` walked a synthetic route across the
  University of Toronto campus whenever no image carried EXIF GPS, and
  `build_marker_data` added an unseeded Gaussian jitter on top. A reader saw
  six-decimal coordinates in the PDF, a marker on a Toronto street, and a
  position that moved on every rerun -- for photos taken anywhere on earth.
* With no route to score, the report fell back to `compute_pci_score`, the
  network-wide deduct scorer, and printed its answer as the headline. That
  scorer is the source of the project's dead "PCI 68" figure, and asking it for
  a pavement condition index over a handful of images asks for a property of a
  survey that never happened.

Both are gone. This file is what stops either coming back.
"""

from src.mapping.geo import assign_coordinates_to_results, build_marker_data
from src.reporting.generator import generate_report_html

_PROJECT = {
    "project_name": "Photo upload",
    "inspector_name": "Not specified",
    "notes": "",
    "inspector_has_overrides": False,
}


def _photo_results(n=3):
    """Detection results shaped like the photo path: no lat/lon anywhere."""
    return [
        {
            "filename": f"IMG_{i:04d}.jpg",
            "result": {
                "detections": [
                    {
                        "class_name": "Pothole",
                        "confidence": 0.71,
                        "bbox": [10.0, 10.0, 60.0, 60.0],
                        "area_pixels": 2500,
                        "severity": "high",
                        "severity_score": 0.8,
                        "safety_priority": "critical",
                        "recommended_action": "Emergency repair or barricade required",
                        "width_pixels": 40.0,
                    }
                ],
                "inference_time_ms": 1.0,
            },
        }
        for i in range(n)
    ]


def test_no_gps_means_no_coordinate():
    results = _photo_results()

    geo_results, no_location = assign_coordinates_to_results(results, [])

    assert no_location is True
    assert [(g["lat"], g["lon"]) for g in geo_results] == [(None, None)] * 3


def test_no_gps_means_no_marker_position():
    """`build_marker_data` must carry the absence through, not paper over it."""
    geo_results, _ = assign_coordinates_to_results(_photo_results(), [])

    markers = build_marker_data(geo_results)

    assert markers, "the defects themselves must survive; only the position is absent"
    assert all(m["lat"] is None and m["lon"] is None for m in markers)


def test_a_known_position_is_not_jittered():
    """Two defects in one photo share that photo's position exactly.

    The offset that used to separate them was `random.gauss` with no seed, so
    the same defect landed somewhere new on every rerun and co-located pins
    read as separately located ones.
    """
    results = _photo_results(n=1)
    results[0]["result"]["detections"].append(
        dict(results[0]["result"]["detections"][0], class_name="Transverse_Crack")
    )
    overrides = {"IMG_0000.jpg": (43.6532, -79.3832)}

    geo_results, _ = assign_coordinates_to_results(
        results, [], coord_overrides=overrides
    )
    markers = build_marker_data(geo_results)

    assert len(markers) == 2
    assert {(m["lat"], m["lon"]) for m in markers} == {(43.6532, -79.3832)}


def test_the_photo_path_report_prints_no_legacy_pci():
    """G3: no PCI headline where there is no route."""
    results = _photo_results()
    geo_results, _ = assign_coordinates_to_results(results, [])

    html = generate_report_html(results, geo_results, _PROJECT)

    assert '<div class="pci-score">' not in html, "the legacy PCI headline is back"
    assert "Not scored" in html
    # The defects are still reported -- it is the index that is withheld.
    assert "Pothole" in html


def test_the_photo_path_report_prints_no_coordinates():
    results = _photo_results()
    geo_results, _ = assign_coordinates_to_results(results, [])

    html = generate_report_html(results, geo_results, _PROJECT)

    assert "43.6" not in html and "-79.3" not in html, (
        "a Toronto coordinate reached a report built from photos with no GPS"
    )
    # And the absence is stated, not left as a blank cell.
    assert "No location" in html
