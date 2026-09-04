"""Tests for assign_coordinates_to_results coord_overrides (video-scan Map/Report path).

The second element of the returned tuple was `is_demo` until B-Phase 7 and
is now `no_location`: same boolean, and the substitution it used to trigger
is gone.
"""

from src.mapping.geo import assign_coordinates_to_results


def _results(filenames):
    return [
        {"filename": f, "result": {"detections": [], "inference_time_ms": 1.0}}
        for f in filenames
    ]


def test_overrides_supply_real_coords_no_demo():
    detection_results = _results(["frame_000001.jpg", "frame_000002.jpg"])
    overrides = {
        "frame_000001.jpg": (43.8058, -79.2182),
        "frame_000002.jpg": (43.8059, -79.2183),
    }

    geo_results, no_location = assign_coordinates_to_results(
        detection_results, [], coord_overrides=overrides
    )

    assert no_location is False
    assert (geo_results[0]["lat"], geo_results[0]["lon"]) == (43.8058, -79.2182)
    assert (geo_results[1]["lat"], geo_results[1]["lon"]) == (43.8059, -79.2183)


def test_without_any_gps_nothing_gets_a_position():
    """Rewritten in B-Phase 7. It used to pin the opposite behaviour.

    With no EXIF and no overrides this function used to substitute
    `generate_demo_coordinates` -- a synthetic path across the University of
    Toronto campus -- so that every photo came out with a lat/lon. Those
    coordinates reached the PDF's Latitude and Longitude columns to six decimal
    places with nothing marking them as fictional. There is no fallback now.
    """
    detection_results = _results(["a.jpg", "b.jpg"])

    geo_results, no_location = assign_coordinates_to_results(detection_results, [])

    assert no_location is True
    assert all(r["lat"] is None and r["lon"] is None for r in geo_results)


def test_override_miss_behaves_like_exif_miss():
    # Mixed case mirrors the existing EXIF behavior: any real hit disables demo
    # mode and misses keep lat/lon None.
    detection_results = _results(["hit.jpg", "miss.jpg"])
    overrides = {"hit.jpg": (43.0, -79.0)}

    geo_results, no_location = assign_coordinates_to_results(
        detection_results, [], coord_overrides=overrides
    )

    assert no_location is False
    assert (geo_results[0]["lat"], geo_results[0]["lon"]) == (43.0, -79.0)
    assert geo_results[1]["lat"] is None and geo_results[1]["lon"] is None
