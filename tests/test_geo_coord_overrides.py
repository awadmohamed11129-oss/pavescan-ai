"""Tests for assign_coordinates_to_results coord_overrides (video-scan Map/Report path)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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

    geo_results, is_demo = assign_coordinates_to_results(
        detection_results, [], coord_overrides=overrides
    )

    assert is_demo is False
    assert (geo_results[0]["lat"], geo_results[0]["lon"]) == (43.8058, -79.2182)
    assert (geo_results[1]["lat"], geo_results[1]["lon"]) == (43.8059, -79.2183)


def test_without_overrides_demo_mode_unchanged():
    detection_results = _results(["a.jpg", "b.jpg"])

    geo_results, is_demo = assign_coordinates_to_results(detection_results, [])

    assert is_demo is True
    assert all(r["lat"] is not None and r["lon"] is not None for r in geo_results)


def test_override_miss_behaves_like_exif_miss():
    # Mixed case mirrors the existing EXIF behavior: any real hit disables demo
    # mode and misses keep lat/lon None.
    detection_results = _results(["hit.jpg", "miss.jpg"])
    overrides = {"hit.jpg": (43.0, -79.0)}

    geo_results, is_demo = assign_coordinates_to_results(
        detection_results, [], coord_overrides=overrides
    )

    assert is_demo is False
    assert (geo_results[0]["lat"], geo_results[0]["lon"]) == (43.0, -79.0)
    assert geo_results[1]["lat"] is None and geo_results[1]["lon"] is None
