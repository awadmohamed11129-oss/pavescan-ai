"""Tests for generate_report_html detections_override (deduped video-scan defects)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.reporting.generator import generate_report_html

_DET = {
    "class_name": "Pothole",
    "confidence": 0.9,
    "bbox": [10.0, 20.0, 110.0, 90.0],
    "area_pixels": 700,
    "severity": "high",
    "safety_priority": "critical",
}

_PROJECT_INFO = {"project_name": "T", "inspector_name": "I", "notes": ""}


def _frame_results():
    # One pothole sighted in three consecutive frames = 3 raw detections.
    return [
        {"filename": f"frame_{i}.jpg", "result": {"detections": [dict(_DET)]}}
        for i in range(3)
    ]


def test_without_override_one_row_per_raw_detection():
    html = generate_report_html(_frame_results(), None, _PROJECT_INFO)
    assert html.count("<tr><td>") == 3


def test_override_feeds_summary_and_inventory():
    defect = {
        **_DET,
        "lat": 43.8058,
        "lon": -79.2182,
        "n_sightings": 3,
        "best_frame": "frame_1.jpg",
    }
    html = generate_report_html(
        _frame_results(), None, _PROJECT_INFO, detections_override=[defect]
    )
    assert html.count("<tr><td>") == 1
    assert "frame_1.jpg" in html
    assert "43.805800" in html
