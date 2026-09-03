"""The Route map has to colour the road with the same defects the report scores.

The round-8 redesign gave the Route page a condition polyline, and the page fed
it `segment_pci(scan_defects, ...)` -- the raw 385 defects, with the 8 flagged
utility covers still in. Every other surface scores `defect_counts(...).counted`
instead: the Overview headline, the PDF, and this page's OWN markers, whose
`visible_markers()` drops the covers so a red CRITICAL pin never lands on a
manhole. So one page coloured the road from 385 defects and pinned 377 of them.

That is not cosmetic. Measured on the bundled drive: 6 of the 38 segments carry
a different PCI, one of them flips Satisfactory -> Good, and the network score
the segments imply moves 84 -> 85. A different colour on a map whose entire
message is colour, and a table of PCI values that disagrees with the report's
for the same stretch of road.

`map_build.scored_segments()` is where the rule now lives, next to
`visible_markers()`, which applies the same one to the pins.
"""

import json
from pathlib import Path

import pytest

from app.map_build import scored_segments
from src.reporting.counts import defect_counts
from src.reporting.segments import network_pci, segment_pci
from src.video import jobs

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_RESULTS = REPO_ROOT / "data" / "demo" / "demo_scan" / "results.json"


@pytest.fixture(scope="module")
def demo():
    if not DEMO_RESULTS.exists():
        pytest.skip("bundled demo scan not available")

    payload = json.loads(DEMO_RESULTS.read_text(encoding="utf-8"))
    _detection_results, coords = jobs.rehydrate(payload)
    return payload["defects"], coords


def test_the_map_scores_the_drive_the_way_the_report_does(demo):
    """85 Good off the polyline's own segments, not 84 Satisfactory."""
    defects, coords = demo

    segments = scored_segments(defects, coords)
    score, rating, _colour = network_pci(segments)

    assert len(segments) == 38
    assert (score, rating) == (85, "Good")


def test_the_cover_filter_is_load_bearing_not_decoration(demo):
    """Pin what leaving the covers in actually costs, so nobody "simplifies" it.

    If this test ever starts failing because the two agree, the cover judge has
    stopped flagging anything on this drive and that is the real news.
    """
    defects, coords = demo

    filtered = scored_segments(defects, coords)
    unfiltered = segment_pci(defects, coords)

    assert defect_counts(defects).manholes_excluded == 8
    assert network_pci(unfiltered)[:2] == (84, "Satisfactory")
    assert network_pci(filtered)[:2] == (85, "Good")

    moved = [
        (a.get("pci"), b.get("pci"))
        for a, b in zip(unfiltered, filtered, strict=True)
        if a.get("pci") != b.get("pci") or a.get("rating") != b.get("rating")
    ]
    assert len(moved) == 6

    reband = [
        (a.get("rating"), b.get("rating"))
        for a, b in zip(unfiltered, filtered, strict=True)
        if a.get("rating") != b.get("rating")
    ]
    assert reband == [("Satisfactory", "Good")]


def test_no_scan_means_no_segments_rather_than_a_crash():
    """The page calls this before it knows a drive is loaded."""
    assert scored_segments([], {}) == []
    assert scored_segments([{"best_frame": "f1.jpg"}], {}) == []
    assert scored_segments([], {"f1.jpg": (43.7, -79.3)}) == []
