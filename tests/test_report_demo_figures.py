"""The bundled drive's report must keep saying 83 Satisfactory over 3,571 m.

Round 8 rebuilt every page around one visual and moved the numbers off the
screens and into this document. That makes the report the only place several of
the canonical figures are still stated, so a redesign that quietly changed one
of them would take the project's headline numbers with it.

The figures and where they come from:

  PCI 83          `network_pci(segment_pci(counted, coords))`, where `counted`
                  has the 8 flagged utility covers already removed. Scoring the
                  raw 361 defects instead answers 82 -- the same
                  drive, one filter apart, and a different headline.
  3,571 m         the length the scored segments tile. NOT the manifest's
                  3,489 m odometer, which is the better estimate of metres
                  driven but is not the sum of the parts this report prints.
  38 segments     at the 100 m default.

This is gate G3 of `goals/active/2026-09-02-round8-app-visual-first-LEDGER.md`.
"""

import json
from pathlib import Path

import pytest

from src.reporting.counts import defect_counts
from src.reporting.generator import generate_report_html
from src.reporting.segments import network_pci, segment_pci
from src.video import jobs

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_RESULTS = REPO_ROOT / "data" / "demo" / "demo_scan" / "results.json"


@pytest.fixture(scope="module")
def demo():
    if not DEMO_RESULTS.exists():
        pytest.skip("bundled demo scan not available")

    payload = json.loads(DEMO_RESULTS.read_text(encoding="utf-8"))
    detection_results, coords = jobs.rehydrate(payload)
    counted = defect_counts(payload["defects"]).counted
    segments = segment_pci(counted, coords)
    score, rating, colour = network_pci(segments)
    return {
        "detection_results": detection_results,
        "coords": coords,
        "counted": counted,
        "segments": segments,
        "pci": (score, rating, colour),
        "route_len_m": sum(float(s["length_m"]) for s in segments),
    }


def test_the_demo_scores_83_over_3571_metres(demo):
    """Pins the inputs before the document is even rendered."""
    score, rating, _colour = demo["pci"]

    assert (score, rating) == (83, "Satisfactory")
    assert round(demo["route_len_m"]) == 3571
    assert len(demo["segments"]) == 38


def test_covers_left_in_would_change_the_headline(demo):
    """Why the exclusion is load-bearing, asserted rather than asserted-in-prose."""
    payload = json.loads(DEMO_RESULTS.read_text(encoding="utf-8"))
    unfiltered = segment_pci(payload["defects"], demo["coords"])
    score, rating, _ = network_pci(unfiltered)

    assert (score, rating) == (82, "Satisfactory")


def test_the_rendered_report_states_both_figures(demo):
    html = generate_report_html(
        demo["detection_results"],
        [],
        {
            "project_name": "Pavement Inspection",
            "inspector_name": "Not specified",
            "notes": "",
            "inspector_has_overrides": False,
            "manholes_excluded": 8,
        },
        detections_override=demo["counted"],
        pci_override=demo["pci"],
        segments=demo["segments"],
        street_segments=[],
        route_len_m=demo["route_len_m"],
    )

    # Anchored to their labels: a bare "83" would match a confidence, a pixel
    # area or a segment id somewhere in a 138 KB document.
    assert ">83<" in html or "83</" in html, "the PCI value is not in the report"
    assert "Satisfactory" in html
    assert "3,571" in html, "the scored route length is not in the report"
    assert "3,489" not in html, "the odometer must never be printed as the length"


def test_the_report_paints_its_own_page(demo):
    """The Report screen renders this HTML in an iframe over a dark theme.

    A document that only reads correctly against a white host page is the bug:
    with no background on `body`, the app's #1A1917 ground showed through and
    every #333333 heading, table row and caption on the Report page's own hero
    was all but unreadable. On paper the same CSS is a no-op.
    """
    html = generate_report_html(
        demo["detection_results"],
        [],
        {
            "project_name": "Pavement Inspection",
            "inspector_name": "Not specified",
            "notes": "",
            "inspector_has_overrides": False,
            "manholes_excluded": 8,
        },
        detections_override=demo["counted"],
        pci_override=demo["pci"],
        segments=demo["segments"],
        street_segments=[],
        route_len_m=demo["route_len_m"],
    )
    body = html.split("body {", 1)[1].split("}", 1)[0]

    assert "background-color: #FFFFFF" in body, "the report does not paint a page"
    assert "color: #333333" in body
