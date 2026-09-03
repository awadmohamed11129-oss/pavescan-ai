"""Every repair timeline the report prints must come from O. Reg. 239/02.

B-Phase 7 gate G1. Until this phase the report carried timelines nobody
legislated -- "Immediate — within 24-48 hours", "Short-term — within 1-2 weeks",
"Planned — within 1-3 months" -- attached to PaveScan's own priority buckets. A
municipal engineer reading that would be reading a number we made up.

These tests hold three lines at once:

1. The invented strings are gone and cannot come back.
2. Every timeline that *is* printed carries its section number.
3. The regulation's silences stay silences: a defect class it sets no standard
   for prints "no standard", never a borrowed one, and no highway class is
   assumed anywhere.

Source read 2026-09-03 from `ontario.ca/laws/regulation/020239` (consolidation
period beginning May 3, 2018; last amendment O. Reg. 366/18).
"""

import json
from pathlib import Path

import pytest

from src.detection.taxonomy import SAFETY_PRIORITIES
from src.reporting import mms
from src.reporting.counts import defect_counts
from src.reporting.generator import generate_report_html
from src.reporting.segments import network_pci, segment_pci
from src.video import jobs

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_RESULTS = REPO_ROOT / "data" / "demo" / "demo_scan" / "results.json"

# Transcribed by hand from the regulation, independently of src/reporting/mms.py,
# so that a typo in the module is a failing test rather than a matching pair.
LEGISLATED = {
    "s. 6, Table 1": {1: 4, 2: 4, 3: 7, 4: 14, 5: 30},  # potholes, paved roadway
    "s. 8, Table": {1: 30, 2: 30, 3: 60, 4: 180, 5: 180},  # cracks
    "s. 16, Table": {1: 2, 2: 2, 3: 7, 4: 21, 5: 21},  # surface discontinuities
    "s. 7, Table": {1: 4, 2: 4, 3: 7, 4: 14, 5: 30},  # shoulder drop-offs
}


@pytest.fixture(scope="module")
def demo_report_html():
    if not DEMO_RESULTS.exists():
        pytest.skip("bundled demo scan not available")

    payload = json.loads(DEMO_RESULTS.read_text(encoding="utf-8"))
    detection_results, coords = jobs.rehydrate(payload)
    counted = defect_counts(payload["defects"]).counted
    segments = segment_pci(counted, coords)
    return generate_report_html(
        detection_results,
        [],
        {
            "project_name": "Pavement Inspection",
            "inspector_name": "Not specified",
            "notes": "",
            "inspector_has_overrides": False,
            "manholes_excluded": 8,
        },
        detections_override=counted,
        pci_override=network_pci(segments),
        segments=segments,
        street_segments=[],
        route_len_m=sum(float(s["length_m"]) for s in segments),
    )


def test_the_module_matches_the_regulation():
    """Each table's days, checked against a hand transcription of the source."""
    for standard in (
        mms.POTHOLES_PAVED,
        mms.CRACKS_PAVED,
        mms.SURFACE_DISCONTINUITIES,
        mms.SHOULDER_DROP_OFFS,
    ):
        assert standard.days_by_class == LEGISLATED[standard.section], (
            f"{standard.heading} ({standard.section}) disagrees with the regulation"
        )


def test_safety_priorities_carry_no_timeline():
    """The invented per-bucket deadlines are gone, and stay gone.

    MMS keys its clock on the defect type and the highway class, neither of
    which is what a priority bucket is, so there is no honest way to put a
    duration back on this dict.
    """
    for key, meta in SAFETY_PRIORITIES.items():
        assert "timeline" not in meta, f"{key} grew a timeline back"


def test_pothole_timeline_is_conditional_on_a_measurement():
    """A dashcam cannot establish 8 cm of depth, so the sentence must not claim it."""
    sentence = mms.timeline_sentence("Pothole")

    assert "s. 6, Table 1" in sentence
    assert sentence.startswith("If a field measurement confirms")
    assert "Class 1: 4 days" in sentence and "Class 5: 30 days" in sentence


def test_alligator_cracking_gets_no_borrowed_timeline():
    """s. 8 governs an individual crack over 5 cm; fatigue cracking is not one."""
    assert mms.lookup("Alligator_Crack") is None
    assert mms.lookup("D20") is None

    sentence = mms.timeline_sentence("Alligator_Crack")
    assert sentence == mms.NO_STANDARD_NOTE
    assert "No repair timeline" in sentence


def test_no_highway_class_is_ever_assumed():
    """Every class appears; none is singled out as the one that applies here."""
    text = mms.days_by_class_text(mms.POTHOLES_PAVED)

    assert [f"Class {n}" in text for n in (1, 2, 3, 4, 5)] == [True] * 5
    assert "rather than assuming one" in mms.CLASSIFICATION_NOTE
    assert "cannot establish" in mms.footnote()


def test_the_demo_report_cites_a_section_for_every_timeline(demo_report_html):
    """G1: no timeline reaches the PDF without its section number."""
    html = demo_report_html

    assert "O. Reg. 239/02" in html
    assert "s. 6, Table 1" in html, "pothole timelines are printed without a citation"
    assert "s. 8, Table" in html, "crack timelines are printed without a citation"

    # Every "N days" in the document must sit in the MMS table, i.e. the
    # document must not contain a day-count the regulation did not supply.
    legislated_days = {
        f"{d} days" for table in LEGISLATED.values() for d in table.values()
    }
    import re

    printed = set(re.findall(r"\b\d+ days\b", html))
    assert printed <= legislated_days, (
        f"the report prints day counts no MMS table supplies: {printed - legislated_days}"
    )


def test_the_demo_report_states_what_the_regulation_does_not_cover(demo_report_html):
    """The silences are printed, so a clean row cannot read as a clean bill."""
    html = demo_report_html

    assert "No standard" in html or "sets no repair timeline" in html
    assert "Roadway surface discontinuities" in html
    assert "Shoulder drop-offs" in html


def test_the_demo_report_no_longer_prints_the_invented_timelines(demo_report_html):
    """The three strings this phase deleted, pinned so a revert is a test failure."""
    for invented in ("24-48 hours", "1-2 weeks", "1-3 months"):
        assert invented not in demo_report_html, f"{invented!r} is back in the report"
