"""The work-order CSV: one row per street per urgency, with its MMS clock.

B-Phase 7 gate G4. Everything else this app exports describes defects. This
describes jobs -- the thing a road supervisor dispatches from -- so the rows are
grouped the way work is assigned rather than the way detections happen.

The row count is asserted against the distinct (street, priority) pairs derived
independently from the bundled demo scan, so a grouping bug shows up as a count
that no longer matches rather than as a plausible-looking table.
"""

import csv
import io
import json
from pathlib import Path

import pytest

from src.detection.taxonomy import SAFETY_PRIORITIES
from src.mapping.streets import street_by_frame
from src.reporting import mms
from src.reporting.counts import defect_counts
from src.reporting.gis_export import (
    NO_STREET,
    WORK_ORDER_FIELDS,
    build_work_order_csv,
    defect_features,
    work_orders,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_RESULTS = REPO_ROOT / "data" / "demo" / "demo_scan" / "results.json"


def _feature(street, priority, **overrides):
    props = {
        "class_name": "Pothole",
        "safety_priority": priority,
        "severity": "high",
        "severity_score": 0.9,
        "street": street,
        "best_frame": "f00001.jpg",
        "recommended_action": "Emergency repair or barricade required",
    }
    props.update(overrides)
    return {"type": "Feature", "geometry": None, "properties": props}


@pytest.fixture(scope="module")
def demo_features():
    if not DEMO_RESULTS.exists():
        pytest.skip("bundled demo scan not available")

    payload = json.loads(DEMO_RESULTS.read_text(encoding="utf-8"))
    counted = defect_counts(payload["defects"]).counted
    # No street graph in a unit test, so every located defect lands in the
    # unmatched bucket. The grouping rule is what is under test, not osmnx.
    return defect_features(counted, street_by_frame([]))


def test_one_row_per_street_and_priority(demo_features):
    """G4: the row count is the number of distinct pairs, derived separately."""
    expected = {
        (f["properties"].get("street") or NO_STREET, f["properties"]["safety_priority"])
        for f in demo_features
    }

    rows = work_orders(demo_features)

    assert len(rows) == len(expected)
    assert {(r["street"], r["safety_priority"]) for r in rows} == expected


def test_every_located_defect_lands_in_exactly_one_row(demo_features):
    rows = work_orders(demo_features)

    assert sum(r["n_defects"] for r in rows) == len(demo_features)


def test_the_csv_opens_and_keeps_its_columns(demo_features):
    blob = build_work_order_csv(demo_features)

    reader = csv.DictReader(io.StringIO(blob.decode("utf-8")))
    rows = list(reader)

    assert reader.fieldnames == list(WORK_ORDER_FIELDS)
    assert len(rows) == len(work_orders(demo_features))
    assert all(r["n_defects"].isdigit() for r in rows)


def test_rows_are_ordered_worst_first():
    features = [
        _feature("Elm St", "routine"),
        _feature("Oak Ave", "critical"),
        _feature("Pine Rd", "urgent"),
    ]

    order = [r["safety_priority"] for r in work_orders(features)]

    assert order == ["critical", "urgent", "routine"]


def test_a_row_reports_its_worst_severity_and_frame_range():
    features = [
        _feature(
            "Elm St",
            "urgent",
            severity="low",
            severity_score=0.2,
            best_frame="f00009.jpg",
        ),
        _feature(
            "Elm St",
            "urgent",
            severity="high",
            severity_score=0.8,
            best_frame="f00002.jpg",
        ),
        _feature(
            "Elm St",
            "urgent",
            severity="medium",
            severity_score=0.5,
            best_frame="f00005.jpg",
        ),
    ]

    (row,) = work_orders(features)

    assert row["n_defects"] == 3
    assert row["worst_severity"] == "high"
    assert (row["first_frame"], row["last_frame"]) == ("f00002.jpg", "f00009.jpg")


def test_the_mms_clock_on_a_row_is_the_strictest_one_present():
    """A crew reads one deadline; a mixed row is bound by the shorter clock."""
    features = [
        _feature("Elm St", "urgent", class_name="Transverse_Crack"),
        _feature("Elm St", "urgent", class_name="Pothole"),
    ]

    (row,) = work_orders(features)

    assert row["mms_provision"] == "s. 6, Table 1 (Potholes)"
    assert row["mms_repair_days_by_class"] == mms.days_by_class_compact(
        mms.POTHOLES_PAVED
    )


def test_a_row_says_how_many_of_its_defects_the_regulation_skips():
    features = [
        _feature("Elm St", "monitor", class_name="Pothole"),
        _feature("Elm St", "monitor", class_name="Alligator_Crack"),
    ]

    (row,) = work_orders(features)

    assert "1 of 2" in row["mms_note"]
    assert "O. Reg. 239/02" in row["mms_note"]


def test_a_row_with_no_covered_defect_carries_no_timeline_at_all():
    features = [_feature("Elm St", "monitor", class_name="Alligator_Crack")]

    (row,) = work_orders(features)

    assert row["mms_provision"] == ""
    assert row["mms_repair_days_by_class"] == ""
    assert row["mms_note"].startswith("1 of 1")


def test_unmatched_frames_are_labelled_not_invented():
    features = [_feature(None, "urgent")]

    (row,) = work_orders(features)

    assert row["street"] == NO_STREET


# --- The gate, on the real street cut ---------------------------------------
#
# Everything above groups against `street_by_frame([])`, so every row is the
# unmatched bucket and only the grouping rule is exercised. These two run the
# actual street match off the committed OSM graph cache (`data/osm_cache/`,
# no network), which is the cut a municipality would receive.


@pytest.fixture(scope="module")
def street_matched_features():
    payload_path = DEMO_RESULTS
    if not payload_path.exists():
        pytest.skip("bundled demo scan not available")

    from src.mapping.streets import segments_by_street
    from src.video import jobs

    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    _results, coords = jobs.rehydrate(payload)
    counted = defect_counts(payload["defects"]).counted
    segments = segments_by_street(
        {"defects": counted, "coords": coords}, allow_network=False
    )
    if not segments:
        # osmnx absent or the graph cache missing: street matching fails open by
        # design, and an unmatched run says nothing about the grouping.
        pytest.skip("street matching unavailable offline")

    from src.mapping.streets import street_by_frame as _by_frame

    return defect_features(counted, _by_frame(segments))


def test_the_demo_scan_yields_twenty_work_orders(street_matched_features):
    """G4 on the real cut: 20 rows, one per (street, priority) actually present.

    Pinned rather than merely self-consistent. A regression in street matching
    or in the grouping key moves this number, and a silent move is exactly what
    would let a city receive a work-order sheet that no longer matches the map
    it came with.
    """
    rows = work_orders(street_matched_features)

    expected_pairs = {
        (f["properties"].get("street") or NO_STREET, f["properties"]["safety_priority"])
        for f in street_matched_features
    }

    assert len(rows) == 20
    assert len(rows) == len(expected_pairs)


def test_the_work_orders_account_for_every_scored_defect(street_matched_features):
    """377 scored defects in, 377 across the rows -- none dropped, none double-counted.

    377 is canonical: 385 found, 8 flagged utility covers excluded.
    """
    rows = work_orders(street_matched_features)

    assert sum(r["n_defects"] for r in rows) == 377


def test_the_real_csv_opens_with_every_row(street_matched_features):
    blob = build_work_order_csv(street_matched_features)

    rows = list(csv.DictReader(io.StringIO(blob.decode("utf-8"))))

    assert len(rows) == 20
    assert sum(int(r["n_defects"]) for r in rows) == 377
    # Critical first: the sheet is read top-down by someone deciding what goes
    # out this morning.
    assert rows[0]["safety_priority"] == "critical"


def test_priority_and_action_cannot_disagree_after_dedup():
    """A merged defect's action follows the priority printed beside it.

    `merge_sightings` takes the worst priority across a defect's sightings but
    used to keep the highest-confidence sighting's `recommended_action`. On the
    demo scan that put the one CRITICAL defect next to "Include in next
    maintenance cycle; monitor for progression" -- and the work-order sheet puts
    that pair in row one, where it reads as the day's first job.
    """
    from src.video.dedup import dedup_detections

    def record(frame, priority, action, confidence):
        return {
            "file": frame,
            "lat": 43.0,
            "lon": -79.0,
            "detections": [
                {
                    "class_name": "Transverse_Crack",
                    "confidence": confidence,
                    "confidence_raw": confidence,
                    "bbox": [0.0, 0.0, 10.0, 10.0],
                    "severity": "high",
                    "severity_score": 0.5,
                    "safety_priority": priority,
                    "recommended_action": action,
                    "original_safety_priority": priority,
                    "original_recommended_action": action,
                }
            ],
        }

    # Same spot, so the two sightings merge. The MONITOR one is the confident
    # one, so it wins `best_det`.
    defects = dedup_detections(
        [
            record("f00001.jpg", "monitor", "Include in next maintenance cycle", 0.9),
            record("f00002.jpg", "critical", "Emergency repair", 0.4),
        ]
    )

    (defect,) = defects
    assert defect["safety_priority"] == "critical"
    assert defect["recommended_action"] == "Emergency repair"
    assert defect["original_safety_priority"] == "critical"


def test_no_recommended_action_states_a_timeline():
    """Actions rank work; O. Reg. 239/02 dates it. Actions must not do both.

    "field-verify within 48 h" was one of these and survived job (a), which
    only audited SAFETY_PRIORITIES.
    """
    import re

    from src.detection.model import classify_safety_priority

    actions = {
        classify_safety_priority(cls, sev, score, 0.05, cluster)[1]
        for cls in ("Pothole", "D40", "Alligator_Crack", "Transverse_Crack", "crack")
        for sev in ("high", "medium", "low")
        for score in (0.2, 0.9)
        for cluster in (False, True)
    }

    for action in actions:
        assert not re.search(
            r"\b\d+\s*(h|hr|hrs|hours?|days?|weeks?|months?|years?)\b", action
        ), f"action states its own timeline: {action!r}"


def test_no_shipped_defect_carries_another_priority_s_action():
    """The bundled scan's priority and action columns agree on every defect.

    They did not before B-Phase 7. `dedup_detections` took the worst priority
    across a defect's sightings while keeping the highest-confidence sighting's
    action, so 25 of the 385 came out mismatched -- 20 promoted routine ->
    monitor, three routine -> urgent, one monitor -> urgent, and one monitor ->
    critical. That last one is the scan's only CRITICAL defect and therefore row
    one of the work-order sheet, where it read "Include in next maintenance
    cycle; monitor for progression".

    The dedup bug is fixed at source. The shipped fixture was written by the old
    code and cannot be re-derived -- only the deduped `results.json` is in the
    repo, not the per-frame `detections.jsonl` those defects were merged from --
    so the 25 were repaired the same way `apply_priority_overrides` repairs a
    priority it changes: the action comes from the priority's own bucket. No
    defect changed urgency, and nothing was invented to fill the gap.
    """
    if not DEMO_RESULTS.exists():
        pytest.skip("bundled demo scan not available")

    payload = json.loads(DEMO_RESULTS.read_text(encoding="utf-8"))
    bucket_actions = {p["action"] for p in SAFETY_PRIORITIES.values()}

    mismatched = [
        d
        for d in payload["defects"]
        if d.get("safety_priority") != d.get("original_safety_priority")
    ]
    assert not mismatched, f"{len(mismatched)} defect(s) split priority from action"

    # And the repaired rows really do carry their bucket's action.
    repaired = [
        d for d in payload["defects"] if d.get("recommended_action") in bucket_actions
    ]
    assert len(repaired) == 25
