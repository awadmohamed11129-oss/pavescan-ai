"""Lane A — potholes stop claiming certainty the detector does not have.

Rule 1 of ``classify_safety_priority`` used to send every Pothole-class
detection to CRITICAL with no confidence, severity or sanity gate. On the
bundled demo scan that produced 19 CRITICALs, 18 of them potholes, and T6
opened all 18 crops: transverse cracks and sealed seams, not potholes. T7 then
measured the only two genuine potholes available (confidence 0.220 and 0.248)
and found them sitting *inside* the false-positive distribution, so no
confidence or aspect-ratio gate can separate them.

The rule therefore does not try to. It splits the claim instead: confirmed
potholes stay CRITICAL, unconfirmed ones are URGENT and say they need field
verification. Only Lane B's trained judge can set ``pothole_confirmed``.

Every test in the first four groups fails on c6b11e5.
"""

import json
from pathlib import Path

from src.detection.model import classify_safety_priority

FIXTURES = Path(__file__).parent / "fixtures"

CONFIRMED_ACTION = "Emergency repair: pothole poses immediate danger to all road users"
# B-Phase 7 took the "within 48 h" out of this string. The 48 hours were
# ours, not the regulation's: O. Reg. 239/02 starts its clock when the
# municipality becomes aware of a defect that has been *measured* past a
# threshold, and this detector measures pixels. The action ranks the work;
# the report's MMS table dates it.
SUSPECTED_ACTION = (
    "Suspected pothole — field-verify before scheduling; "
    "detector confidence is low for this class, and the "
    "O. Reg. 239/02 clock needs a measurement this scan cannot make"
)


def _classify(
    class_name,
    severity="medium",
    *,
    confirmed=False,
    cover=False,
    cluster_risk=False,
):
    return classify_safety_priority(
        class_name,
        severity,
        0.5,
        0.01,
        cluster_risk,
        pothole_confirmed=confirmed,
        manhole_suspect=cover,
    )


# --- the suspected/confirmed split -----------------------------------------


def test_an_unconfirmed_pothole_is_urgent_and_says_it_needs_verifying():
    """The 18 demo false positives land here. Nothing sets pothole_confirmed yet."""
    assert _classify("Pothole") == ("urgent", SUSPECTED_ACTION)


def test_a_confirmed_pothole_is_critical_with_the_original_wording():
    """Lane B's judge is the only thing that may promote a pothole to CRITICAL."""
    assert _classify("Pothole", confirmed=True) == ("critical", CONFIRMED_ACTION)


def test_confirmation_must_be_exactly_true_not_merely_truthy():
    """A score of 0.9 is not a confirmation; only the judge's boolean is."""
    priority, _ = classify_safety_priority(
        "Pothole", "medium", 0.5, 0.01, False, pothole_confirmed=0.9
    )
    assert priority == "urgent"


def test_both_class_spellings_behave_identically():
    """D40 is the RDD2022 code, Pothole the segmentation name. Same defect."""
    assert _classify("D40") == _classify("Pothole")
    assert _classify("D40", confirmed=True) == _classify("Pothole", confirmed=True)


def test_severity_does_not_change_the_suspected_verdict():
    """The split is about identity, not size — a low-confidence seam can be big."""
    for severity in ("low", "medium", "high"):
        assert _classify("Pothole", severity) == ("urgent", SUSPECTED_ACTION)


# --- covers ----------------------------------------------------------------


def test_a_cover_flagged_pothole_falls_through_to_the_normal_ladder():
    """Five demo potholes are also manhole_suspect and were still CRITICAL.

    The app's own trained cover judge had already decided these are
    infrastructure, and the priority rule overrode that judgement. Now the
    pothole rule declines them and they are graded on severity like anything
    else: Rule 5 (medium + structural) for the medium one, Rule 7 for the rest.
    """
    assert _classify("Pothole", "medium", cover=True) == (
        "urgent",
        "Schedule repair: the pavement structure is affected, not just the surface",
    )
    assert _classify("Pothole", "low", cover=True) == (
        "routine",
        "Log and monitor at next scheduled inspection",
    )


def test_a_cover_never_carries_a_pothole_claim():
    for severity in ("low", "medium", "high"):
        _, action = _classify("Pothole", severity, cover=True)
        assert "pothole" not in action.lower()


def test_a_cover_flag_beats_a_confirmation():
    """Two judges disagreeing must not resolve to 'emergency pothole'."""
    priority, action = _classify("Pothole", "low", confirmed=True, cover=True)
    assert priority == "routine"
    assert "pothole" not in action.lower()


# --- blast radius ----------------------------------------------------------


# B-Phase 7 reworded one non-pothole action, so the golden table's text no
# longer matches for the four medium-severity structural rows. The old wording
# was "Schedule repair: structural defect will deteriorate rapidly if
# untreated" -- a rate claim, of the same family as the ASTM "deterioration
# curves" that phase deleted, and one the app has no repeat observation to
# support. The priority those rows resolve to is unchanged, which is the
# behaviour the golden table exists to protect; only the sentence moved.
REWORDED_ACTIONS = {
    "Schedule repair: structural defect will deteriorate rapidly if untreated": (
        "Schedule repair: the pavement structure is affected, not just the surface"
    ),
}


def test_no_non_pothole_class_changed_behaviour():
    """Golden table captured on c6b11e5 across every class/severity/cluster combo.

    This is the proof that the change is confined to potholes, rather than a
    sentence claiming it is. Actions reworded since the table was captured are
    mapped through `REWORDED_ACTIONS` so that a wording change stays visible in
    one place instead of being absorbed by a regenerated fixture.
    """
    golden = json.loads(
        (FIXTURES / "priority_golden_c6b11e5.json").read_text(encoding="utf-8")
    )
    moved = []
    for key, (want_priority, want_action) in golden.items():
        class_name, severity, cluster = key.split("|")
        if class_name in ("D40", "Pothole"):
            continue
        want = (want_priority, REWORDED_ACTIONS.get(want_action, want_action))
        got = _classify(class_name, severity, cluster_risk=bool(int(cluster)))
        if got != want:
            moved.append((key, got, want))
    assert not moved, f"non-pothole behaviour moved: {moved}"


def test_no_non_pothole_priority_moved_at_all():
    """The stricter half of the guard: priorities are behaviour and did not move.

    `REWORDED_ACTIONS` can excuse a sentence. It must never be able to excuse a
    defect changing urgency, so that is asserted separately against the raw
    golden table.
    """
    golden = json.loads(
        (FIXTURES / "priority_golden_c6b11e5.json").read_text(encoding="utf-8")
    )
    moved = [
        key
        for key, (want_priority, _action) in golden.items()
        if key.split("|")[0] not in ("D40", "Pothole")
        and _classify(
            key.split("|")[0],
            key.split("|")[1],
            cluster_risk=bool(int(key.split("|")[2])),
        )[0]
        != want_priority
    ]
    assert not moved, f"non-pothole priorities moved: {moved}"


def test_the_pothole_rows_of_the_golden_table_are_the_only_ones_that_moved():
    """Guards the guard: if potholes did not move, this change did nothing."""
    golden = json.loads(
        (FIXTURES / "priority_golden_c6b11e5.json").read_text(encoding="utf-8")
    )
    pothole_keys = [k for k in golden if k.split("|")[0] in ("D40", "Pothole")]
    assert pothole_keys, "golden table lost its pothole rows"
    for key in pothole_keys:
        class_name, severity, cluster = key.split("|")
        assert golden[key] == ["critical", CONFIRMED_ACTION]
        assert _classify(class_name, severity, cluster_risk=bool(int(cluster))) == (
            "urgent",
            SUSPECTED_ACTION,
        )


def test_the_demo_scans_non_pothole_priorities_never_moved():
    """343 of the demo's 361 defects must survive the re-derivation untouched.

    The golden rows are the 2026-12-31 rescan exactly as the scanner wrote it.
    """
    golden = json.loads(
        (FIXTURES / "demo_priority_golden_rescan.json").read_text(encoding="utf-8")
    )
    current = json.loads(
        (Path(__file__).parent.parent / "data/demo/demo_scan/results.json").read_text(
            encoding="utf-8"
        )
    )["defects"]
    assert len(current) == len(golden) == 361

    moved = [
        (row["i"], row["class_name"], row["safety_priority"], now["safety_priority"])
        for row, now in zip(golden, current, strict=True)
        if row["class_name"] not in ("D40", "Pothole")
        and now["safety_priority"] != row["safety_priority"]
    ]
    assert not moved, f"non-pothole demo defects moved priority: {moved[:5]}"


def test_cluster_risk_cannot_change_a_pothole_verdict():
    """Why the demo re-derivation may pass cluster_risk=False safely.

    cluster_risk is per-frame density and is not stored per detection, so the
    rebuild cannot recover it. It provably cannot matter for a pothole: both
    spellings are in STRUCTURAL_FAILURE_TYPES, so a high-severity one returns
    at Rule 2 before Rule 3 - the only rule that reads cluster_risk - is ever
    reached.
    """
    for class_name in ("D40", "Pothole"):
        for severity in ("low", "medium", "high"):
            for cover in (False, True):
                for confirmed in (False, True):
                    off = classify_safety_priority(
                        class_name,
                        severity,
                        0.5,
                        0.01,
                        False,
                        pothole_confirmed=confirmed,
                        manhole_suspect=cover,
                    )
                    on = classify_safety_priority(
                        class_name,
                        severity,
                        0.5,
                        0.01,
                        True,
                        pothole_confirmed=confirmed,
                        manhole_suspect=cover,
                    )
                    assert off == on, (class_name, severity, cover, confirmed)


def test_the_pages_new_predicate_costs_no_ml_stack():
    """5_Scans.py now imports is_suspected_pothole to caption and sort.

    taxonomy.py is the cheap half of src/detection on purpose. If this helper
    ever moves to model.py, three pages silently start paying for cv2 and
    torch, and nothing else in the suite would notice - the same trap
    test_pci_density.py guards for the manhole predicate.
    """
    import subprocess
    import sys
    from pathlib import Path

    probe = (
        "import sys\n"
        "from src.detection.taxonomy import is_suspected_pothole\n"
        "print(','.join(n for n in ('torch','ultralytics','cv2','numpy') "
        "if n in sys.modules))"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        cwd=Path(__file__).parent.parent,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "", f"the predicate dragged in: {out.stdout.strip()}"
