"""The pages that show a defect tally must never disagree on it again.

They did once: the demo scan read 19 criticals on Scans and 14 on the Report,
because only the Report dropped manhole suspects before counting. `cfe2987`
fixed that by sharing the predicate, and
test_pci_density.py::test_the_shared_manhole_predicate_costs_no_ml_stack keeps
the predicate cheap enough for three pages to import.

What was left unpinned is the tally itself, which was still written out three
separate times -- an inline `sum` on Scans, three `len([...])` comprehensions on
the Map, and `summarize_detections` on the Report. Sharing a predicate does not
stop the surfaces drifting apart; sharing the answer does. These tests pin the
answer.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from src.reporting.counts import PRIORITY_KEYS, defect_counts

REPO_ROOT = Path(__file__).resolve().parent.parent
APP = REPO_ROOT / "app"
PAGES = APP / "pages"
DEMO_RESULTS = REPO_ROOT / "data" / "demo" / "demo_scan" / "results.json"

# Every surface that puts a defect tally in front of a user, as a path under
# app/. The round-8 visual-first redesign moved three of the original four:
# 3_Map.py's counting became map_build.py, 5_Scans.py's gallery tally became
# 2_Defects.py, and the Overview grew a priority breakdown inside its Details
# expander. The list is what changed -- the invariant did not, and it caught a
# hand-rolled `sum(... == key)` in the new dashboard.py the day it was written.
COUNT_PAGES = (
    "dashboard.py",
    "map_build.py",
    "pages/2_Defects.py",
    "pages/4_Report.py",
)


def _source(page: str) -> str:
    path = APP / page
    # A renamed or archived page must fail here rather than quietly stop being
    # covered: parametrised tests over a missing file are the reason a stale
    # list can sit green for months.
    assert path.exists(), f"{page} is listed as a count surface but does not exist"
    return path.read_text(encoding="utf-8")


def _defect(priority="routine", class_name="Longitudinal_Crack", **extra):
    return {
        "class_name": class_name,
        "severity": "low",
        "confidence": 0.8,
        "safety_priority": priority,
        **extra,
    }


# ---------------------------------------------------------------------------
# The tally itself
# ---------------------------------------------------------------------------


def test_covers_are_dropped_before_anything_is_counted():
    """The original bug, in one assertion: a cover must not reach a tile.

    A manhole cover flagged critical is exactly the false alarm the cover judge
    exists to prevent, so it may not survive into `total` or into `critical`.
    """
    detections = [
        _defect("critical"),
        _defect("critical", class_name="Pothole", manhole_suspect=True),
        _defect("urgent"),
    ]

    counts = defect_counts(detections)

    assert counts.manholes_excluded == 1
    assert counts.total == 2
    assert counts.critical == 1, "the flagged cover was counted as damage"
    assert all(not d.get("manhole_suspect") for d in counts.counted)


def test_a_detection_with_no_priority_counts_as_routine():
    counts = defect_counts([{"class_name": "Pothole", "severity": "low"}])

    assert counts.by_priority["routine"] == 1
    assert counts.total == 1


def test_every_priority_key_is_present_even_at_zero():
    """A tile reads `by_priority[key]`; a missing key would be a KeyError."""
    counts = defect_counts([_defect("critical")])

    assert set(PRIORITY_KEYS) <= set(counts.by_priority)
    assert counts.by_priority["urgent"] == 0


def test_no_detections_counts_zero_and_does_not_raise():
    counts = defect_counts([])

    assert counts.total == 0
    assert counts.manholes_excluded == 0
    assert counts.critical == 0
    assert counts.suspected_potholes == 0
    assert counts.monitor_or_routine == 0


def test_the_tiles_partition_the_defects():
    """Critical + urgent + monitor/routine must equal the total, always.

    The Map used to compute its fourth tile as
    `monitor + len(all) - critical - urgent - monitor`, where the `monitor`
    terms cancel. That happened to be right, but only by accident, and it hid
    what the tile actually means.
    """
    detections = [
        _defect("critical"),
        _defect("urgent"),
        _defect("urgent"),
        _defect("monitor"),
        _defect("routine"),
        _defect("some_future_priority"),
    ]

    counts = defect_counts(detections)

    assert counts.critical + counts.urgent + counts.monitor_or_routine == counts.total
    assert counts.monitor_or_routine == 3, "an unknown priority fell out of the tiles"


def test_suspected_potholes_are_counted_but_not_promoted():
    """An unconfirmed pothole is a suspicion, not an emergency (`9849e90`)."""
    counts = defect_counts(
        [_defect("urgent", class_name="Pothole", pothole_confirmed=False)]
    )

    assert counts.suspected_potholes == 1
    assert counts.critical == 0


# ---------------------------------------------------------------------------
# The numbers the shipped demo actually renders
# ---------------------------------------------------------------------------


def test_the_bundled_demo_scan_counts_are_the_ones_the_pages_show():
    """Pins the figures every surface quotes for the drive that ships.

    The breakdown is over the 377 SCORED defects, not all 385: the 8 excluded
    covers were 1 urgent + 7 routine.

    Note for anyone updating these: `14 critical` is a PRE-TIERING figure from
    the git-ignored data/scans/scan_20260815-072223_404a (written 2026-08-23),
    whose criticals were 13 Potholes + 1 Transverse_Crack. This fixture was
    regenerated 2026-08-24 21:50, 85 seconds after `9849e90` stopped promoting
    unconfirmed potholes, and its one critical is that same Transverse_Crack.
    The fixture itself records no move -- its `original_safety_priority` never
    held a critical, because it was built under the newer rule from the start.
    1 critical + 13 suspected potholes was the answer until the drive was
    rescanned on 2026-12-31: with real cracks no longer called shadows, their
    severity stands, and 5 are critical.
    """
    if not DEMO_RESULTS.exists():
        pytest.skip(f"{DEMO_RESULTS} not available")

    defects = json.loads(DEMO_RESULTS.read_text(encoding="utf-8"))["defects"]
    counts = defect_counts(defects)

    assert len(defects) == 361, "the bundled scan changed shape"
    assert counts.manholes_excluded == 8
    assert counts.total == 353
    assert counts.by_priority == {
        "critical": 5,
        "urgent": 34,
        "monitor": 168,
        "routine": 146,
    }
    assert counts.critical + counts.urgent + counts.monitor_or_routine == 353


# ---------------------------------------------------------------------------
# One implementation, not three
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("page", COUNT_PAGES)
def test_every_count_surface_calls_the_shared_tally(page):
    source = _source(page)

    assert "defect_counts" in source, (
        f"{page} shows a defect tally but does not use the shared one"
    )


@pytest.mark.parametrize("page", COUNT_PAGES)
def test_no_page_tallies_priorities_by_hand(page):
    """Comparing a priority to a literal is how the surfaces drifted apart.

    Filtering by a *set* of priorities (the Map's chips, the Scans page's
    dropdown) is a different thing and stays allowed -- this only bans the
    equality test that means "count the criticals here, my way".
    """
    source = _source(page)
    hand_rolled = re.findall(
        r'safety_priority[^\n]*==\s*"(?:critical|urgent|monitor|routine)"', source
    )

    assert not hand_rolled, f"{page} still tallies priorities itself: {hand_rolled}"


def test_the_shared_tally_costs_no_ml_stack():
    """Three app pages import this module; it must not drag in torch or cv2.

    Same guard, and the same reason, as the one over `exclude_manhole_suspects`
    in test_pci_density.py: the cheap home is what lets the pages import the
    shared answer instead of copy-pasting their own.
    """
    loaded = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "from src.reporting.counts import defect_counts\n"
                "print(','.join(n for n in ('torch','ultralytics','cv2','numpy') "
                "if n in sys.modules))"
            ),
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        check=True,
    ).stdout.strip()

    assert loaded == "", f"the shared tally dragged in the ML stack: {loaded}"
