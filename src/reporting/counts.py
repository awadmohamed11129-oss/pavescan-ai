"""One defect tally, shared by every surface that shows one.

The Scans, Map and Report pages each counted priorities themselves, and they
drifted: the demo scan read 19 criticals on Scans and 14 on the Report, because
only the Report dropped manhole suspects before counting. `cfe2987` shared the
predicate, which fixed the numbers, but the tally around it stayed written out
three times -- an inline `sum` on Scans, three `len([...])` comprehensions on
the Map, `summarize_detections` on the Report. Sharing a predicate does not stop
the surfaces drifting apart; sharing the answer does.

Kept clear of the ML stack on purpose. Three app pages import this, and the same
guard already protects `exclude_manhole_suspects` next door -- a cheap home is
what makes importing the shared answer easier than re-rolling a local one.
"""

from dataclasses import dataclass

from src.detection.taxonomy import is_suspected_pothole
from src.reporting.pci import exclude_manhole_suspects

# Ordered worst-first, which is also the order the tiles appear in.
PRIORITY_KEYS = ("critical", "urgent", "monitor", "routine")


@dataclass(frozen=True)
class DefectCounts:
    """What every surface shows about one set of detections.

    Attributes:
        counted: the detections that survived cover exclusion. Callers should
            list and score these, never the raw input.
        manholes_excluded: how many detections were judged utility covers.
            Surfaces disclose this in a caption rather than hiding it.
        by_priority: priority -> count over `counted`. Always carries all four
            keys in PRIORITY_KEYS, so a tile can index it without guarding.
        suspected_potholes: potholes no classifier has confirmed. They sit in
            urgent, not critical (`9849e90`), and the caption says how many.
    """

    counted: list[dict]
    manholes_excluded: int
    by_priority: dict[str, int]
    suspected_potholes: int

    @property
    def total(self) -> int:
        return len(self.counted)

    @property
    def critical(self) -> int:
        return self.by_priority["critical"]

    @property
    def urgent(self) -> int:
        return self.by_priority["urgent"]

    @property
    def monitor_or_routine(self) -> int:
        """Everything the first two tiles did not claim.

        Derived by subtraction rather than by summing the two keys: a priority
        this build has never heard of still has to land in a tile, or the tiles
        stop adding up to the total the user is looking at.
        """
        return self.total - self.critical - self.urgent


def defect_counts(detections: list[dict]) -> DefectCounts:
    """Tally `detections` the one way every page agrees on."""
    counted = exclude_manhole_suspects(detections)

    by_priority = dict.fromkeys(PRIORITY_KEYS, 0)
    for d in counted:
        # Same default as summarize_detections, so the Report's tiles do not
        # move when they switch to this.
        priority = d.get("safety_priority", "routine")
        by_priority[priority] = by_priority.get(priority, 0) + 1

    return DefectCounts(
        counted=counted,
        manholes_excluded=len(detections) - len(counted),
        by_priority=by_priority,
        suspected_potholes=sum(1 for d in counted if is_suspected_pothole(d)),
    )
