"""Ground truth we control, so the harness can be tested before real data lands.

The correlation test is blocked on footage. That is a reason to wait for a
*result*, not a reason to leave the machinery unproven: every green path through
the scorer today is a unit fixture or the null case, so nobody has ever watched
this pipeline carry real GPS through to a verdict. If the wiring is wrong, the
first sign of it would be the day after the drive.

This module lays capital-plan-shaped projects along a route that was really
driven and plants a KNOWN answer in them. Feeding that through the ordinary
`label_segments` -> `correlation_report` path and reading the planted number back
out is the difference between "the code runs" and "the code computes what we
think it computes".

WHAT THIS IS NOT: evidence about any road. In `agree` mode the labels are derived
from the very PCI they are then scored against, which is circular by
construction and deliberately so -- the subject under test is the plumbing. Any
output built on this module has to say so in the same breath, which is why the
CLI prints a banner rather than a footnote.

The planting is DETERMINISTIC. AUC is a count of concordant pairs over
n_pos * n_neg, so only multiples of 1/(n_pos * n_neg) are reachable, and fixing
that count exactly makes the recovered value analytic instead of sampled. That
matters at the sample sizes involved: on a ~3.6 km scan cut at the pre-registered
100 m there are ~36 segments, ~18 per class, where the Hanley-McNeil standard
error of a sampled AUC is ~0.05-0.10. A tolerance tighter than that would fail on
the seed rather than on the code, and the days would go into debugging correct
software. `seed` therefore varies only nuisance fields -- street names, project
ids, row order -- which must never move the result, and checking that they don't
is the point of running more than one.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
from shapely.geometry import LineString

from src.validation.ground_truth import METRIC_CRS, GroundTruthClass
from src.validation.matching import frames_to_points

RENEWED = GroundTruthClass.RENEWED.value
SCHEDULED = GroundTruthClass.SCHEDULED.value

# What each dry-run mode is asking the harness to prove it can report.
MODE_TARGET_AUC = {
    "agree": 1.0,  # a detector that ranks perfectly -> STRONG
    "null": 0.5,  # a detector carrying no signal   -> NO AGREEMENT
    "invert": 0.0,  # a detector ranking backwards    -> FAIL, control inverted
}

# Nuisance pool. Rotated by the seed rather than sampled, so two seeds are
# guaranteed to differ instead of merely likely to.
# A neighbouring segment's frames fall inside the matcher's buffer near a
# boundary -- at ~5 m frame spacing and a 20 m buffer, about four of them. That
# is harmless on a full segment (4 of ~20 frames is well under the 0.5 coverage
# floor) but decisive on a stub: a 2-frame tail segment takes one leaked frame
# and reads 0.5 coverage for its NEIGHBOUR's class, so the matcher sees two
# classes at once and correctly refuses to guess -- the planted label is lost to
# AMBIGUOUS. Segments too short to outvote that leakage get no project at all
# and come back as CONTROL, which is the honest answer for a stub of road that
# cannot be cleanly attributed. Every route has one at the end.
MIN_FRAMES_PER_PROJECT = 4

_STREET_POOL = (
    "SYNTHETIC AVE",
    "PLACEHOLDER RD",
    "FIXTURE CRES",
    "HARNESS BLVD",
    "DRY RUN DR",
    "NOT A REAL ST",
)


def plant_labels(segments: list[dict], target_auc: float) -> tuple[list[str], float]:
    """Label segments RENEWED/SCHEDULED so their PCI ranks at `target_auc`.

    Returns (labels aligned to `segments`, the AUC actually planted). The second
    value is what the recovery check compares against: `target_auc` itself is
    usually off the reachable grid, and asserting against an unreachable number
    would fail for arithmetic reasons rather than for real ones.
    """
    if not 0.0 <= target_auc <= 1.0:
        raise ValueError(f"target_auc must be between 0 and 1, got {target_auc}")
    n = len(segments)
    if n < 2:
        raise ValueError(f"need at least 2 segments to form both classes, got {n}")

    n_pos = n // 2
    n_neg = n - n_pos
    pairs = n_pos * n_neg
    concordant = round(target_auc * pairs)
    discordant = pairs - concordant

    # How many SCHEDULED blocks outrank each RENEWED block. Every one of those
    # is exactly one discordant pair, so choosing these numbers chooses the AUC.
    # Filled from the bottom-ranked positive upward, which keeps the sequence
    # non-decreasing and therefore realisable as an ordering.
    above = [0] * n_pos
    remaining = discordant
    for j in range(n_pos - 1, -1, -1):
        if remaining <= 0:
            break
        above[j] = min(remaining, n_neg)
        remaining -= above[j]

    ranked: list[str] = []
    negatives_placed = 0
    for j in range(n_pos):
        while negatives_placed < above[j]:
            ranked.append(SCHEDULED)
            negatives_placed += 1
        ranked.append(RENEWED)
    ranked.extend([SCHEDULED] * (n_neg - negatives_placed))

    # Best PCI first. Ties broken by index so the same input always plants the
    # same labels -- a rank test whose answer moved with dict ordering would be
    # untrustworthy for exactly the reason this module exists.
    order = sorted(
        range(n), key=lambda i: (-segments[i]["pci"], segments[i].get("index", i))
    )
    labels = [""] * n
    for rank, position in enumerate(order):
        labels[position] = ranked[rank]
    return labels, concordant / pairs


def _segment_line(
    points: gpd.GeoDataFrame,
    start_m: float,
    end_m: float,
    min_frames: int = MIN_FRAMES_PER_PROJECT,
):
    """A line through the frames of one segment, or None if too short to place."""
    # Half-open, matching label_segments: a frame on a boundary belongs to one
    # segment only, so the synthetic project cannot claim its neighbour's frames.
    inside = points[(points.chainage_m >= start_m) & (points.chainage_m < end_m)]
    if len(inside) < min_frames:
        return None
    return LineString([(p.x, p.y) for p in inside.geometry])


def synthetic_projects(
    segments: list[dict],
    chainage: dict[str, float],
    coords: dict[str, tuple[float, float]],
    *,
    mode: str = "agree",
    target_auc: float | None = None,
    seed: int = 1,
    min_frames: int = MIN_FRAMES_PER_PROJECT,
) -> tuple[gpd.GeoDataFrame, float]:
    """Capital-plan-shaped projects laid along the real driven route.

    One project per segment that has enough located frames to draw a line
    through. Segments too sparse to place are simply left out, and the real
    matcher reports them as CONTROL -- the same thing it does for a stretch of
    road the City has no project on.
    """
    if mode not in MODE_TARGET_AUC:
        raise ValueError(
            f"unknown mode {mode!r}; expected one of {sorted(MODE_TARGET_AUC)}"
        )
    target = MODE_TARGET_AUC[mode] if target_auc is None else target_auc

    points = frames_to_points(coords)
    points["chainage_m"] = points["file"].map(chainage)
    points = points.dropna(subset=["chainage_m"])

    placeable, lines = [], []
    for segment in segments:
        line = _segment_line(points, segment["start_m"], segment["end_m"], min_frames)
        if line is not None:
            placeable.append(segment)
            lines.append(line)
    if len(placeable) < 2:
        raise ValueError(
            f"only {len(placeable)} segment(s) have enough located frames to "
            "place a project on; nothing to plant"
        )

    labels, planted = plant_labels(placeable, target)

    frame = gpd.GeoDataFrame(
        {
            "segment_index": [s["index"] for s in placeable],
            "gt_class": labels,
            "project_id": [f"syn{seed}_{s['index']}" for s in placeable],
            "street": [
                _STREET_POOL[(i + seed) % len(_STREET_POOL)]
                for i in range(len(placeable))
            ],
        },
        geometry=lines,
        crs=METRIC_CRS,
    )
    # Row order is a nuisance parameter too: the matcher takes the best coverage
    # per class, so shuffling must not change a thing.
    shuffled = np.random.default_rng(seed).permutation(len(frame))
    return frame.iloc[shuffled].reset_index(drop=True), planted
