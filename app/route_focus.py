"""Which stretch of the drive the Route map should open on.

The bundled drive is six separate stretches across roughly a 12 x 7 km box, so
fitting all of it is honest and illegible: at whole-route zoom the drive reads
as five short dashes on a mostly empty map, and the condition colour the page
exists to show is too small to see. The round-8 handoff logged this as a design
call rather than a bug (section 5, item 4).

The call: open on the longest stretch, say in words that it is one of six, and
give the reader a control to see them all.

`split_runs` in `src/reporting/segments.py` already defines what a stretch is --
the same 50 m gap the chainage axis refuses to credit -- and this reuses it
rather than inventing a second definition of "the drive stopped here". A run's
length is then the sum of the steps inside it, which is exactly what
`build_chainage` accumulates for that run and nothing else.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from src.mission import haversine
from src.reporting.segments import DEFAULT_MAX_GAP_M, split_runs

Coords = Mapping[str, tuple[float | None, float | None]]


@dataclass(frozen=True)
class Stretch:
    """One contiguous driven run: how long it is, and which frames are in it."""

    index: int
    total: int
    length_m: float
    frames: frozenset[str]

    @property
    def caption(self) -> str:
        """What the map is showing, in words a stranger can act on."""
        return f"1 of {self.total} stretches, {self.length_m:,.0f} m"


def longest_stretch(coords: Coords) -> Stretch | None:
    """The longest driven run, or None when there is nothing to focus on.

    Returns None for an empty route and for a single-run route: a drive that
    never stopped has no other stretch to be one of, so defaulting to "the
    longest" would state a choice that was never made. Also None when every run
    is a single orphan frame, which has position but no extent to fit a map to.
    """
    runs = [run for run in split_runs(coords) if run]
    if len(runs) < 2:
        return None

    lengths = [_run_length_m(run, coords) for run in runs]
    best = max(range(len(runs)), key=lengths.__getitem__)
    if lengths[best] <= 0:
        return None

    return Stretch(
        index=best,
        total=len(runs),
        length_m=lengths[best],
        frames=frozenset(runs[best]),
    )


def _run_length_m(run: list[str], coords: Coords) -> float:
    """Metres driven inside one run: the sum of its own consecutive steps.

    Steps longer than the split gap cannot occur inside a run by construction --
    that is what `split_runs` cut on -- so no step is discarded here and the
    total matches the run's span on the chainage axis.
    """
    total = 0.0
    prev: tuple[float, float] | None = None
    for file in run:
        lat, lon = coords[file]
        if lat is None or lon is None:
            continue
        if prev is not None:
            step = haversine(prev[0], prev[1], lat, lon)
            if step <= DEFAULT_MAX_GAP_M:
                total += step
        prev = (lat, lon)
    return total


def bounds_of(frames: frozenset[str], coords: Coords) -> list[list[float]] | None:
    """`[[min_lat, min_lon], [max_lat, max_lon]]` for those frames, or None.

    None when the frames carry fewer than two distinct fixes, which is the same
    condition `fit_bounds` cannot work with -- the caller keeps its default view
    instead.
    """
    points = [
        (lat, lon)
        for file in frames
        for lat, lon in [coords.get(file, (None, None))]
        if lat is not None and lon is not None
    ]
    if len(points) < 2:
        return None

    lats = [lat for lat, _ in points]
    lons = [lon for _, lon in points]
    if min(lats) == max(lats) and min(lons) == max(lons):
        return None
    return [[min(lats), min(lons)], [max(lats), max(lons)]]
