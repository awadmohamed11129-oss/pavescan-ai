"""Per-segment PCI for video scans.

The network-wide compute_pci_score saturates to 0 once a scan holds a few
hundred defects (deducts sum far past 100). Consultant road-needs studies
score fixed-length segments instead and report a length-weighted network
average — this module does the same over the scan's driven route.

Segmenting alone did not finish the job: scoring each segment with the same
unnormalised deduct sum just moved the dependence onto the segment length, so
the reference scan read 89 at 25 m and 37 at 300 m on identical detections.
The density method (the default) scores a fixed sample-unit grid derived from
route length alone, which takes that spread to 0.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Mapping

from src.mission import haversine
from src.reporting.pci import (
    DEFAULT_FRAME_SPACING_M,
    DEFAULT_LANE_WIDTH_M,
    DEFAULT_PCI_METHOD,
    PCI_RATINGS_D6433,
    TARGET_SAMPLE_UNIT_M,
    compute_pci_score,
    effective_route_len,
    rating_for,
    sample_unit_pci,
)

DEFAULT_SEGMENT_LEN_M = 100.0

# Consecutive frames sit ~5 m apart; a jump past this is a recording break
# between clips, not driven road — credit it as 0 m or the break manufactures
# phantom perfect-PCI segments that inflate the network average.
DEFAULT_MAX_GAP_M = 50.0


def build_chainage(
    coords: dict[str, tuple[float, float]], max_gap_m: float = DEFAULT_MAX_GAP_M
) -> dict[str, float]:
    """Ordered {frame_file: (lat, lon)} -> {frame_file: metres along the route}."""
    chainage: dict[str, float] = {}
    dist = 0.0
    prev = None
    for file, (lat, lon) in coords.items():
        # Frames with an incomplete fix (lon=None on OSD-OCR gaps) have no
        # known position, so they get NO chainage entry. Pinning them at the
        # last known distance would pile every unlocatable defect into one
        # segment and quietly skew the network average.
        if lat is None or lon is None:
            continue
        if prev is not None:
            step = haversine(prev[0], prev[1], lat, lon)
            if step <= max_gap_m:
                dist += step
        chainage[file] = dist
        prev = (lat, lon)
    return chainage


def _place(defects, chainage, coords):
    """Yield (chainage_m, defect) for every defect that can be positioned."""
    for d in defects:
        pos = chainage.get(d.get("best_frame"))
        if pos is None:
            lat, lon = d.get("lat"), d.get("lon")
            if lat is None or lon is None:
                continue
            nearest = min(
                chainage,
                key=lambda f: haversine(lat, lon, coords[f][0], coords[f][1]),
            )
            pos = chainage[nearest]
        yield pos, d


def defect_chainage(
    defects: list[dict], coords: dict[str, tuple[float, float]]
) -> list[tuple[float, dict]]:
    """(chainage_m, defect) for every defect that can be positioned.

    Public face of ``_place`` for callers that segment the route on some other
    boundary than a fixed length -- src/mapping/streets.py splits it by street
    instead, and must count defects the same way this module does rather than
    inventing a second placement rule.
    """
    chainage = build_chainage(coords)
    return list(_place(defects, chainage, coords))


def build_sample_units(
    route_len_m: float,
    *,
    target_m: float = TARGET_SAMPLE_UNIT_M,
    lane_width_m: float = DEFAULT_LANE_WIDTH_M,
) -> list[dict]:
    """Tile the route with equal-length sample units of about ``target_m``.

    The count is chosen nearest the target and the length divided out evenly,
    rather than laying fixed 64 m units and leaving whatever remains as a
    ragged tail. A 3571 m route would otherwise end in a 51 m offcut, and a
    3521 m one in a 1 m offcut whose score is decided by whether a single
    defect happens to fall in it.

    Even division keeps every unit between roughly 43 m and 85 m for any route
    over 43 m, so the area stays inside the 139-325 m2 band the standard allows
    for asphalt. Crucially the tiling depends only on route length, never on
    the reporting segment length -- that independence is what makes the score
    stable against the segment-length control.
    """
    if route_len_m <= 0:
        return []
    n = max(1, round(route_len_m / target_m))
    unit_len = route_len_m / n
    return [
        {
            "index": i,
            "start_m": i * unit_len,
            "end_m": (i + 1) * unit_len,
            "length_m": unit_len,
            "area_m2": unit_len * lane_width_m,
        }
        for i in range(n)
    ]


def score_sample_units(
    defects: list[dict],
    coords: dict[str, tuple[float, float]],
    *,
    target_m: float = TARGET_SAMPLE_UNIT_M,
    lane_width_m: float = DEFAULT_LANE_WIDTH_M,
    frame_spacing_m: float = DEFAULT_FRAME_SPACING_M,
    extent_scale: float = 1.0,
) -> list[dict]:
    """Lay the sample-unit grid over the route and score each unit."""
    chainage = build_chainage(coords)
    if not chainage:
        return []
    route_len = effective_route_len(max(chainage.values()), frame_spacing_m)
    units = build_sample_units(route_len, target_m=target_m, lane_width_m=lane_width_m)
    if not units:
        return []
    unit_len = units[0]["length_m"]
    buckets: list[list[dict]] = [[] for _ in units]
    for pos, d in _place(defects, chainage, coords):
        buckets[min(int(pos // unit_len), len(units) - 1)].append(d)
    for unit, bucket in zip(units, buckets):
        scored = sample_unit_pci(
            bucket,
            unit["area_m2"],
            frame_spacing_m=frame_spacing_m,
            lane_width_m=lane_width_m,
            extent_scale=extent_scale,
        )
        unit["pci"] = scored["pci"]
        unit["n_defects"] = len(bucket)
        unit["cdv"] = scored["cdv"]
        unit["q"] = scored["q"]
        unit["densities"] = scored["densities"]
    return units


def _overlap_mean(start_m: float, end_m: float, units: list[dict]) -> float | None:
    """Overlap-weighted mean of the sample units covering [start_m, end_m)."""
    num = den = 0.0
    for u in units:
        overlap = min(end_m, u["end_m"]) - max(start_m, u["start_m"])
        if overlap > 0:
            num += u["pci"] * overlap
            den += overlap
    return num / den if den > 0 else None


def span_pci(start_m: float, end_m: float, units: list[dict]) -> float | None:
    """PCI for an arbitrary chainage span, read off an existing unit grid.

    Public face of ``_overlap_mean``. Street-bounded segments score through
    this so that they and the fixed-length segments read the SAME sample-unit
    grid; the length-weighted network average is then identical whichever way
    the route is cut, which is the property the density method exists for.
    """
    return _overlap_mean(start_m, end_m, units)


def split_runs(
    coords: Mapping[str, tuple[float | None, float | None]],
    max_gap_m: float = DEFAULT_MAX_GAP_M,
) -> list[list[str]]:
    """Frame files grouped into contiguous driven runs, in route order.

    Splits on the same gap ``build_chainage`` refuses to credit, so everything
    that reads the chainage axis agrees about where driving stopped and a clip
    seam began. Frames with an incomplete fix carry no position and belong to
    no run.

    This is the membership half of what ``run_bounds`` measures, and it lives
    here rather than in src/mapping/streets.py because three modules need it:
    the street matcher fetches one graph per run, the GIS export draws one line
    per run, and the bucketing below breaks its seam ties by run. A frame's run
    is the only thing that distinguishes the two places sharing a seam's metre
    mark.
    """
    runs: list[list[str]] = []
    prev: tuple[float, float] | None = None
    for file, (lat, lon) in coords.items():
        if lat is None or lon is None:
            continue
        if prev is None or haversine(prev[0], prev[1], lat, lon) > max_gap_m:
            runs.append([file])
        else:
            runs[-1].append(file)
        prev = (lat, lon)
    return runs


def run_of_frame(
    coords: Mapping[str, tuple[float | None, float | None]],
    max_gap_m: float = DEFAULT_MAX_GAP_M,
) -> dict[str, int]:
    """`{frame_file: index of the run it belongs to}`, for tie-breaking."""
    return {
        file: i
        for i, frames in enumerate(split_runs(coords, max_gap_m))
        for file in frames
    }


def run_bounds(
    coords: dict[str, tuple[float, float]], max_gap_m: float = DEFAULT_MAX_GAP_M
) -> list[tuple[float, float]]:
    """(start_m, end_m) per contiguous driven run, on the chainage axis.

    ``build_chainage`` credits a recording break as 0 m, which is right -- the
    alternative manufactures phantom perfect-PCI road across a gap nobody
    drove. But it also means the axis is a *concatenation*: the next clip's
    first frame sits exactly where the previous clip's last frame ended, and
    nothing in the numbers says the two are 10 km apart.

    These bounds are where that seam is, so a caller can avoid reporting one
    segment that is really two places.

    Runs abut by construction (run k ends where run k+1 begins), so they
    partition the whole route with no gap and no overlap. Zero-length runs --
    a single orphan frame between two jumps, which the demo scan has -- are
    dropped rather than emitted as a degenerate interval.
    """
    chainage = build_chainage(coords, max_gap_m)
    if not chainage:
        return []

    bounds: list[tuple[float, float]] = []
    start: float | None = None
    prev: tuple[float, float] | None = None
    for file, (lat, lon) in coords.items():
        if lat is None or lon is None:
            continue
        pos = chainage[file]
        if prev is not None and haversine(prev[0], prev[1], lat, lon) > max_gap_m:
            bounds.append((start, pos))
            start = pos
        elif start is None:
            start = pos
        prev = (lat, lon)
    bounds.append((start, max(chainage.values())))
    return [(a, b) for a, b in bounds if b > a]


def segment_bounds(
    coords: dict[str, tuple[float, float]],
    segment_len_m: float,
    route_len_m: float,
    max_gap_m: float = DEFAULT_MAX_GAP_M,
) -> list[tuple[float, float]]:
    """Reporting segments as (start_m, end_m), cut at every clip boundary.

    A segment is a claim about one stretch of road: "this 100 m is Fair". A
    bucket laid down blind across the whole concatenated axis can straddle a
    recording break and average two places that are kilometres apart, which is
    a work order pointing at the wrong street. So the grid restarts at each
    run, and each run's last segment is whatever remains of it.

    The segments still partition exactly ``[0, route_len_m]``, which is what
    keeps the length-weighted network average identical to the uncut version --
    the density scorer's whole point is that where you cut cannot move it.
    """
    runs = run_bounds(coords, max_gap_m)
    if not runs:
        # A route with no measurable length -- one frame, or every frame at the
        # same spot. The old arithmetic still emitted one segment here, and the
        # two methods' agreement on that case depends on it.
        return [(0.0, route_len_m)]

    # The scorer extends a short route so one frame still images some road;
    # that extension belongs to the last run.
    runs[-1] = (runs[-1][0], max(runs[-1][1], route_len_m))

    bounds: list[tuple[float, float]] = []
    for start, end in runs:
        n = max(1, math.ceil((end - start) / segment_len_m))
        for i in range(n):
            lo = start + i * segment_len_m
            hi = min(start + (i + 1) * segment_len_m, end)
            if hi > lo:
                bounds.append((lo, hi))
    return bounds


def _bucket_of(pos: float, starts: list[float]) -> int:
    """Index of the segment holding `pos` -- the last one that starts at or below it.

    Clamping at both ends reproduces what the old floor-and-clamp arithmetic
    did for a defect sitting exactly on the final frame, which would otherwise
    fall outside every half-open interval and quietly stop being counted.
    """
    i = bisect.bisect_right(starts, pos) - 1
    return max(0, min(i, len(starts) - 1))


def segment_pci(
    defects: list[dict],
    coords: dict[str, tuple[float, float]],
    segment_len_m: float = DEFAULT_SEGMENT_LEN_M,
    *,
    method: str = DEFAULT_PCI_METHOD,
    sample_unit_m: float = TARGET_SAMPLE_UNIT_M,
    lane_width_m: float = DEFAULT_LANE_WIDTH_M,
    frame_spacing_m: float = DEFAULT_FRAME_SPACING_M,
    extent_scale: float = 1.0,
    max_gap_m: float = DEFAULT_MAX_GAP_M,
) -> list[dict]:
    """Split the driven route into segments and score each one.

    defects: deduped scan defects (positioned by best_frame, falling back to
    the nearest frame by lat/lon). coords: ordered {frame_file: (lat, lon)}
    in route order (the session's scan_coords).

    Segments are ``segment_len_m`` long and **restart at every clip boundary**,
    so each one describes a single continuous stretch of road; a run's last
    segment is the remainder. Cutting blind across the whole route instead put
    four of the demo scan's 36 segments across a recording break, one of them
    averaging two places 10 km apart under a single PCI.

    method="legacy" scores each segment directly with compute_pci_score, and so
    inherits its dependence on the segment length: on the reference scan the
    network score runs from 89 at 25 m to 37 at 300 m, a 52-point spread on
    identical data. Kept available and unchanged, but it is no longer the
    default -- that is exactly the defect it demonstrates.

    method="density" (the default since 2026-08-23, and what the app ships)
    scores a fixed grid of ~64 m sample units instead and
    reports each segment as the overlap-weighted mean of the units it covers.
    Because the grid depends only on route length, the multiset of unit scores
    is the same whatever the segment length, and the length-weighted network
    mean over a partition of the same interval is therefore identical -- the
    control cancels algebraically rather than merely coming out close. That is
    also why cutting at clip boundaries leaves the network PCI where it was.
    Segment rows then also carry pci_exact, the unrounded value, so that
    per-segment rounding cannot reintroduce a point of drift.
    """
    if method not in ("legacy", "density"):
        raise ValueError(f"unknown PCI method {method!r}")
    chainage = build_chainage(coords, max_gap_m)
    if not chainage:
        return []
    route_len = max(chainage.values())

    if method == "density":
        # A one-frame route measures zero length, but a frame images a patch of
        # road, not a point. Legacy emits one segment for it; density would divide
        # by a zero area and return nothing, which 4_Report.py reads as "no GPS fix
        # at all" and answers with the legacy network-wide score instead. Give the
        # degenerate case one frame's worth of road so both methods agree.
        route_len = effective_route_len(route_len, frame_spacing_m)

    bounds = segment_bounds(coords, segment_len_m, route_len, max_gap_m)
    if not bounds:
        return []
    starts = [b[0] for b in bounds]

    if method == "density":
        units = score_sample_units(
            defects,
            coords,
            target_m=sample_unit_m,
            lane_width_m=lane_width_m,
            frame_spacing_m=frame_spacing_m,
            extent_scale=extent_scale,
        )
        if not units:
            return []
        counts = [0] * len(bounds)
        for pos, _ in _place(defects, chainage, coords):
            counts[_bucket_of(pos, starts)] += 1
        segments = []
        for i, (start, end) in enumerate(bounds):
            exact = _overlap_mean(start, end, units)
            if exact is None:
                continue  # zero-length trailing sliver; do not credit it 100
            score = max(0, min(100, round(exact)))
            rating, color = rating_for(score, PCI_RATINGS_D6433)
            segments.append(
                {
                    "index": len(segments),
                    "start_m": start,
                    "end_m": end,
                    "length_m": max(end - start, 0.0),
                    "pci": score,
                    "pci_exact": exact,
                    "rating": rating,
                    "color": color,
                    "n_defects": counts[i],
                    "method": "density",
                    "n_sample_units": len(units),
                }
            )
        return segments

    buckets: list[list[dict]] = [[] for _ in bounds]
    for pos, d in _place(defects, chainage, coords):
        buckets[_bucket_of(pos, starts)].append(d)

    segments = []
    for i, (start, end) in enumerate(bounds):
        score, rating, color = compute_pci_score(buckets[i])
        segments.append(
            {
                "index": i,
                "start_m": start,
                "end_m": end,
                "length_m": max(end - start, 0.0),
                "pci": score,
                "rating": rating,
                "color": color,
                "n_defects": len(buckets[i]),
            }
        )
    return segments


def network_pci(segments: list[dict]) -> tuple[int, str, str]:
    """Length-weighted average of segment PCIs -> (score, rating, color)."""
    if not segments:
        return 100, *rating_for(100)

    # Prefer the unrounded per-segment value where the scorer supplies one.
    # Rounding each segment to an integer before averaging costs up to a point
    # of drift across the segment-length sweep, which is small but avoidable
    # and would otherwise be the only thing keeping the density method from
    # being exactly flat.
    def value(s):
        return s.get("pci_exact", s["pci"])

    total = sum(s["length_m"] for s in segments)
    if total <= 0:
        avg = sum(value(s) for s in segments) / len(segments)
    else:
        avg = sum(value(s) * s["length_m"] for s in segments) / total
    score = max(0, min(100, round(avg)))
    bands = (
        PCI_RATINGS_D6433
        if any(s.get("method") == "density" for s in segments)
        else None
    )
    return (score, *rating_for(score, bands)) if bands else (score, *rating_for(score))


def unplaceable_defects(
    defects: list[dict], coords: dict[str, tuple[float, float]]
) -> int:
    """How many defects segment_pci had to leave out for want of a fix."""
    chainage = build_chainage(coords)
    n = 0
    for d in defects:
        if chainage.get(d.get("best_frame")) is not None:
            continue
        if d.get("lat") is None or d.get("lon") is None:
            n += 1
    return n


def condition_bands(segments: list[dict]) -> list[dict]:
    """How much of the surveyed length sits in each condition band.

    Returns ``[{"rating", "length_m", "share_pct"}]``, **worst band first** --
    an asset-management summary leads with the road that needs money, not with
    the road that is fine.

    Bands no segment landed in are left out rather than printed as 0%, and a
    segment the scorer could not rate contributes no length to any band, so the
    shares always describe road that was actually scored.
    """
    total = sum(s["length_m"] for s in segments if s.get("rating"))
    if total <= 0:
        return []

    metres: dict[str, float] = {}
    for s in segments:
        rating = s.get("rating")
        if rating:
            metres[rating] = metres.get(rating, 0.0) + s["length_m"]

    # PCI_RATINGS_D6433 runs best -> worst; the summary reads the other way.
    order = [label for _, label, _ in reversed(PCI_RATINGS_D6433)]
    return [
        {
            "rating": label,
            "length_m": metres[label],
            "share_pct": metres[label] / total * 100.0,
        }
        for label in order
        if label in metres
    ]
