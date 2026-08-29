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

import math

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
) -> list[dict]:
    """Split the driven route into fixed-length segments and score each one.

    defects: deduped scan defects (positioned by best_frame, falling back to
    the nearest frame by lat/lon). coords: ordered {frame_file: (lat, lon)}
    in route order (the session's scan_coords).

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
    control cancels algebraically rather than merely coming out close. Segment
    rows then also carry pci_exact, the unrounded value, so that per-segment
    rounding cannot reintroduce a point of drift.
    """
    if method not in ("legacy", "density"):
        raise ValueError(f"unknown PCI method {method!r}")
    chainage = build_chainage(coords)
    if not chainage:
        return []
    route_len = max(chainage.values())
    n_segments = max(1, math.ceil(route_len / segment_len_m))

    if method == "density":
        # A one-frame route measures zero length, but a frame images a patch of
        # road, not a point. Legacy emits one segment for it; density would divide
        # by a zero area and return nothing, which 4_Report.py reads as "no GPS fix
        # at all" and answers with the legacy network-wide score instead. Give the
        # degenerate case one frame's worth of road so both methods agree.
        route_len = effective_route_len(route_len, frame_spacing_m)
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
        counts = [0] * n_segments
        for pos, _ in _place(defects, chainage, coords):
            counts[min(int(pos // segment_len_m), n_segments - 1)] += 1
        segments = []
        for i in range(n_segments):
            start = i * segment_len_m
            end = min((i + 1) * segment_len_m, route_len)
            exact = _overlap_mean(start, end, units)
            if exact is None:
                continue  # zero-length trailing sliver; do not credit it 100
            score = max(0, min(100, round(exact)))
            rating, color = rating_for(score, PCI_RATINGS_D6433)
            segments.append(
                {
                    "index": i,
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

    buckets: list[list[dict]] = [[] for _ in range(n_segments)]
    for d in defects:
        pos = chainage.get(d.get("best_frame"))
        if pos is None:
            lat, lon = d.get("lat"), d.get("lon")
            if lat is None or lon is None:
                # Unlocatable: it belongs to no segment. Attributing it to one
                # would corrupt that segment's PCI and the network average.
                # Count it with unplaceable_defects(), do not invent a spot.
                continue
            else:
                # Search only frames that HAVE a chainage entry. coords may
                # hold frames with a partial fix (lon=None on OSD-OCR gaps) —
                # build_chainage skips those, so feeding them to haversine
                # raises TypeError and takes the whole Report page down.
                nearest = min(
                    chainage,
                    key=lambda f: haversine(lat, lon, coords[f][0], coords[f][1]),
                )
                pos = chainage[nearest]
        idx = min(int(pos // segment_len_m), n_segments - 1)
        buckets[idx].append(d)

    segments = []
    for i, bucket in enumerate(buckets):
        start = i * segment_len_m
        end = min((i + 1) * segment_len_m, route_len) if route_len > 0 else 0.0
        score, rating, color = compute_pci_score(bucket)
        segments.append(
            {
                "index": i,
                "start_m": start,
                "end_m": end,
                "length_m": max(end - start, 0.0),
                "pci": score,
                "rating": rating,
                "color": color,
                "n_defects": len(bucket),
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
