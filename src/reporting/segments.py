"""Per-segment PCI for video scans.

The network-wide compute_pci_score saturates to 0 once a scan holds a few
hundred defects (deducts sum far past 100). Consultant road-needs studies
score fixed-length segments instead and report a length-weighted network
average — this module does the same over the scan's driven route.
"""

from __future__ import annotations

import math

from src.mission import haversine
from src.reporting.generator import PCI_RATINGS, compute_pci_score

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


def _rating(score: int) -> tuple[str, str]:
    for threshold, label, color in PCI_RATINGS:
        if score >= threshold:
            return label, color
    return PCI_RATINGS[-1][1], PCI_RATINGS[-1][2]


def segment_pci(
    defects: list[dict],
    coords: dict[str, tuple[float, float]],
    segment_len_m: float = DEFAULT_SEGMENT_LEN_M,
) -> list[dict]:
    """Split the driven route into fixed-length segments and score each one.

    defects: deduped scan defects (positioned by best_frame, falling back to
    the nearest frame by lat/lon). coords: ordered {frame_file: (lat, lon)}
    in route order (the session's scan_coords).
    """
    chainage = build_chainage(coords)
    if not chainage:
        return []
    route_len = max(chainage.values())
    n_segments = max(1, math.ceil(route_len / segment_len_m))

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
        return 100, *_rating(100)
    total = sum(s["length_m"] for s in segments)
    if total <= 0:
        avg = sum(s["pci"] for s in segments) / len(segments)
    else:
        avg = sum(s["pci"] * s["length_m"] for s in segments) / total
    score = max(0, min(100, round(avg)))
    return score, *_rating(score)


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
