"""Group a drive's findings into the places a person would actually go look at.

A cracked stretch gives a finding every few metres, and a map with hundreds of
dots tells nobody where to start. A spot is the strongest finding plus
everything within ``REACH_M`` along the same road.
"""

from __future__ import annotations

from collections import Counter

from src.reporting.segments import build_chainage, run_of_frame

REACH_M = 20.0
RANK = {"critical": 0, "urgent": 1, "monitor": 2, "routine": 3}
_WEIGHT = {"critical": 6.0, "urgent": 3.0, "monitor": 2.0, "routine": 1.0}
# The camera and the car agreeing is the best evidence there is.
_MOTION_BONUS = 3.0


def strength(d: dict) -> float:
    """How sure we are, times how much it matters.

    Seeing the same thing from several frames counts for more than one glance.
    """
    seen = 1 + 0.5 * (min(d.get("n_sightings", 1), 5) - 1)
    bonus = _MOTION_BONUS if "motion" in d else 1.0
    return _WEIGHT.get(d["safety_priority"], 1.0) * d["confidence"] * seen * bonus


def find_spots(
    defects: list[dict], coords: dict[str, tuple[float, float]]
) -> list[dict]:
    """Spots, the one to look at first at the front.

    defects: scored findings, utility covers already out. coords: ordered
    {frame file: (lat, lon)}.
    """
    at = build_chainage(coords)
    run = run_of_frame(coords)
    left = sorted(
        (d for d in defects if d["best_frame"] in at), key=strength, reverse=True
    )
    spots = []
    while left:
        lead = left[0]
        here, road = at[lead["best_frame"]], run[lead["best_frame"]]
        near = [
            d
            for d in left
            if run[d["best_frame"]] == road
            and abs(at[d["best_frame"]] - here) <= REACH_M
        ]
        left = [d for d in left if not any(d is n for n in near)]
        spots.append(
            {
                "lead": lead,
                "frame": lead["best_frame"],
                "lat": lead["lat"],
                "lon": lead["lon"],
                "level": min(
                    (d["safety_priority"] for d in near), key=RANK.__getitem__
                ),
                "kinds": Counter(d["class_name"] for d in near),
                "motion": sorted({d["motion"] for d in near if "motion" in d}),
                "score": sum(strength(d) for d in near),
            }
        )
    return sorted(spots, key=lambda s: -s["score"])
