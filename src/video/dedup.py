"""Collapse per-frame detections into unique real-world defects.

Every detection is a "sighting" pinned at its frame's car GPS position.
Sightings of the same damage class within merge_radius_m meters are one
defect (union-find, so chains of nearby sightings merge transitively).
At 5 m frame spacing this mainly kills slow/stopped duplicates; residual
doubles are handled by raising merge_radius_m, not new logic.
"""

from __future__ import annotations

from src.detection.clustering import PRIORITY_RANK, SEVERITY_RANK, _UnionFind
from src.mission import haversine

DEFAULT_MERGE_RADIUS_M = 2.5

# Judge verdicts that describe the physical object, not one sighting of it.
_SUSPECT_FLAGS = (
    ("manhole_suspect", "manhole_score"),
    ("shadow_suspect", "shadow_score"),
)


def _raw_confidence(det: dict) -> float:
    """Detector confidence before any judge downgrade.

    The shadow and manhole judges HALVE the confidence of a flagged sighting,
    so ranking by the post-judge value systematically prefers the frame where
    the judge stayed quiet.
    """
    return det.get("confidence_raw", det.get("confidence", 0.0))


def dedup_detections(
    frame_records: list[dict], merge_radius_m: float = DEFAULT_MERGE_RADIUS_M
) -> list[dict]:
    """frame_records are detections.jsonl records: {file, lat, lon, detections, ...}."""
    sightings = []  # (frame_file, det_index, lat, lon, det)
    for rec in frame_records:
        for i, det in enumerate(rec["detections"]):
            sightings.append((rec["file"], i, rec["lat"], rec["lon"], det))
    if not sightings:
        return []

    uf = _UnionFind(len(sightings))
    for a in range(len(sightings)):
        _, _, lat_a, lon_a, det_a = sightings[a]
        # A sighting with no fix cannot be distance-merged (sampling.GpsFix
        # declares lon optional: OSD-OCR gaps, tunnels). Keep it as its own
        # defect rather than dropping a real detection.
        if lat_a is None or lon_a is None:
            continue
        for b in range(a + 1, len(sightings)):
            _, _, lat_b, lon_b, det_b = sightings[b]
            if lat_b is None or lon_b is None:
                continue
            if det_a["class_name"] != det_b["class_name"]:
                continue
            if haversine(lat_a, lon_a, lat_b, lon_b) <= merge_radius_m:
                uf.union(a, b)

    groups: dict[int, list[int]] = {}
    for idx in range(len(sightings)):
        groups.setdefault(uf.find(idx), []).append(idx)

    defects = []
    for indices in groups.values():
        best = max(indices, key=lambda i: _raw_confidence(sightings[i][4]))
        best_file, _, best_lat, best_lon, best_det = sightings[best]
        worst_sev = max(
            (sightings[i][4].get("severity", "low") for i in indices),
            key=lambda s: SEVERITY_RANK.get(s, 0),
        )
        # The worst priority any sighting gave this defect -- and the sighting
        # that gave it. Taking the priority here while keeping `best_det`'s
        # `recommended_action` produced merged defects whose two columns
        # contradicted each other: the demo scan's one CRITICAL defect was
        # printed next to "Include in next maintenance cycle; monitor for
        # progression", because the frame that won the confidence argmax had
        # called it MONITOR. Found by the B-Phase 7 work-order sheet, where
        # that pair is row one and a supervisor reads it as the day's first
        # job. The action and the two `original_*` fields now come from the
        # same sighting as the priority, so nothing downstream -- including the
        # inspector-override restore path -- can split the pair again.
        worst_idx = max(
            indices,
            key=lambda i: (
                PRIORITY_RANK.get(sightings[i][4].get("safety_priority", "routine"), 0),
                _raw_confidence(sightings[i][4]),
            ),
        )
        worst_det = sightings[worst_idx][4]
        worst_pri = worst_det.get("safety_priority", "routine")
        priority_fields = {
            key: worst_det[key]
            for key in (
                "recommended_action",
                "original_safety_priority",
                "original_recommended_action",
            )
            if key in worst_det
        }
        # A utility cover (or a cast shadow) is a property of the object, not
        # of the frame that happened to win the argmax. Aggregate the judge
        # verdict across members exactly like severity and priority above:
        # without this, a cover flagged in 2 of 3 sightings can surface
        # unflagged and count toward PCI as damage.
        judged = {}
        for flag, score in _SUSPECT_FLAGS:
            if any(sightings[i][4].get(flag) for i in indices):
                judged[flag] = True
            scores = [
                sightings[i][4][score] for i in indices if score in sightings[i][4]
            ]
            if scores:
                judged[score] = max(scores)

        defects.append(
            {
                **best_det,
                **judged,
                "lat": best_lat,
                "lon": best_lon,
                "severity": worst_sev,
                "safety_priority": worst_pri,
                **priority_fields,
                "n_sightings": len(indices),
                "best_frame": best_file,
                "members": [
                    {"frame": sightings[i][0], "det_index": sightings[i][1]}
                    for i in indices
                ],
            }
        )
    return defects
