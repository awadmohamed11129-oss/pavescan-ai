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
        best = max(indices, key=lambda i: sightings[i][4].get("confidence", 0.0))
        best_file, _, best_lat, best_lon, best_det = sightings[best]
        worst_sev = max(
            (sightings[i][4].get("severity", "low") for i in indices),
            key=lambda s: SEVERITY_RANK.get(s, 0),
        )
        worst_pri = max(
            (sightings[i][4].get("safety_priority", "routine") for i in indices),
            key=lambda p: PRIORITY_RANK.get(p, 0),
        )
        defects.append(
            {
                **best_det,
                "lat": best_lat,
                "lon": best_lon,
                "severity": worst_sev,
                "safety_priority": worst_pri,
                "n_sightings": len(indices),
                "best_frame": best_file,
                "members": [
                    {"frame": sightings[i][0], "det_index": sightings[i][1]}
                    for i in indices
                ],
            }
        )
    return defects
