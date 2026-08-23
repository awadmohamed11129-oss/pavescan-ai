"""Spatially match PaveScan route segments to City capital-works projects.

The join is deliberately conservative. A segment is only given a project's label
when most of its frames sit within a tight buffer of that project's geometry --
crossing a scheduled street at an intersection must not label the street you
were actually driving. Segments matching projects of conflicting classes (the
block boundary where a renewed stretch meets a scheduled one) are dropped rather
than guessed at.

Segmentation itself is NOT done here. `segments` and `chainage` arrive already
computed by src.reporting.segments, which owns that logic and is tested there.
"""

from __future__ import annotations

from itertools import pairwise

import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString, MultiLineString, Point

from src.validation.ground_truth import METRIC_CRS, GroundTruthClass

CONTROL = "CONTROL"

DEFAULT_BUFFER_M = 20.0
DEFAULT_MIN_COVERAGE = 0.5


def frames_to_points(coords: dict[str, tuple[float, float]]) -> gpd.GeoDataFrame:
    """Ordered {frame_file: (lat, lon)} -> point GeoDataFrame in METRIC_CRS.

    Frames without a complete fix are dropped; the OSD-OCR longitude path leaves
    gaps and a None cannot be placed on a map.
    """
    located = [
        (file, lat, lon)
        for file, (lat, lon) in coords.items()
        if lat is not None and lon is not None
    ]
    frame = gpd.GeoDataFrame(
        {"file": [f for f, _, _ in located]},
        geometry=[Point(lon, lat) for _, lat, lon in located],
        crs="EPSG:4326",
    )
    return frame.to_crs(METRIC_CRS)


# A scan stitches together clips that need not be contiguous. Joining every
# frame into one polyline draws straight lines across the city between clips,
# and those phantom edges match projects nobody drove past. Same threshold
# src.reporting.segments uses to refuse credit for a recording break.
DEFAULT_MAX_GAP_M = 50.0


def route_geometry(
    points: gpd.GeoDataFrame, max_gap_m: float = DEFAULT_MAX_GAP_M
) -> MultiLineString:
    """Driven route, split at recording breaks.

    Consecutive frames sit ~5 m apart; a jump past `max_gap_m` is the seam
    between two clips, not road that was driven. Returns one linestring per
    contiguous run so distance-to-route never measures against a seam.
    """
    if len(points) < 2:
        raise ValueError("need at least two located frames to build a route")
    xs = [(p.x, p.y) for p in points.geometry]
    runs: list[list[tuple[float, float]]] = [[xs[0]]]
    for prev, cur in pairwise(xs):
        gap = ((cur[0] - prev[0]) ** 2 + (cur[1] - prev[1]) ** 2) ** 0.5
        if gap > max_gap_m:
            runs.append([cur])
        else:
            runs[-1].append(cur)
    lines = [LineString(r) for r in runs if len(r) >= 2]
    if not lines:
        raise ValueError("no contiguous run of two or more located frames")
    return MultiLineString(lines)


def driven_length_m(route: MultiLineString) -> float:
    """Total driven distance, excluding recording breaks."""
    return float(route.length)


def match_projects_to_route(
    projects: gpd.GeoDataFrame,
    route: MultiLineString,
    buffer_m: float = DEFAULT_BUFFER_M,
) -> gpd.GeoDataFrame:
    """Projects whose geometry comes within `buffer_m` of the driven route."""
    return projects[projects.distance(route) <= buffer_m].copy()


def label_segments(
    segments: list[dict],
    chainage: dict[str, float],
    coords: dict[str, tuple[float, float]],
    projects: gpd.GeoDataFrame,
    buffer_m: float = DEFAULT_BUFFER_M,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
) -> pd.DataFrame:
    """Attach a ground-truth class to each PaveScan segment.

    segments: output of src.reporting.segments.segment_pci (start_m/end_m/pci/...)
    chainage: output of src.reporting.segments.build_chainage
    coords:   ordered {frame_file: (lat, lon)} for the same scan

    Returns one row per segment with gt_class, matched project, and coverage.
    """
    points = frames_to_points(coords)
    points["chainage_m"] = points["file"].map(chainage)
    points = points.dropna(subset=["chainage_m"])

    rows = []
    for segment in segments:
        start, end = segment["start_m"], segment["end_m"]
        # Half-open so a frame exactly on a boundary belongs to one segment only.
        in_segment = points[(points.chainage_m >= start) & (points.chainage_m < end)]
        row = {
            **{
                k: segment.get(k)
                for k in ("index", "start_m", "end_m", "pci", "n_defects")
            },
            "n_frames": len(in_segment),
            "gt_class": CONTROL,
            "project_id": None,
            "street": None,
            "coverage": 0.0,
        }
        if in_segment.empty:
            rows.append(row)
            continue

        best_by_class: dict[str, tuple[float, object, object]] = {}
        for _, project in projects.iterrows():
            within = in_segment.distance(project.geometry) <= buffer_m
            coverage = float(within.mean())
            if coverage < min_coverage:
                continue
            klass = project["gt_class"]
            if coverage > best_by_class.get(klass, (0.0, None, None))[0]:
                best_by_class[klass] = (
                    coverage,
                    project["project_id"],
                    project["street"],
                )

        # AMBIGUOUS projects carry no condition signal; ignore them unless they
        # are all that matched, in which case the segment is unusable anyway.
        usable = {
            k: v
            for k, v in best_by_class.items()
            if k != GroundTruthClass.AMBIGUOUS.value
        }
        if len(usable) > 1:
            row["gt_class"] = GroundTruthClass.AMBIGUOUS.value
            row["coverage"] = max(v[0] for v in usable.values())
        elif len(usable) == 1:
            klass, (coverage, project_id, street) = next(iter(usable.items()))
            row.update(
                gt_class=klass, coverage=coverage, project_id=project_id, street=street
            )
        elif best_by_class:
            row["gt_class"] = GroundTruthClass.AMBIGUOUS.value
            row["coverage"] = max(v[0] for v in best_by_class.values())
        rows.append(row)

    return pd.DataFrame(rows)
