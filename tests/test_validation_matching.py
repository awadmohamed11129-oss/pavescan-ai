import geopandas as gpd
import pytest
from shapely.geometry import LineString

from src.validation.ground_truth import METRIC_CRS, GroundTruthClass
from src.validation.matching import (
    CONTROL,
    driven_length_m,
    frames_to_points,
    label_segments,
    route_geometry,
)

RENEWED = GroundTruthClass.RENEWED.value
SCHEDULED = GroundTruthClass.SCHEDULED.value

# A quiet stretch of Scarborough; 0.0001 deg of latitude is ~11 m.
BASE_LAT = 43.7600
BASE_LON = -79.2600


def _straight_run(n: int, start_index: int = 0, lat: float = BASE_LAT) -> dict:
    """n frames marching east, ~8 m apart at this latitude."""
    return {
        f"f{start_index + i:03d}.jpg": (lat, BASE_LON + i * 0.0001) for i in range(n)
    }


def _chainage(coords: dict) -> dict:
    """Cumulative metres along the run, mirroring build_chainage's contract.

    Only located frames get an entry -- src.reporting.segments omits the rest.
    """
    points = frames_to_points(coords)
    chainage, distance, previous = {}, 0.0, None
    for file, geom in zip(points.file, points.geometry, strict=True):
        if previous is not None:
            step = ((geom.x - previous.x) ** 2 + (geom.y - previous.y) ** 2) ** 0.5
            if step <= 50.0:
                distance += step
        chainage[file] = distance
        previous = geom
    return chainage


def _projects(entries: list[tuple[str, list[tuple[float, float]]]]) -> gpd.GeoDataFrame:
    """entries: (gt_class, [(lat, lon), ...]) -> GeoDataFrame in METRIC_CRS."""
    return gpd.GeoDataFrame(
        {
            "gt_class": [c for c, _ in entries],
            "project_id": [f"p{i}" for i in range(len(entries))],
            "street": [f"STREET {i}" for i in range(len(entries))],
        },
        geometry=[LineString([(lon, lat) for lat, lon in pts]) for _, pts in entries],
        crs="EPSG:4326",
    ).to_crs(METRIC_CRS)


def test_route_splits_at_recording_breaks():
    # Two runs a long way apart: joining them would draw a line across the city.
    coords = {**_straight_run(5), **_straight_run(5, start_index=100, lat=43.79)}
    route = route_geometry(frames_to_points(coords))
    assert len(route.geoms) == 2


def test_driven_length_excludes_the_gap():
    near = frames_to_points(_straight_run(5))
    far = frames_to_points({**_straight_run(5), **_straight_run(5, 100, lat=43.79)})
    # The second scan adds a run of the same shape, so the driven total should
    # roughly double -- not jump by the kilometres between the two runs.
    assert driven_length_m(route_geometry(far)) == pytest.approx(
        2 * driven_length_m(route_geometry(near)), rel=0.05
    )


def test_route_needs_two_located_frames():
    with pytest.raises(ValueError, match="at least two"):
        route_geometry(frames_to_points(_straight_run(1)))


def test_frames_without_a_fix_are_dropped():
    coords = dict(_straight_run(3))
    coords["missing.jpg"] = (43.76, None)
    assert len(frames_to_points(coords)) == 3


def test_segment_takes_the_class_of_the_project_it_runs_along():
    coords = _straight_run(20)
    chainage = _chainage(coords)
    projects = _projects(
        [(SCHEDULED, [(BASE_LAT, BASE_LON), (BASE_LAT, BASE_LON + 0.0019)])]
    )
    segments = [{"index": 0, "start_m": 0.0, "end_m": 500.0, "pci": 40, "n_defects": 9}]

    labelled = label_segments(segments, chainage, coords, projects)
    assert labelled.loc[0, "gt_class"] == SCHEDULED
    assert labelled.loc[0, "project_id"] == "p0"
    assert labelled.loc[0, "coverage"] == pytest.approx(1.0)


def test_segment_with_no_project_is_a_control():
    coords = _straight_run(20)
    projects = _projects(
        [(SCHEDULED, [(43.7900, -79.2600), (43.7900, -79.2580)])]  # far away
    )
    segments = [{"index": 0, "start_m": 0.0, "end_m": 500.0, "pci": 88, "n_defects": 1}]

    labelled = label_segments(
        segments, chainage=_chainage(coords), coords=coords, projects=projects
    )
    assert labelled.loc[0, "gt_class"] == CONTROL
    assert labelled.loc[0, "project_id"] is None


def test_a_street_merely_crossed_does_not_label_the_street_driven():
    # A scheduled road cutting perpendicularly across the route touches only a
    # frame or two. Below min_coverage it must not claim the segment.
    coords = _straight_run(20)
    crossing = _projects(
        [
            (
                SCHEDULED,
                [
                    (BASE_LAT - 0.002, BASE_LON + 0.0010),
                    (BASE_LAT + 0.002, BASE_LON + 0.0010),
                ],
            )
        ]
    )
    segments = [{"index": 0, "start_m": 0.0, "end_m": 500.0, "pci": 70, "n_defects": 3}]

    labelled = label_segments(segments, _chainage(coords), coords, crossing)
    assert labelled.loc[0, "gt_class"] == CONTROL


def test_conflicting_classes_are_dropped_not_guessed():
    # Renewed and scheduled blocks both covering the segment: unusable.
    coords = _straight_run(20)
    projects = _projects(
        [
            (RENEWED, [(BASE_LAT, BASE_LON), (BASE_LAT, BASE_LON + 0.0019)]),
            (SCHEDULED, [(BASE_LAT, BASE_LON), (BASE_LAT, BASE_LON + 0.0019)]),
        ]
    )
    segments = [{"index": 0, "start_m": 0.0, "end_m": 500.0, "pci": 55, "n_defects": 4}]

    labelled = label_segments(segments, _chainage(coords), coords, projects)
    assert labelled.loc[0, "gt_class"] == GroundTruthClass.AMBIGUOUS.value


def test_segment_with_no_frames_is_reported_not_dropped():
    coords = _straight_run(20)
    segments = [
        {"index": 9, "start_m": 9000.0, "end_m": 9100.0, "pci": 100, "n_defects": 0}
    ]
    labelled = label_segments(segments, _chainage(coords), coords, _projects([]))
    assert len(labelled) == 1
    assert labelled.loc[0, "n_frames"] == 0
    assert labelled.loc[0, "gt_class"] == CONTROL


def test_frames_missing_from_chainage_are_ignored():
    # build_chainage omits unlocatable frames, so chainage keys are a subset of
    # coords keys. Mapping must not produce NaN rows.
    coords = _straight_run(20)
    chainage = _chainage(coords)
    for key in list(chainage)[:5]:
        del chainage[key]
    segments = [{"index": 0, "start_m": 0.0, "end_m": 500.0, "pci": 60, "n_defects": 2}]

    labelled = label_segments(segments, chainage, coords, _projects([]))
    assert labelled.loc[0, "n_frames"] == 15
