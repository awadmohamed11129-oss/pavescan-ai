"""Street map-matching: run splitting, caching, fail-open, and segment assembly.

The module talks to OpenStreetMap through osmnx, which is a runtime dependency
of the shipped app but is deliberately NOT installed in the shared dev venv --
two sibling lane sessions run their suites against that venv and adding a
package under them is not worth the coverage. So the tests come in two halves.

The first half needs no osmnx at all: it drives the pure geometry (run
splitting, bbox padding, cache keys), the cache orchestration and the
run-to-segment assembly through the two seams `_load_graph` and `_match_run`.
The second half is guarded by `importorskip` and exercises the real
`osmnx.distance.nearest_edges` against a hand-built three-street graph -- still
with no network, because the fetch seam is patched to hand back that graph.

Neither half ever touches Overpass.
"""

from __future__ import annotations

import math

import pytest

from src.mapping import streets
from src.mapping.streets import (
    DEFAULT_MAX_SNAP_M,
    EdgeHit,
    StreetMatch,
    bbox_key,
    group_by_street,
    match_frames,
    run_bbox,
    segments_by_street,
    split_runs,
)
from src.reporting.pci import DEFAULT_FRAME_SPACING_M, effective_route_len
from src.reporting.segments import build_chainage, network_pci, segment_pci

# Scarborough-ish, the same part of the world the demo scan drives through.
BASE_LAT = 43.7500
BASE_LON = -79.3000
# 0.000045 deg of latitude is ~5 m -- the scan's real frame spacing.
STEP_LAT = 0.000045


def _line(n: int, start_lat: float = BASE_LAT, lon: float = BASE_LON) -> dict:
    """n frames marching north at ~5 m spacing: {frame_file: (lat, lon)}."""
    return {f"f{i:05d}.jpg": (start_lat + i * STEP_LAT, lon) for i in range(n)}


def _two_clips(n_each: int = 30, jump_deg: float = 0.05) -> dict:
    """Two runs with a ~5.5 km jump between them no drive could have made.

    build_chainage credits the jump as 0 m, so on the chainage axis the second
    clip begins exactly where the first ended -- which is what makes every
    boundary here a tie rather than a gap.
    """
    coords = _line(n_each)
    coords.update(
        {
            f"b{i:05d}.jpg": (BASE_LAT + jump_deg + i * STEP_LAT, BASE_LON)
            for i in range(n_each)
        }
    )
    return coords


# --------------------------------------------------------------------------
# Pure geometry -- no osmnx
# --------------------------------------------------------------------------


def test_split_runs_keeps_one_contiguous_drive_whole():
    coords = _line(20)
    assert split_runs(coords) == [list(coords)]


def test_split_runs_splits_at_a_recording_break():
    """A clip seam is a jump, not driven road -- it must start a new run.

    Same 50 m rule build_chainage uses, so the two agree about what counts as
    continuous driving.
    """
    coords = dict(_line(10))
    far = {
        f"g{i:05d}.jpg": (BASE_LAT + 0.02 + i * STEP_LAT, BASE_LON) for i in range(10)
    }
    coords.update(far)

    runs = split_runs(coords)

    assert len(runs) == 2
    assert runs[0] == [f"f{i:05d}.jpg" for i in range(10)]
    assert runs[1] == [f"g{i:05d}.jpg" for i in range(10)]


def test_split_runs_ignores_frames_without_a_fix():
    """OSD-OCR gaps leave lon=None; those frames have no position to match."""
    coords = dict(_line(5))
    coords["f00005.jpg"] = (BASE_LAT, None)
    coords["f00006.jpg"] = (None, None)

    assert split_runs(coords) == [[f"f{i:05d}.jpg" for i in range(5)]]


def test_run_bbox_pads_the_extent_by_the_requested_metres():
    coords = _line(3)
    left, bottom, right, top = run_bbox(coords, list(coords), pad_m=100.0)

    lats = [lat for lat, _ in coords.values()]
    # 100 m of latitude is ~0.0009 deg; allow a little slack for the constant.
    assert bottom == pytest.approx(min(lats) - 100.0 / 111_320.0, abs=1e-6)
    assert top == pytest.approx(max(lats) + 100.0 / 111_320.0, abs=1e-6)
    # Longitude padding must widen with latitude, not use the naive constant.
    expected_lon_pad = 100.0 / (111_320.0 * math.cos(math.radians(BASE_LAT)))
    assert right - BASE_LON == pytest.approx(expected_lon_pad, abs=1e-6)
    assert BASE_LON - left == pytest.approx(expected_lon_pad, abs=1e-6)


def test_run_bbox_returns_left_bottom_right_top():
    """osmnx 2.x takes (left, bottom, right, top).

    Getting this order wrong silently fetches the wrong part of the planet, so
    pin it.
    """
    coords = _line(3)
    left, bottom, right, top = run_bbox(coords, list(coords))
    assert left < right
    assert bottom < top


def test_the_osm_cache_dir_does_not_depend_on_the_working_directory(
    monkeypatch, tmp_path
):
    """The six committed graphs have to be findable from anywhere.

    `Path("data/osm_cache")` resolved against the caller's cwd. That happened
    to be the repo root every time it was run locally, and is not on the box:
    smoke.sh never cd's, so the deploy missed the committed cache entirely and
    paid ~94 s of Overpass to end up with no streets at all.
    """
    monkeypatch.chdir(tmp_path)

    assert streets.DEFAULT_CACHE_DIR.is_absolute()
    assert list(streets.DEFAULT_CACHE_DIR.glob("*.graphml")), (
        "the committed demo graphs are not visible through DEFAULT_CACHE_DIR"
    )


def test_bbox_key_is_stable_and_filename_safe():
    bbox = (-79.3, 43.74, -79.29, 43.76)
    key = bbox_key(bbox)
    assert key == bbox_key(bbox)
    assert key.isalnum()
    assert 8 <= len(key) <= 32


def test_bbox_key_separates_different_boxes_and_network_types():
    a = (-79.3, 43.74, -79.29, 43.76)
    b = (-79.3, 43.74, -79.29, 43.77)
    assert bbox_key(a) != bbox_key(b)
    assert bbox_key(a) != bbox_key(a, network_type="all")


# --------------------------------------------------------------------------
# Cache orchestration -- the seams are patched, so no osmnx and no network
# --------------------------------------------------------------------------


def test_second_call_reads_the_cache_instead_of_fetching(monkeypatch, tmp_path):
    """Gate B1.3: one Overpass round trip per bbox, ever."""
    fetches = []
    reads = []
    written = {}

    def fake_fetch(bbox):
        fetches.append(bbox)
        return f"graph-for-{bbox}"

    def fake_write(graph, path):
        written[path] = graph
        path.write_text("graphml", encoding="utf-8")

    def fake_read(path):
        reads.append(path)
        return written[path]

    monkeypatch.setattr(streets, "_fetch_graph", fake_fetch)
    monkeypatch.setattr(streets, "_write_graph", fake_write)
    monkeypatch.setattr(streets, "_read_graph", fake_read)

    bbox = (-79.3, 43.74, -79.29, 43.76)
    first = streets._load_graph(bbox, tmp_path, allow_network=True)
    second = streets._load_graph(bbox, tmp_path, allow_network=True)

    assert first == second == f"graph-for-{bbox}"
    assert len(fetches) == 1, "the cache did not stop the second fetch"
    assert len(reads) == 1
    assert list(tmp_path.glob("*.graphml")) != []


def test_allow_network_false_never_fetches_on_a_cold_cache(monkeypatch, tmp_path):
    """The app must be able to demand cache-only and get a clean miss."""

    def boom(bbox):
        raise AssertionError("fetched despite allow_network=False")

    monkeypatch.setattr(streets, "_fetch_graph", boom)

    with pytest.raises(streets.StreetDataUnavailable):
        streets._load_graph(
            (-79.3, 43.74, -79.29, 43.76), tmp_path, allow_network=False
        )


# --------------------------------------------------------------------------
# Fail open -- gate B1.4
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "boom",
    [
        ImportError("No module named 'osmnx'"),
        OSError("Overpass timed out"),
        ValueError("empty graph"),
    ],
    ids=["osmnx-missing", "network-down", "garbage-response"],
)
def test_match_frames_fails_open_instead_of_raising(monkeypatch, boom):
    def explode(*args, **kwargs):
        raise boom

    monkeypatch.setattr(streets, "_load_graph", explode)

    coords = _line(6)
    matches = match_frames(coords)

    assert len(matches) == len(coords)
    assert [m.name for m in matches] == [None] * len(coords)
    assert [m.frame for m in matches] == list(coords)
    # The coordinates still come back, so a caller can fall back cleanly.
    assert matches[0].lat == pytest.approx(BASE_LAT)


def test_segments_by_street_returns_empty_when_nothing_matched(monkeypatch):
    """Empty list is the documented 'keep today's chainage labels' signal."""

    def explode(*args, **kwargs):
        raise ImportError("No module named 'osmnx'")

    monkeypatch.setattr(streets, "_load_graph", explode)

    scan = {"defects": [], "coords": _line(40)}
    assert segments_by_street(scan) == []


# --------------------------------------------------------------------------
# Run grouping -- pure, operates on already-built matches
# --------------------------------------------------------------------------


def _matches(coords, names):
    return [
        StreetMatch(
            frame=f,
            lat=coords[f][0],
            lon=coords[f][1],
            name=n,
            way_ids=(1,) if n else (),
            u=1 if n else None,
            v=2 if n else None,
            dist_m=1.0 if n else None,
        )
        for f, n in zip(coords, names)
    ]


def test_group_by_street_groups_consecutive_frames():
    coords = _line(20)
    names = ["Main St"] * 10 + ["Oak Ave"] * 10
    chainage = build_chainage(coords)

    runs = group_by_street(_matches(coords, names), chainage, min_run_m=0.0)

    assert [name for name, _ in runs] == ["Main St", "Oak Ave"]
    assert [len(frames) for _, frames in runs] == [10, 10]


def test_group_by_street_absorbs_a_single_frame_of_intersection_flicker():
    """One frame snapping to the cross street mid-block must not split the run.

    The data carries no heading, so a bearing filter is not available; a
    minimum run length is what stands in for it.
    """
    coords = _line(21)
    names = ["Main St"] * 10 + ["Cross Rd"] + ["Main St"] * 10
    chainage = build_chainage(coords)

    runs = group_by_street(_matches(coords, names), chainage, min_run_m=30.0)

    assert [name for name, _ in runs] == ["Main St"]
    assert len(runs[0][1]) == 21


def test_group_by_street_keeps_a_genuinely_long_street():
    coords = _line(30)
    names = ["Main St"] * 10 + ["Cross Rd"] * 10 + ["Main St"] * 10
    chainage = build_chainage(coords)

    runs = group_by_street(_matches(coords, names), chainage, min_run_m=30.0)

    assert [name for name, _ in runs] == ["Main St", "Cross Rd", "Main St"]


def test_group_by_street_drops_unmatched_frames():
    coords = _line(20)
    names = ["Main St"] * 10 + [None] * 10
    chainage = build_chainage(coords)

    runs = group_by_street(_matches(coords, names), chainage, min_run_m=0.0)

    assert [name for name, _ in runs] == ["Main St"]


def test_group_by_street_starts_a_new_row_at_a_clip_boundary():
    """A row is one street in one place, and two clips are two places.

    Grouping the whole match list as one sequence merges the street a clip
    ends on with the street the next clip opens on, however far apart they
    are. On the demo scan that produced "Sheppard Ave E 883-1909 m", a single
    row with 891 undriven metres inside it under one PCI.
    """
    coords = _two_clips(n_each=10)
    names = ["Main St"] * 20  # the same street name in both clips
    chainage = build_chainage(coords)

    runs = group_by_street(_matches(coords, names), chainage, min_run_m=0.0)

    assert [name for name, _ in runs] == ["Main St", "Main St"]
    assert [f.frame for f in runs[0][1]] == [f for f in coords if f.startswith("f")]


def test_group_by_street_never_absorbs_a_short_run_across_a_clip_boundary():
    """The demo bug: three frames of Kennedy, after a 2.7 km jump, on Lawrence.

    A run under `min_run_m` is intersection flicker and belongs to its
    neighbour -- but only to a neighbour on the same stretch of road. Across a
    seam the "neighbour" is somewhere else entirely, and absorbing into it puts
    a work order on the wrong street.
    """
    coords = _two_clips(n_each=10)
    names = ["Lawrence Ave"] * 10 + ["Kennedy Rd"] * 3 + ["Ellesmere Rd"] * 7
    chainage = build_chainage(coords)

    runs = group_by_street(_matches(coords, names), chainage, min_run_m=30.0)

    lawrence = [frames for name, frames in runs if name == "Lawrence Ave"]
    assert len(lawrence) == 1
    assert all(m.frame.startswith("f") for m in lawrence[0])


# --------------------------------------------------------------------------
# Segment assembly -- the PCI must come from the existing scorer, unchanged
# --------------------------------------------------------------------------


def _patch_matcher(monkeypatch, names_by_index):
    """Pretend osmnx matched frame i to names_by_index[i]."""

    monkeypatch.setattr(streets, "_load_graph", lambda *a, **k: "graph")

    def fake_match(graph, lats, lons, max_snap_m):
        return [
            EdgeHit(
                name=names_by_index[i], way_ids=(100 + i,), u=i, v=i + 1, dist_m=2.0
            )
            if names_by_index[i]
            else None
            for i in range(len(lats))
        ]

    monkeypatch.setattr(streets, "_match_run", fake_match)


def test_street_segments_tile_the_route_without_gaps(monkeypatch):
    coords = _line(60)
    names = ["Main St"] * 30 + ["Oak Ave"] * 30
    _patch_matcher(monkeypatch, names)

    segs = segments_by_street({"defects": [], "coords": coords})

    assert [s.name for s in segs] == ["Main St", "Oak Ave"]
    # Contiguous: each segment starts where the previous one ended.
    assert segs[0].start_m == pytest.approx(0.0)
    assert segs[1].start_m == pytest.approx(segs[0].end_m)
    # The route ends where the Report's own scorer says it ends, so the two
    # partitions cover exactly the same interval.
    chainage = build_chainage(coords)
    route_len = effective_route_len(max(chainage.values()), DEFAULT_FRAME_SPACING_M)
    assert segs[-1].end_m == pytest.approx(route_len)


def test_street_segments_are_cut_at_every_clip_boundary(monkeypatch):
    """One street driven in two clips is two rows, each labelled with its range.

    A row that spans the seam claims metres nobody drove: on the demo scan
    Sheppard Ave E carried 891 undriven metres inside one PCI.
    """
    coords = _two_clips(n_each=30)
    _patch_matcher(monkeypatch, ["Main St"] * 30)

    segs = segments_by_street({"defects": [], "coords": coords})

    chainage = build_chainage(coords)
    seam = chainage["f00029.jpg"]
    assert [s.name for s in segs] == ["Main St", "Main St"]
    assert segs[0].end_m == pytest.approx(seam)
    assert segs[1].start_m == pytest.approx(seam)


def test_street_segments_carry_node_ids_and_way_ids(monkeypatch):
    coords = _line(40)
    names = ["Main St"] * 20 + ["Oak Ave"] * 20
    _patch_matcher(monkeypatch, names)

    segs = segments_by_street({"defects": [], "coords": coords})

    main = segs[0]
    assert main.from_node == 0
    assert main.to_node == 20
    assert 100 in main.way_ids
    assert main.length_m > 0


def test_street_pci_is_the_same_scorer_the_report_already_uses(monkeypatch):
    """The network average must not move just because the boundaries did.

    Street runs and 100 m segments partition the same route and read the same
    fixed sample-unit grid, so their length-weighted means agree.
    """
    coords = _line(200)
    names = ["Main St"] * 100 + ["Oak Ave"] * 100
    _patch_matcher(monkeypatch, names)

    frames = list(coords)
    defects = [
        {
            "best_frame": frames[i],
            "lat": coords[frames[i]][0],
            "lon": coords[frames[i]][1],
            "class_name": "Alligator_Crack",
            "severity": "high",
            "area_pixels": 40000,
        }
        for i in range(0, 200, 7)
    ]
    scan = {"defects": defects, "coords": coords}

    street_segs = segments_by_street(scan)
    assert street_segs, "expected street segments for a fully matched route"

    as_dicts = [
        {
            "length_m": s.length_m,
            "pci": s.pci,
            "pci_exact": s.pci_exact,
            "method": "density",
        }
        for s in street_segs
    ]
    by_street, _, _ = network_pci(as_dicts)
    by_chainage, _, _ = network_pci(segment_pci(defects, coords))

    assert by_street == by_chainage


def _unmatched_opening(monkeypatch, n=30, n_unmatched=2):
    """A clip whose first frames matched no street at all."""
    coords = _line(n)
    _patch_matcher(monkeypatch, [None] * n_unmatched + ["Main St"] * (n - n_unmatched))
    return coords


def test_defects_before_a_clips_first_matched_street_still_reach_a_row(monkeypatch):
    """Rows partition each clip end to end, so nothing can fall outside them.

    The trailing rule -- an unmatched stretch is carried by the row before it
    -- has no counterpart at the start of a clip, where there is no row
    before. Without one, a defect on those opening frames belongs to no street
    and quietly leaves the street table.
    """
    coords = _unmatched_opening(monkeypatch)
    frames = list(coords)
    defects = [
        {
            "best_frame": frames[i],
            "lat": coords[frames[i]][0],
            "lon": coords[frames[i]][1],
            "class_name": "Pothole",
            "severity": "medium",
            "area_pixels": 9000,
        }
        for i in (0, 1, 10)
    ]

    segs = segments_by_street({"defects": defects, "coords": coords})

    assert sum(s.n_defects for s in segs) == len(defects)
    assert segs[0].start_m == pytest.approx(0.0)


def test_an_unmatched_opening_does_not_move_the_network_average(monkeypatch):
    """Carrying those metres must not break the equality the module rests on."""
    coords = _unmatched_opening(monkeypatch)
    frames = list(coords)
    defects = [
        {
            "best_frame": frames[i],
            "lat": coords[frames[i]][0],
            "lon": coords[frames[i]][1],
            "class_name": "Alligator_Crack",
            "severity": "high",
            "area_pixels": 40000,
        }
        for i in range(0, 30, 4)
    ]

    segs = segments_by_street({"defects": defects, "coords": coords})
    as_dicts = [
        {
            "length_m": s.length_m,
            "pci": s.pci,
            "pci_exact": s.pci_exact,
            "method": "density",
        }
        for s in segs
    ]

    assert network_pci(as_dicts)[0] == network_pci(segment_pci(defects, coords))[0]


def test_a_clip_where_nothing_matched_contributes_no_row(monkeypatch):
    """Which is why the table's caption stops short of "sums to the route".

    Rows partition each clip a street was matched in, end to end. A clip where
    the matcher returned nothing -- no coverage in OSM, or a fail-open after a
    dead Overpass -- has no first row to reach back and no last row to reach
    forward, so its metres are simply absent from the table. Claiming the row
    lengths add up to the whole driven route would be false exactly then.
    """
    coords = _two_clips(n_each=30)
    # _patch_matcher indexes by position WITHIN a run, and the matcher is
    # called once per run, so a flat list cannot say "this clip matched
    # nothing". Keying off latitude can: the second clip is 0.05 deg north.
    monkeypatch.setattr(streets, "_load_graph", lambda *a, **k: "graph")
    monkeypatch.setattr(
        streets,
        "_match_run",
        lambda graph, lats, lons, max_snap_m: [
            EdgeHit(name="Main St", way_ids=(100,), u=0, v=1, dist_m=2.0)
            if lat < BASE_LAT + 0.01
            else None
            for lat in lats
        ],
    )

    segs = segments_by_street({"defects": [], "coords": coords})

    chainage = build_chainage(coords)
    seam = chainage["f00029.jpg"]
    route_len = effective_route_len(max(chainage.values()), DEFAULT_FRAME_SPACING_M)

    assert [s.name for s in segs] == ["Main St"]
    assert segs[0].start_m == pytest.approx(0.0)
    # The row stops at the seam and the second clip's metres are unaccounted
    # for -- roughly half the route, and the whole point of the caveat.
    assert segs[0].end_m == pytest.approx(seam)
    assert sum(s.length_m for s in segs) < route_len


def test_a_defect_on_the_last_frame_of_a_clip_is_counted_by_that_clips_row(
    monkeypatch,
):
    """Nothing may fall between two rows because it sat exactly on the seam.

    A row ends where its clip ends, and `start <= pos < end` then drops the
    defect photographed on that final frame -- the next clip's row will not
    take it either, because the frame is not from that clip. On the demo scan
    two of 377 vanished this way, and the 377th sat on the route's own end.
    """
    coords = _two_clips(n_each=30)
    _patch_matcher(monkeypatch, ["Main St"] * 30)
    seam_frame = "f00029.jpg"
    defects = [
        {
            "best_frame": seam_frame,
            "lat": coords[seam_frame][0],
            "lon": coords[seam_frame][1],
            "class_name": "Pothole",
            "severity": "medium",
            "area_pixels": 9000,
        }
    ]

    segs = segments_by_street({"defects": defects, "coords": coords})

    assert [s.n_defects for s in segs] == [1, 0]


def test_street_segment_defect_counts_add_up_across_a_clip_boundary(monkeypatch):
    """Every placed defect lands in exactly one row, seam frames included."""
    coords = _two_clips(n_each=30)
    _patch_matcher(monkeypatch, ["Main St"] * 30)
    frames = list(coords)
    defects = [
        {
            "best_frame": frames[i],
            "lat": coords[frames[i]][0],
            "lon": coords[frames[i]][1],
            "class_name": "Pothole",
            "severity": "medium",
            "area_pixels": 9000,
        }
        for i in range(0, 60, 3)
    ]

    segs = segments_by_street({"defects": defects, "coords": coords})

    assert sum(s.n_defects for s in segs) == len(defects)


def test_street_segment_defect_counts_add_up_to_the_placed_defects(monkeypatch):
    coords = _line(100)
    names = ["Main St"] * 50 + ["Oak Ave"] * 50
    _patch_matcher(monkeypatch, names)

    frames = list(coords)
    defects = [
        {
            "best_frame": frames[i],
            "lat": coords[frames[i]][0],
            "lon": coords[frames[i]][1],
            "class_name": "Pothole",
            "severity": "medium",
            "area_pixels": 9000,
        }
        for i in range(0, 100, 5)
    ]

    segs = segments_by_street({"defects": defects, "coords": coords})

    assert sum(s.n_defects for s in segs) == len(defects)


# --------------------------------------------------------------------------
# The real osmnx matcher -- still no network, the fetch seam hands over a
# hand-built graph
# --------------------------------------------------------------------------


@pytest.fixture
def three_street_graph():
    """Two east-west streets and one north-south street joining them.

    Main St  y=43.7500, x from -79.3000 to -79.2900
    Elm Rd   y=43.7600, x from -79.3000 to -79.2900
    Oak Ave  x=-79.2950, y from 43.7500 to 43.7600
    """
    nx = pytest.importorskip("networkx")
    g = nx.MultiDiGraph(crs="EPSG:4326")
    nodes = {
        1: (-79.3000, 43.7500),
        2: (-79.2900, 43.7500),
        3: (-79.3000, 43.7600),
        4: (-79.2900, 43.7600),
        5: (-79.2950, 43.7500),
        6: (-79.2950, 43.7600),
    }
    for n, (x, y) in nodes.items():
        g.add_node(n, x=x, y=y)
    g.add_edge(1, 2, 0, osmid=1001, name="Main St", length=805.0)
    g.add_edge(3, 4, 0, osmid=1002, name="Elm Rd", length=805.0)
    g.add_edge(5, 6, 0, osmid=1003, name="Oak Ave", length=1112.0)
    return g


def test_real_matcher_puts_each_point_on_the_right_street(three_street_graph):
    pytest.importorskip("osmnx")

    # A point a few metres off each street's centreline.
    lats = [43.75002, 43.76002, 43.7550]
    lons = [-79.2960, -79.2960, -79.29498]

    hits = streets._match_run(three_street_graph, lats, lons, DEFAULT_MAX_SNAP_M)

    assert [h.name for h in hits] == ["Main St", "Elm Rd", "Oak Ave"]
    assert [h.way_ids for h in hits] == [(1001,), (1002,), (1003,)]
    assert all(h.dist_m is not None and h.dist_m < DEFAULT_MAX_SNAP_M for h in hits)


def test_real_matcher_rejects_a_point_too_far_from_any_street(three_street_graph):
    pytest.importorskip("osmnx")

    # ~1 km north of Elm Rd, nowhere near the little grid.
    hits = streets._match_run(three_street_graph, [43.7700], [-79.2950], 25.0)

    assert hits == [None]


def test_graphml_round_trip_keeps_names_and_way_ids(three_street_graph, tmp_path):
    pytest.importorskip("osmnx")

    path = tmp_path / "grid.graphml"
    streets._write_graph(three_street_graph, path)
    reloaded = streets._read_graph(path)

    names = {d.get("name") for _, _, d in reloaded.edges(data=True)}
    assert names == {"Main St", "Elm Rd", "Oak Ave"}
    hits = streets._match_run(reloaded, [43.75002], [-79.2960], DEFAULT_MAX_SNAP_M)
    assert hits[0].name == "Main St"
    assert hits[0].way_ids == (1001,)


def test_match_frames_end_to_end_over_the_real_matcher(
    monkeypatch, three_street_graph, tmp_path
):
    """Everything real except the Overpass call."""
    pytest.importorskip("osmnx")

    monkeypatch.setattr(streets, "_fetch_graph", lambda bbox: three_street_graph)

    coords = {f"f{i:05d}.jpg": (43.75001, -79.2990 + i * 0.0002) for i in range(20)}
    matches = match_frames(coords, cache_dir=tmp_path)

    assert {m.name for m in matches} == {"Main St"}
    assert all(m.u is not None and m.v is not None for m in matches)
    # And the fetch was cached on the way through.
    assert list(tmp_path.glob("*.graphml")) != []


# --------------------------------------------------------------------------
# Reading a finished segment list -- pure, no osmnx, no network
# --------------------------------------------------------------------------


def _seg(name, start_m, end_m, frames=(), pci=80):
    """A StreetSegment with only the fields these helpers read."""
    rating, color = None, None
    return streets.StreetSegment(
        name=name,
        from_node=None,
        to_node=None,
        way_ids=(),
        length_m=end_m - start_m,
        pci=pci,
        pci_exact=float(pci),
        rating=rating,
        color=color,
        n_defects=0,
        start_m=start_m,
        end_m=end_m,
        frames=tuple(frames),
    )


def test_street_by_frame_names_every_frame_a_segment_claims():
    segs = [
        _seg("Main St", 0, 100, frames=("a.jpg", "b.jpg")),
        _seg("Oak Ave", 100, 200, frames=("c.jpg",)),
    ]

    assert streets.street_by_frame(segs) == {
        "a.jpg": "Main St",
        "b.jpg": "Main St",
        "c.jpg": "Oak Ave",
    }


def test_street_by_frame_is_empty_when_nothing_matched():
    """`[]` is the documented fail-open signal; it must not become a KeyError."""
    assert streets.street_by_frame([]) == {}


def test_label_for_span_picks_the_street_covering_most_of_it():
    """Max overlap, not midpoint.

    A 100 m reporting segment can straddle an intersection. Its midpoint can
    sit on the shorter of the two streets it touches, which would label the
    whole segment after the street it barely enters.
    """
    segs = [_seg("Main St", 0, 140), _seg("Oak Ave", 140, 400)]

    # 100-200 carries 40 m of Main and 60 m of Oak.
    assert streets.label_for_span(segs, 100, 200) == "Oak Ave"
    assert streets.label_for_span(segs, 0, 100) == "Main St"


def test_label_for_span_prefers_the_longer_overlap_over_the_midpoint():
    segs = [_seg("Main St", 0, 55), _seg("Oak Ave", 55, 400)]

    # 40-140 carries 15 m of Main and 85 m of Oak.
    assert streets.label_for_span(segs, 40, 140) == "Oak Ave"
    # 0-60: 55 m Main, 5 m Oak -> Main, even though the span ends on Oak.
    assert streets.label_for_span(segs, 0, 60) == "Main St"


def test_label_for_span_returns_none_when_the_span_touches_no_street():
    segs = [_seg("Main St", 0, 100)]

    assert streets.label_for_span(segs, 500, 600) is None
    # Touching end-to-end is not overlap -- a zero-width intersection would
    # otherwise name a segment after the street it merely abuts.
    assert streets.label_for_span(segs, 100, 200) is None
    assert streets.label_for_span([], 0, 100) is None
