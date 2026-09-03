"""Tests for per-segment PCI (video scans) — fixes network-PCI saturation at scale.

These call ``segment_pci`` without ``method=``, so they grade whichever scorer
is the default -- density since the flip. That is deliberate: they assert
segmentation mechanics (segment counts, defect placement, chainage, start/end
metres) which hold for both scorers, and riding the default keeps them testing
the path the app actually takes. Pinning them to legacy would leave the shipped
path untested. Tests that grade one specific scorer pass ``method=`` explicitly
and live in ``test_pci_density.py``.
"""

import itertools

import pytest

from src.reporting.generator import compute_pci_score, generate_report_html
from src.reporting.segments import (
    build_chainage,
    network_pci,
    segment_pci,
    unplaceable_defects,
)

# ~1 deg latitude = 111,320 m; frames every 50 m heading due north.
_M_PER_DEG_LAT = 111320.0


def _coords(n_frames, spacing_m=50.0):
    return {
        f"frame_{i:06d}.jpg": (43.0 + i * spacing_m / _M_PER_DEG_LAT, -79.0)
        for i in range(n_frames)
    }


def _defect(best_frame, class_name="Pothole", severity="medium", **extra):
    return {
        "class_name": class_name,
        "confidence": 0.8,
        "bbox": [0.0, 0.0, 10.0, 10.0],
        "severity": severity,
        "safety_priority": "urgent",
        "best_frame": best_frame,
        "lat": 43.0,
        "lon": -79.0,
        **extra,
    }


def test_chainage_accumulates_along_route():
    chainage = build_chainage(_coords(5))
    assert chainage["frame_000000.jpg"] == 0.0
    assert abs(chainage["frame_000002.jpg"] - 100.0) < 2.0
    assert abs(chainage["frame_000004.jpg"] - 200.0) < 2.0


def test_defects_land_in_their_segments_and_clean_segment_scores_100():
    coords = _coords(7)  # 300 m route -> 3 segments of 100 m
    defects = [
        _defect("frame_000000.jpg"),  # ~0 m   -> segment 0
        _defect("frame_000005.jpg"),  # ~250 m -> segment 2
    ]
    segments = segment_pci(defects, coords, segment_len_m=100.0)

    assert len(segments) == 3
    assert [s["n_defects"] for s in segments] == [1, 0, 1]
    assert segments[1]["pci"] == 100
    assert segments[0]["pci"] < 100
    assert segments[0]["start_m"] == 0.0
    assert abs(segments[2]["end_m"] - 300.0) < 5.0


def test_network_pci_no_longer_saturates_to_zero():
    # 40 medium potholes spread over a 2 km drive: the old network-wide score
    # slams to 0; per-segment scoring keeps each 100 m segment reasonable.
    coords = _coords(41)  # 2000 m
    defects = [_defect(f"frame_{i:06d}.jpg") for i in range(40)]

    old_score, _, _ = compute_pci_score(defects)
    segments = segment_pci(defects, coords, segment_len_m=100.0)
    net_score, _, _ = network_pci(segments)

    assert old_score == 0
    assert net_score >= 50


def test_clip_gap_is_not_counted_as_road():
    # Two clips of the same scan recorded 5 km apart: the jump between them is
    # a recording break, not driven road — it must not create phantom
    # perfect-PCI segments (found live: 3.5 km drive -> 25.2 km chainage).
    clip_a = _coords(3)  # 0, 50, 100 m
    clip_b = {
        f"b_{i}.jpg": (43.0 + (5000.0 + i * 50.0) / _M_PER_DEG_LAT, -79.0)
        for i in range(3)
    }
    coords = {**clip_a, **clip_b}

    chainage = build_chainage(coords)
    assert abs(chainage["b_2.jpg"] - 200.0) < 3.0  # 100 m + stitched break + 100 m

    # b_0 stitches onto clip A's end chainage (~100 m); b_1 sits mid-segment-2.
    defects = [_defect("frame_000000.jpg"), _defect("b_1.jpg")]
    segments = segment_pci(defects, coords, segment_len_m=100.0)
    assert len(segments) == 2  # not ~51
    assert [s["n_defects"] for s in segments] == [1, 1]


def test_network_pci_is_length_weighted():
    segments = [
        {"pci": 100, "length_m": 100.0},
        {"pci": 0, "length_m": 20.0},
    ]
    score, rating, color = network_pci(segments)
    assert score == 83  # 100*100/120
    assert rating
    assert color.startswith("#")


def test_network_pci_empty_is_100():
    score, rating, _ = network_pci([])
    assert score == 100
    assert rating == "Good"


def test_missing_best_frame_falls_back_to_nearest_coord():
    coords = _coords(7)  # 300 m
    lat_150m = 43.0 + 150.0 / _M_PER_DEG_LAT
    defects = [_defect("not_a_frame.jpg", lat=lat_150m, lon=-79.0)]

    segments = segment_pci(defects, coords, segment_len_m=100.0)
    assert [s["n_defects"] for s in segments] == [0, 1, 0]


def test_single_frame_route_still_scores():
    coords = _coords(1)
    defects = [_defect("frame_000000.jpg")]
    segments = segment_pci(defects, coords, segment_len_m=100.0)
    assert len(segments) == 1
    assert segments[0]["n_defects"] == 1
    score, _, _ = network_pci(segments)
    assert 0 <= score < 100


# --- report wiring ---

_PROJECT_INFO = {"project_name": "T", "inspector_name": "I", "notes": ""}


def _frame_results():
    return [
        {
            "filename": f"frame_{i:06d}.jpg",
            "result": {"detections": [dict(_defect(f"frame_{i:06d}.jpg"))]},
        }
        for i in range(3)
    ]


def test_report_pci_override_and_segment_table():
    coords = _coords(7)
    defects = [_defect("frame_000000.jpg")]
    segments = segment_pci(defects, coords, segment_len_m=100.0)
    score, rating, color = network_pci(segments)

    html = generate_report_html(
        _frame_results(),
        None,
        _PROJECT_INFO,
        detections_override=defects,
        pci_override=(score, rating, color),
        segments=segments,
    )
    assert f">{score}<" in html
    assert "Segment PCI" in html
    assert "Network PCI" in html


def test_report_without_segments_does_not_score_a_pci():
    """Rewritten in B-Phase 7. It used to pin the opposite behaviour.

    Without segments there is no route, and the report used to fall back to
    `compute_pci_score` -- the network-wide deduct scorer that saturates, and
    the origin of the dead "PCI 68" figure -- and print its answer as the
    document's headline over a handful of images. A PCI is a length-weighted
    property of a surveyed route; a few photos are not one. The section now
    says it is not scored and why.
    """
    html = generate_report_html(_frame_results(), None, _PROJECT_INFO)

    assert "Segment PCI" not in html
    assert "Not scored" in html
    assert "ASTM D6433 type-weighted deduct values" not in html
    # The headline block itself must be gone, not merely empty.
    assert '<div class="pci-score">' not in html


def test_build_chainage_omits_frames_without_longitude():
    """Frames with no fix get NO chainage entry — they have no known position.

    Located frames still measure from the last real fix (20 m apart here, so
    the 40 m stitch stays inside DEFAULT_MAX_GAP_M).
    """
    coords = {
        "frame_000000.jpg": (43.0, -79.0),
        "frame_000001.jpg": (43.0 + 20.0 / _M_PER_DEG_LAT, None),
        "frame_000002.jpg": (43.0 + 40.0 / _M_PER_DEG_LAT, -79.0),
    }
    chainage = build_chainage(coords)
    assert "frame_000001.jpg" not in chainage
    assert chainage["frame_000000.jpg"] == 0.0
    assert chainage["frame_000002.jpg"] == pytest.approx(40.0, abs=1.0)


def test_build_chainage_all_frames_without_longitude():
    """A scan that never recovered longitude yields no chainage, not a crash."""
    coords = {f"frame_{i:06d}.jpg": (43.0, None) for i in range(3)}
    assert build_chainage(coords) == {}
    assert segment_pci([], coords, 100.0) == []


def test_unlocatable_defects_are_excluded_not_piled_into_one_segment():
    """A defect with no fix belongs to no segment; inventing one skews the average."""
    coords = _coords(6)  # 6 frames, 50 m apart, all located
    coords["frame_ghost.jpg"] = (43.0, None)
    located = [
        {
            "class_name": "D40",
            "severity": "high",
            "area_pixels": 900,
            "best_frame": "frame_000001.jpg",
            "lat": 43.0,
            "lon": -79.0,
        }
    ]
    ghost = [
        {
            "class_name": "D40",
            "severity": "high",
            "area_pixels": 900,
            "best_frame": "frame_ghost.jpg",
            "lat": None,
            "lon": None,
        }
        for _ in range(40)
    ]
    segs = segment_pci(located + ghost, coords, 100.0)
    assert sum(s["n_defects"] for s in segs) == 1
    assert unplaceable_defects(located + ghost, coords) == 40
    # the 40 ghosts must not create a wrecked segment
    assert max(s["n_defects"] for s in segs) == 1


def test_fully_located_scan_is_unaffected_by_the_guard():
    coords = _coords(6)
    defects = [
        {
            "class_name": "D40",
            "severity": "low",
            "area_pixels": 500,
            "best_frame": f,
            "lat": None,
            "lon": None,
        }
        for f in list(coords)[:4]
    ]
    segs = segment_pci(defects, coords, 100.0)
    assert sum(s["n_defects"] for s in segs) == 4
    assert unplaceable_defects(defects, coords) == 0


# --------------------------------------------------------------------------
# condition_bands -- how much of the surveyed road sits in each rating band
# --------------------------------------------------------------------------


def _rated(rating, length_m):
    return {"rating": rating, "length_m": length_m}


def test_condition_bands_shares_add_up_to_the_whole_survey():
    from src.reporting.segments import condition_bands

    bands = condition_bands(
        [_rated("Good", 300.0), _rated("Fair", 100.0), _rated("Good", 100.0)]
    )

    assert {b["rating"]: b["length_m"] for b in bands} == {"Good": 400.0, "Fair": 100.0}
    assert sum(b["share_pct"] for b in bands) == pytest.approx(100.0)
    assert [b["share_pct"] for b in bands] == pytest.approx([20.0, 80.0])


def test_condition_bands_are_ordered_worst_first():
    """An asset-management summary leads with the road that needs money."""
    from src.reporting.segments import condition_bands

    bands = condition_bands(
        [
            _rated("Good", 100.0),
            _rated("Failed", 100.0),
            _rated("Satisfactory", 100.0),
            _rated("Poor", 100.0),
        ]
    )

    assert [b["rating"] for b in bands] == ["Failed", "Poor", "Satisfactory", "Good"]


def test_condition_bands_omits_bands_no_segment_landed_in():
    from src.reporting.segments import condition_bands

    bands = condition_bands([_rated("Good", 500.0)])

    assert [b["rating"] for b in bands] == ["Good"]
    assert bands[0]["share_pct"] == pytest.approx(100.0)


def test_condition_bands_is_empty_when_there_is_nothing_to_survey():
    from src.reporting.segments import condition_bands

    assert condition_bands([]) == []
    assert condition_bands([_rated("Good", 0.0)]) == []
    # A segment the scorer could not rate contributes no length to any band.
    assert condition_bands([_rated(None, 100.0)]) == []


def test_condition_bands_reads_the_real_scorers_output():
    """Not a hand-built fixture: the shape segment_pci actually returns."""
    from src.reporting.segments import condition_bands

    coords = _coords(40)
    segs = segment_pci([], coords, 100.0)
    bands = condition_bands(segs)

    assert bands
    assert sum(b["share_pct"] for b in bands) == pytest.approx(100.0)
    assert sum(b["length_m"] for b in bands) == pytest.approx(
        sum(s["length_m"] for s in segs)
    )


# --------------------------------------------------------------------------
# Segments break at clip boundaries
# --------------------------------------------------------------------------
#
# build_chainage credits a recording break as 0 m, so the chainage axis is a
# concatenation: the next clip's first frame sits exactly where the previous
# clip's last frame ended. Laying a 100 m grid blind across that axis puts a
# segment across the seam, and on the demo scan one such segment averaged two
# places 10 km apart under a single PCI. Reported by Lane V, 2026-08-28.


# ~0.000045 deg of latitude is ~5 m, the scan's real frame spacing. It has to
# stay well under DEFAULT_MAX_GAP_M or every frame is its own run -- which is
# what the first draft of this fixture did at 50.04 m a step.
_STEP_LAT = 0.000045


def _two_clips(n_each=40, jump_deg=0.05):
    """Two runs of frames with a jump between them no drive could have made."""
    coords = {f"a{i:03d}.jpg": (43.75 + i * _STEP_LAT, -79.30) for i in range(n_each)}
    coords.update(
        {
            f"b{i:03d}.jpg": (43.75 + jump_deg + i * _STEP_LAT, -79.30)
            for i in range(n_each)
        }
    )
    return coords


def test_run_bounds_finds_the_seam_between_two_clips():
    from src.reporting.segments import run_bounds

    coords = _two_clips()
    runs = run_bounds(coords)

    assert len(runs) == 2
    # They abut: the gap is credited 0 m, so run 2 starts where run 1 ended.
    assert runs[0][1] == pytest.approx(runs[1][0])
    assert runs[0][0] == pytest.approx(0.0)


def test_run_bounds_is_one_run_for_one_continuous_drive():
    from src.reporting.segments import run_bounds

    runs = run_bounds(_coords(30))

    assert len(runs) == 1


def test_no_segment_straddles_a_clip_boundary():
    """The defect itself: a segment must describe one stretch of road."""
    from src.reporting.segments import run_bounds

    coords = _two_clips()
    seam = run_bounds(coords)[0][1]

    segs = segment_pci([], coords, 100.0)

    straddling = [s for s in segs if s["start_m"] < seam < s["end_m"]]
    assert not straddling, straddling


def test_a_defect_on_the_last_frame_of_a_clip_stays_in_that_clip():
    """The seam tie: two places share one metre mark, and one frame owns it.

    `start <= pos < end` hands the shared mark to the LATER segment, so a
    defect photographed at the end of one clip was credited to the start of
    the next -- on the demo scan, to a street kilometres away.
    """
    coords = _two_clips()
    seam = build_chainage(coords)["a039.jpg"]

    segs = segment_pci([_defect("a039.jpg")], coords, 100.0)

    holder = next(s for s in segs if s["n_defects"])
    assert holder["end_m"] == pytest.approx(seam)
    assert holder["start_m"] < seam


def test_a_defect_on_the_first_frame_of_a_clip_stays_in_that_clip():
    """The other half of the tie: the later clip keeps its own first frame."""
    coords = _two_clips()
    seam = build_chainage(coords)["b000.jpg"]

    segs = segment_pci([_defect("b000.jpg")], coords, 100.0)

    holder = next(s for s in segs if s["n_defects"])
    assert holder["start_m"] == pytest.approx(seam)


def test_a_clip_boundary_starts_a_new_segment_exactly_there():
    from src.reporting.segments import run_bounds

    coords = _two_clips()
    seam = run_bounds(coords)[0][1]

    segs = segment_pci([], coords, 100.0)

    assert any(s["start_m"] == pytest.approx(seam) for s in segs)
    # The run's last segment is whatever remained of it, not a padded 100 m.
    remainder = next(s for s in segs if s["end_m"] == pytest.approx(seam))
    assert remainder["length_m"] < 100.0


def test_breaking_at_clip_boundaries_leaves_the_network_average_alone():
    """The property the density scorer exists for.

    Its segment score is the overlap-weighted mean of a fixed sample-unit grid,
    so a length-weighted average over any partition of the same interval is the
    same number. Where the cuts fall cannot move the headline -- which is what
    makes fixing the cut safe to ship.
    """
    coords = _two_clips()
    defects = [
        {
            "class_name": "D40",
            "severity": "high",
            "area_pixels": 4000,
            "best_frame": f,
        }
        for f in list(coords)[::3]
    ]

    segs = segment_pci(defects, coords, 100.0)
    assert network_pci(segs)[0] == network_pci(segment_pci(defects, coords, 50.0))[0]


def test_segments_still_tile_the_whole_route_without_gaps():
    coords = _two_clips()
    segs = segment_pci([], coords, 100.0)

    for prev, nxt in itertools.pairwise(segs):
        assert nxt["start_m"] == pytest.approx(prev["end_m"])
    assert segs[0]["start_m"] == pytest.approx(0.0)


def test_every_placeable_defect_still_lands_in_a_segment():
    """A defect on the very last frame used to be saved by a clamp.

    Half-open intervals drop it unless the last segment claims it, and losing
    one defect from the inventory would be silent.
    """
    coords = _two_clips()
    defects = [
        {"class_name": "D40", "severity": "low", "area_pixels": 200, "best_frame": f}
        for f in coords
    ]

    segs = segment_pci(defects, coords, 100.0)

    assert sum(s["n_defects"] for s in segs) == len(defects)


def test_a_one_frame_scan_still_gets_one_segment():
    """The degenerate case both scorers have to agree on."""
    coords = {"only.jpg": (43.75, -79.30)}

    assert len(segment_pci([], coords, 100.0)) == 1
    assert len(segment_pci([], coords, 100.0, method="legacy")) == 1


# --------------------------------------------------------------------------
# The sample-unit grid breaks at clip boundaries too
# --------------------------------------------------------------------------
#
# B-Phase 4 stopped the 100 m REPORTING segments straddling a seam, but the
# ~64 m sample units the density score is actually measured on were still laid
# blind across the whole concatenated axis. On the demo scan four of the 56
# units spanned a recording break, averaging distress over two places that are
# kilometres apart -- the same defect the segments were fixed for, one layer
# down, and the one the Evidence page carries as open limitation SU1.


def test_no_sample_unit_straddles_a_clip_boundary():
    from src.reporting.segments import run_bounds, score_sample_units

    coords = _two_clips()
    seam = run_bounds(coords)[0][1]

    units = score_sample_units([], coords)

    straddling = [u for u in units if u["start_m"] < seam < u["end_m"]]
    assert not straddling, straddling


def test_the_sample_unit_grid_restarts_at_every_run():
    """Each run is tiled in its own right, so a unit boundary sits on the seam.

    The runs are deliberately unequal. With two 40-frame clips the seam falls at
    exactly half the route, which an even division of the whole axis lands on by
    luck; at 40 and 27 frames nothing but a restart puts a boundary there.
    """
    from src.reporting.segments import run_bounds, score_sample_units

    coords = _two_clips(n_each=40)
    coords = {k: v for k, v in coords.items() if not (k[0] == "b" and k > "b026")}
    runs = run_bounds(coords)

    assert len(runs) == 2
    assert runs[0][1] - runs[0][0] != pytest.approx(runs[1][1] - runs[1][0])

    units = score_sample_units([], coords)

    for start, end in runs:
        assert any(u["start_m"] == pytest.approx(start) for u in units)
        assert any(u["end_m"] == pytest.approx(end) for u in units)
    # Still a partition: the units tile the runs end to end with no overlap.
    assert sum(u["length_m"] for u in units) == pytest.approx(
        sum(e - s for s, e in runs)
    )


def test_a_defect_on_the_last_frame_of_a_clip_scores_in_that_clips_unit():
    """The seam tie again, at the sample-unit layer this time."""
    from src.reporting.segments import run_bounds, score_sample_units

    coords = _two_clips()
    seam = run_bounds(coords)[0][1]

    units = score_sample_units([_defect("a039.jpg")], coords)

    holder = next(u for u in units if u["n_defects"])
    assert holder["end_m"] == pytest.approx(seam)


def test_the_sample_unit_grid_honours_a_non_default_max_gap():
    """segment_pci's max_gap_m has to reach the grid, not just the segments.

    score_sample_units called build_chainage with the module default while
    segment_pci cut its segments at the caller's gap, so at any non-default gap
    the two disagreed about where the runs were and the segments were scored
    against a grid laid on a different axis.
    """
    from src.reporting.segments import score_sample_units

    coords = _two_clips()

    # A gap wide enough to swallow the jump: the two clips become one run.
    wide = score_sample_units([], coords, max_gap_m=1.0e6)
    narrow = score_sample_units([], coords)

    assert len(wide) != len(narrow)
    assert sum(u["length_m"] for u in wide) > sum(u["length_m"] for u in narrow)


def test_a_defect_does_not_snap_across_a_seam_to_a_nearer_frame():
    """A frame with no fix must not borrow a position from another run.

    Two runs can pass through the same place -- a drive that doubles back, or two
    clips covering one street. When the defect's own frame carries no fix and its
    stored position sits on the other run's side of the road, the nearest frame
    by straight-line distance is in the wrong run, and the defect is credited
    kilometres away on the chainage axis. Its positioned neighbours in frame
    order name the run it really belongs to.
    """
    from src.reporting.segments import defect_chainage, run_bounds

    # Run b re-drives run a's street, one lane over (~16 m east).
    coords = {f"a{i:03d}.jpg": (43.75 + i * _STEP_LAT, -79.30) for i in range(40)}
    for i in range(40):
        if i == 20:
            # b020 lost its fix -- OSD-OCR gap. It carries no position, so it
            # belongs to no run by coordinates; only its neighbours place it.
            coords["b020.jpg"] = (None, None)
        else:
            coords[f"b{i:03d}.jpg"] = (43.75 + i * _STEP_LAT, -79.30 + 0.0002)

    seam = run_bounds(coords)[0][1]
    # The defect's stored position landed on run a's side of the street.
    stray = _defect("b020.jpg", lat=43.75 + 20 * _STEP_LAT, lon=-79.30)

    placed = defect_chainage([stray], coords)

    assert placed, "the defect should still be placed, just in the right run"
    pos, frame, _ = placed[0]
    assert frame.startswith("b"), f"snapped into run a on frame {frame}"
    assert pos >= seam, f"credited {pos:.1f} m, before the seam at {seam:.1f} m"


def test_a_frame_with_no_fix_at_a_seam_keeps_the_open_snap():
    """Where the neighbours disagree there is no run to confine the snap to.

    The frame sits between the last frame of one run and the first of the next,
    so nothing in the recording order says which side it is on. Constraining it
    to a guess would be worse than the open snap, which at least uses the only
    real evidence there is -- the coordinates.
    """
    from src.reporting.segments import defect_chainage

    coords = {f"a{i:03d}.jpg": (43.75 + i * _STEP_LAT, -79.30) for i in range(20)}
    coords["seam.jpg"] = (None, None)
    coords.update(
        {f"b{i:03d}.jpg": (43.75 + 0.05 + i * _STEP_LAT, -79.30) for i in range(20)}
    )

    # Sitting on run b's road: the open snap is free to find it there.
    stray = _defect("seam.jpg", lat=43.75 + 0.05 + 5 * _STEP_LAT, lon=-79.30)

    placed = defect_chainage([stray], coords)

    assert placed
    assert placed[0][1] == "b005.jpg"
