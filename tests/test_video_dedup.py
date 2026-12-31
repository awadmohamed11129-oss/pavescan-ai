"""Tests for src/video/dedup.py — collapsing per-frame sightings into unique defects."""

from src.video.dedup import dedup_detections

BASE_LAT = 43.8058
BASE_LON = -79.2182
LAT_DEG_PER_M = 1.0 / 111_320.0  # ~1 m of latitude in degrees


def _det(cls="D40", conf=0.5, sev="low", pri="routine", **extra):
    d = {
        "class_name": cls,
        "confidence": conf,
        "bbox": [10.0, 20.0, 110.0, 90.0],
        "area_pixels": 700,
        "severity": sev,
        "safety_priority": pri,
    }
    d.update(extra)
    return d


def _rec(file, dets, north_m=0.0):
    return {
        "file": file,
        "lat": BASE_LAT + north_m * LAT_DEG_PER_M,
        "lon": BASE_LON,
        "detections": dets,
        "road_gating": None,
        "inference_time_ms": 100.0,
    }


def test_same_class_within_radius_merges():
    records = [
        _rec("f00000.jpg", [_det(conf=0.4)], north_m=0.0),
        _rec("f00001.jpg", [_det(conf=0.6)], north_m=1.0),
    ]
    defects = dedup_detections(records)
    assert len(defects) == 1
    assert defects[0]["n_sightings"] == 2


def test_transitive_chain_merges():
    # A-B and B-C are within 2.5 m, A-C is not — union-find must still chain them.
    records = [
        _rec("f00000.jpg", [_det()], north_m=0.0),
        _rec("f00001.jpg", [_det()], north_m=2.0),
        _rec("f00002.jpg", [_det()], north_m=4.0),
    ]
    defects = dedup_detections(records)
    assert len(defects) == 1
    assert defects[0]["n_sightings"] == 3


def test_different_class_same_spot_not_merged():
    records = [_rec("f00000.jpg", [_det(cls="D00"), _det(cls="D40")])]
    defects = dedup_detections(records)
    assert len(defects) == 2


def test_same_class_beyond_radius_not_merged():
    records = [
        _rec("f00000.jpg", [_det()], north_m=0.0),
        _rec("f00001.jpg", [_det()], north_m=10.0),
    ]
    defects = dedup_detections(records)
    assert len(defects) == 2


def test_worst_severity_and_priority_win_over_best_sighting():
    # Best (highest-conf) sighting is mild; a weaker sighting saw it worse.
    records = [
        _rec("f00000.jpg", [_det(conf=0.9, sev="low", pri="routine", width_pixels=4)]),
        _rec("f00001.jpg", [_det(conf=0.3, sev="high", pri="critical")], north_m=1.0),
    ]
    defects = dedup_detections(records)
    assert len(defects) == 1
    d = defects[0]
    assert d["severity"] == "high"
    assert d["safety_priority"] == "critical"
    # everything else comes from the best sighting
    assert d["confidence"] == 0.9
    assert d["width_pixels"] == 4


def test_best_frame_is_max_confidence_and_members_listed():
    records = [
        _rec("f00000.jpg", [_det(conf=0.3)]),
        _rec("f00001.jpg", [_det(conf=0.8)], north_m=1.0),
        _rec("f00002.jpg", [_det(conf=0.5)], north_m=2.0),
    ]
    defects = dedup_detections(records)
    assert len(defects) == 1
    d = defects[0]
    assert d["best_frame"] == "f00001.jpg"
    assert d["lat"] == records[1]["lat"]
    assert d["lon"] == records[1]["lon"]
    assert d["members"] == [
        {"frame": "f00000.jpg", "det_index": 0},
        {"frame": "f00001.jpg", "det_index": 0},
        {"frame": "f00002.jpg", "det_index": 0},
    ]


def test_defect_count_never_exceeds_sightings():
    records = [
        _rec("f00000.jpg", [_det(cls="D00"), _det(cls="D40"), _det(cls="D10")]),
        _rec("f00001.jpg", [_det(cls="D40"), _det(cls="D20")], north_m=1.0),
        _rec("f00002.jpg", [], north_m=2.0),
        _rec("f00003.jpg", [_det(cls="D00")], north_m=30.0),
    ]
    total = sum(len(r["detections"]) for r in records)
    defects = dedup_detections(records)
    assert len(defects) <= total


def test_merge_radius_knob_widens_merging():
    records = [
        _rec("f00000.jpg", [_det()], north_m=0.0),
        _rec("f00001.jpg", [_det()], north_m=4.0),
    ]
    assert len(dedup_detections(records)) == 2
    assert len(dedup_detections(records, merge_radius_m=6.0)) == 1


def test_empty_input():
    assert dedup_detections([]) == []
    assert dedup_detections([_rec("f00000.jpg", [])]) == []


# --- Frames with no usable GPS (missing longitude) -------------------------
# Real drives lose GPS (tunnels, urban canyon, OSD-OCR misses). sampling.GpsFix
# declares `lon: float | None`, so dedup must honour that instead of crashing.


def _rec_nolon(file, dets):
    rec = _rec(file, dets)
    rec["lon"] = None
    return rec


def test_missing_longitude_does_not_crash():
    records = [
        _rec("f00000.jpg", [_det()], north_m=0.0),
        _rec_nolon("f00001.jpg", [_det()]),
    ]
    defects = dedup_detections(records)
    assert len(defects) == 2


def test_missing_longitude_sighting_is_kept_not_dropped():
    records = [_rec_nolon("f00000.jpg", [_det()])]
    defects = dedup_detections(records)
    assert len(defects) == 1
    assert defects[0]["lon"] is None
    assert defects[0]["best_frame"] == "f00000.jpg"


def test_all_frames_missing_longitude_never_merge():
    records = [_rec_nolon(f"f{i:05d}.jpg", [_det()]) for i in range(3)]
    defects = dedup_detections(records)
    assert len(defects) == 3


def test_located_sightings_still_merge_when_others_lack_gps():
    records = [
        _rec("f00000.jpg", [_det()], north_m=0.0),
        _rec_nolon("f00001.jpg", [_det()]),
        _rec("f00002.jpg", [_det()], north_m=1.0),
    ]
    defects = dedup_detections(records)
    # the two located sightings merge; the GPS-less one stays on its own
    assert len(defects) == 2


def test_manhole_flag_survives_the_confidence_downgrade():
    """A cover flagged in some sightings must stay flagged after dedup.

    The judges halve a flagged sighting's confidence, so the frame where the
    judge stayed quiet keeps full confidence. Without aggregating the verdict
    across members, that unflagged sighting represents the defect and the
    cover counts toward PCI as damage.
    """
    quiet = _det(conf=0.6)  # judge said nothing here
    flagged = _det(
        conf=0.25, manhole_suspect=True, confidence_raw=0.5, manhole_score=0.86
    )
    also_flagged = _det(
        conf=0.20, manhole_suspect=True, confidence_raw=0.4, manhole_score=0.83
    )
    records = [
        _rec("f1.jpg", [quiet], 0.0),
        _rec("f2.jpg", [flagged], 1.0),
        _rec("f3.jpg", [also_flagged], 2.0),
    ]

    defects = dedup_detections(records, merge_radius_m=2.5)

    assert len(defects) == 1
    assert defects[0]["manhole_suspect"] is True
    assert defects[0]["manhole_score"] == 0.86  # strongest evidence, not the winner's


def test_best_frame_ranked_by_pre_downgrade_confidence():
    """The representative sighting is the detector's most confident one.

    Ranking on the halved value would systematically pick the frame where the
    judge stayed quiet over a stronger detection that got downgraded.
    """
    weaker = _det(conf=0.45)
    stronger_but_flagged = _det(
        conf=0.30, manhole_suspect=True, confidence_raw=0.6, manhole_score=0.91
    )
    records = [
        _rec("weak.jpg", [weaker], 0.0),
        _rec("strong.jpg", [stronger_but_flagged], 1.0),
    ]

    defects = dedup_detections(records, merge_radius_m=2.5)

    assert len(defects) == 1
    assert defects[0]["best_frame"] == "strong.jpg"


def test_frame_sized_generic_cracks_are_dropped():
    from src.video.pipeline import drop_frame_sized_cracks

    def det(name, w, h):
        return {"class_name": name, "bbox": [0, 0, w, h]}

    small, lane = det("crack", 100, 100), det("crack", 500, 500)
    real = det("Longitudinal_Crack", 500, 500)
    records = [{"file": "f0.jpg", "detections": [small, lane, real]}]
    kept = drop_frame_sized_cracks(records, 2560 * 1440)
    assert kept[0]["detections"] == [small, real]
    assert len(records[0]["detections"]) == 3  # the caller's records are untouched
