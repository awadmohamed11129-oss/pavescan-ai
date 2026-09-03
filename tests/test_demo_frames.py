"""The comparison UI needs an unannotated twin for every demo thumbnail."""

from pathlib import Path

import cv2

DEMO_SCAN = Path(__file__).resolve().parents[1] / "data" / "demo" / "demo_scan"


def test_every_annotated_demo_frame_has_a_raw_twin():
    annotated = {path.name for path in (DEMO_SCAN / "annotated").glob("*.jpg")}
    frames = {path.name for path in (DEMO_SCAN / "frames").glob("*.jpg")}

    assert len(annotated) == 20
    assert frames == annotated


def test_demo_frames_stay_within_the_four_mib_budget():
    frames = list((DEMO_SCAN / "frames").glob("*.jpg"))

    assert sum(path.stat().st_size for path in frames) <= 4 * 1024 * 1024


def test_demo_frames_decode_and_align_with_annotated_twins():
    for raw_path in (DEMO_SCAN / "frames").glob("*.jpg"):
        raw = cv2.imread(str(raw_path))
        annotated = cv2.imread(str(DEMO_SCAN / "annotated" / raw_path.name))

        assert raw is not None, raw_path.name
        assert annotated is not None, raw_path.name
        assert raw.shape == annotated.shape, raw_path.name
