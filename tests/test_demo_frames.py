"""The comparison UI needs an unannotated twin for every demo thumbnail."""

from pathlib import Path

DEMO_SCAN = Path(__file__).resolve().parents[1] / "data" / "demo" / "demo_scan"


def test_every_annotated_demo_frame_has_a_raw_twin():
    annotated = {path.name for path in (DEMO_SCAN / "annotated").glob("*.jpg")}
    frames = {path.name for path in (DEMO_SCAN / "frames").glob("*.jpg")}

    assert len(annotated) == 20
    assert frames == annotated
