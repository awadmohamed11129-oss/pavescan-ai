"""The bundled drive has to ship the raw frames, not only the annotated ones.

Two round-8 surfaces need the pair: the Overview hero shows one frame beside
the same frame with the findings drawn on it, and `app/stages.py` renders the
four pipeline stages from the raw frame. Before the redesign only
`annotated/` was committed, so both would have had nothing to show.

The frames are produced by `scripts/build_demo_assets.py`. Where they are not
on disk yet these tests skip rather than fail: a checkout that has not run the
asset build is a valid state, and the pages already degrade with a message.
What must never happen is a *partial* set, which is what the pairing assertion
catches.
"""

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_SCAN = REPO_ROOT / "data" / "demo" / "demo_scan"
ANNOTATED = DEMO_SCAN / "annotated"
FRAMES = DEMO_SCAN / "frames"


def _names(folder: Path) -> set[str]:
    return {p.name for p in folder.glob("*.jpg")}


def test_every_annotated_frame_has_the_raw_frame_beside_it():
    if not FRAMES.is_dir():
        pytest.skip("data/demo/demo_scan/frames not built yet")

    orphans = _names(ANNOTATED) - _names(FRAMES)

    assert not orphans, (
        f"{len(orphans)} annotated frames have no raw counterpart, so the "
        f"Overview hero and the four-stage strip cannot render them: {sorted(orphans)[:5]}"
    )


def test_the_shipped_frames_are_frames_the_results_file_knows_about():
    """A frame with no record in results.json has no detections to draw."""
    if not FRAMES.is_dir():
        pytest.skip("data/demo/demo_scan/frames not built yet")

    results = json.loads((DEMO_SCAN / "results.json").read_text(encoding="utf-8"))
    known = {f["file"] for f in results["frames"]}
    unknown = _names(FRAMES) - known

    assert not unknown, f"frames not present in results.json: {sorted(unknown)[:5]}"


def test_the_frames_do_not_blow_the_repository_budget():
    """G8: the redesign may add at most 4 MB, and these are most of it.

    Full-resolution dashcam frames are ~519 KB each and the source drive has
    693 of them -- 353 MB. Only the shipped subset belongs in git, and only
    downscaled enough to stay inside the budget.
    """
    if not FRAMES.is_dir():
        pytest.skip("data/demo/demo_scan/frames not built yet")

    total_mb = sum(p.stat().st_size for p in FRAMES.glob("*.jpg")) / (1024 * 1024)

    assert total_mb <= 3.0, f"data/demo/demo_scan/frames is {total_mb:.1f} MB"
