"""The bundled drive has to ship the raw frames, not only the annotated ones.

Three round-8 surfaces need the pair: the Overview hero shows one frame beside
the same frame with the findings drawn on it, `app/components/compare.py` wipes
between them, and `app/stages.py` renders the four pipeline stages from the raw
frame. Before the redesign only `annotated/` was committed, so all three would
have had nothing to show.

The frames are produced by `scripts/build_demo_assets.py`. They are NOT byte
copies of the source drive: the originals are ~519 KB each and twenty of them
would be 10.6 MiB, which alone busts the 4 MB this redesign is allowed to add.
They are deterministic re-encodes at the annotated layer's dimensions, which is
also what makes the shape assertion below meaningful -- a wipe between two
images of different sizes is a jump cut.

This file was written twice, once on each side of the round-8 split, and merged
by hand: the pairing and budget assertions came from both, the shape and decode
checks from the components branch, the results.json cross-check from the pages
branch.
"""

import json
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_SCAN = REPO_ROOT / "data" / "demo" / "demo_scan"
ANNOTATED = DEMO_SCAN / "annotated"
FRAMES = DEMO_SCAN / "frames"

# The budget is tighter than G8's 4 MB on purpose: `data/demo/samples/detected/`
# adds another 0.84 MB on the same branch, and both have to fit under the cap.
_FRAMES_BUDGET_MB = 3.0


def _names(folder: Path) -> set[str]:
    return {path.name for path in folder.glob("*.jpg")}


def test_every_annotated_demo_frame_has_a_raw_twin():
    """Exact equality, not containment: a partial set is the failure mode.

    An orphaned annotated frame renders a hero with nothing to compare against;
    an orphaned raw frame is dead weight in a repository on a byte budget.
    """
    annotated, frames = _names(ANNOTATED), _names(FRAMES)

    assert len(annotated) == 20
    assert frames == annotated, (
        f"only in annotated/: {sorted(annotated - frames)[:5]} · "
        f"only in frames/: {sorted(frames - annotated)[:5]}"
    )


def test_demo_frames_decode_and_align_with_annotated_twins():
    """Same dimensions, or the wipe between them is a jump cut."""
    for raw_path in FRAMES.glob("*.jpg"):
        raw = cv2.imread(str(raw_path))
        annotated = cv2.imread(str(ANNOTATED / raw_path.name))

        assert raw is not None, raw_path.name
        assert annotated is not None, raw_path.name
        assert raw.shape == annotated.shape, raw_path.name


def test_the_shipped_frames_are_frames_the_results_file_knows_about():
    """A frame with no record in results.json has no detections to draw.

    `app/pages/2_Defects.py` looks every filmstrip entry up in `results.json` to
    get its detections; a frame that is not in there would render three of the
    four pipeline stages empty.
    """
    results = json.loads((DEMO_SCAN / "results.json").read_text(encoding="utf-8"))
    known = {frame["file"] for frame in results["frames"]}
    unknown = _names(FRAMES) - known

    assert not unknown, f"frames not present in results.json: {sorted(unknown)[:5]}"


def test_demo_frames_stay_within_the_repository_budget():
    total_mb = sum(path.stat().st_size for path in FRAMES.glob("*.jpg")) / (1024 * 1024)

    assert total_mb <= _FRAMES_BUDGET_MB, (
        f"data/demo/demo_scan/frames is {total_mb:.2f} MB"
    )
