"""The bundled demo's boxes have to land on the bundled demo's frames.

`scripts/build_demo_assets.py` re-encodes the twenty shipped frames down to
1200 px wide so the repository can carry them, but `results.json` keeps its
bounding boxes in the pixel space the detector ran in -- 2560 x 1440 on this
drive. Nothing scaled between the two, so `_draw_detections` drew every box off
the bottom of the canvas: measured on all twenty frames, drawing changed
exactly ZERO pixels. "How it finds them" showed a photograph of a road with
nothing found on it, which is the one thing that page exists to disprove.

The filmstrip hid it. Those thumbnails are the pre-rendered `annotated/` JPEGs,
drawn at full resolution and downscaled afterwards, so they looked right while
the four-stage hero above them was empty.

The fix records the detector's pixel space in the scan's own results.json and
scales the boxes onto whatever frame is actually being drawn. A real scan ships
its frames at detection resolution, so its scale is 1.0 and nothing moves.
"""

import json
from pathlib import Path

import cv2
import numpy as np

from src.detection.model import _draw_detections
from src.detection.taxonomy import scale_detections

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_SCAN = REPO_ROOT / "data" / "demo" / "demo_scan"
FRAMES = DEMO_SCAN / "frames"


def _results() -> dict:
    return json.loads((DEMO_SCAN / "results.json").read_text(encoding="utf-8"))


def _shipped_frames_with_detections() -> list[dict]:
    """The frames that ship as JPEGs -- results.json describes all 693."""
    shipped = {path.name for path in FRAMES.glob("*.jpg")}
    return [
        f for f in _results()["frames"] if f["file"] in shipped and f.get("detections")
    ]


def test_the_demo_records_the_pixel_space_its_boxes_were_measured_in():
    """Without this key nothing downstream can know the frames were shrunk."""
    results = _results()
    size = results.get("detection_frame_size")

    assert size, "results.json carries no detection_frame_size"
    width, height = size
    sample = cv2.imread(str(next(FRAMES.glob("*.jpg"))))
    assert sample is not None
    assert width > sample.shape[1], (width, sample.shape)
    # Same frame, two resolutions: the aspect ratio has to survive the resize
    # or a scaled box is stretched rather than moved.
    assert abs(width / height - sample.shape[1] / sample.shape[0]) < 0.01


def test_every_demo_box_lands_inside_the_frame_that_ships_with_it():
    results = _results()
    source = tuple(results["detection_frame_size"])

    for record in _shipped_frames_with_detections():
        image = cv2.imread(str(FRAMES / record["file"]))
        assert image is not None, record["file"]
        height, width = image.shape[:2]

        for det in scale_detections(record["detections"], source, (width, height)):
            x1, y1, x2, y2 = det["bbox"]
            assert 0 <= x1 < x2 <= width, (record["file"], det["bbox"])
            assert 0 <= y1 < y2 <= height, (record["file"], det["bbox"])


def test_drawing_the_demo_detections_actually_marks_the_frame():
    """The regression itself: unscaled, every one of these drew 0 pixels."""
    results = _results()
    source = tuple(results["detection_frame_size"])
    records = _shipped_frames_with_detections()

    assert len(records) == 20, len(records)

    for record in records:
        image = cv2.imread(str(FRAMES / record["file"]))
        dets = scale_detections(record["detections"], source, image.shape[1::-1])
        drawn = _draw_detections(image.copy(), dets)
        changed = int(np.count_nonzero(cv2.absdiff(image, drawn).max(axis=2)))

        assert changed > 0, f"{record['file']}: drawing marked no pixels"


def test_scaling_to_the_same_size_changes_nothing():
    """A real scan ships frames at detection resolution -- scale 1.0, no drift."""
    dets = [{"bbox": [10.0, 20.0, 30.0, 40.0], "severity": "low"}]

    assert scale_detections(dets, (2560, 1440), (2560, 1440)) == dets
    assert scale_detections(dets, None, (1200, 675)) == dets


def test_scaling_leaves_the_source_records_untouched():
    """The page draws from session state; a mutated bbox would corrupt it."""
    dets = [{"bbox": [100.0, 200.0, 300.0, 400.0], "class_name": "Pothole"}]

    scaled = scale_detections(dets, (2560, 1440), (1280, 720))

    assert dets[0]["bbox"] == [100.0, 200.0, 300.0, 400.0]
    assert scaled[0]["bbox"] == [50.0, 100.0, 150.0, 200.0]
    assert scaled[0]["class_name"] == "Pothole"


def test_the_two_detection_stages_differ_from_the_raw_frame():
    """End to end through the page's own renderer, on every bundled frame.

    The unit tests above prove the scaler; this proves the page is wired to it.
    Before the fix stages 3 and 4 came back byte-identical to stage 1 on all
    twenty, and no gate noticed.
    """
    from app.stages import render_stages

    for record in _shipped_frames_with_detections():
        stages = render_stages(
            str(FRAMES / record["file"]),
            tuple(json.dumps(d, sort_keys=True) for d in record["detections"]),
        )
        raw = stages[0]

        for index in (2, 3):
            changed = int(np.count_nonzero(cv2.absdiff(raw, stages[index]).max(axis=2)))
            assert changed > 0, f"{record['file']}: stage {index + 1} drew nothing"


def test_scaling_moves_a_cluster_union_box_too():
    """Clusters are drawn from ``bbox_union``, so it has to travel with them."""
    clusters = [{"bbox_union": [100.0, 200.0, 300.0, 400.0], "cluster_id": 0}]

    scaled = scale_detections(clusters, (2560, 1440), (1280, 720))

    assert scaled[0]["bbox_union"] == [50.0, 100.0, 150.0, 200.0]
    assert scaled[0]["cluster_id"] == 0
    assert clusters[0]["bbox_union"] == [100.0, 200.0, 300.0, 400.0]


def test_stage_four_groups_at_detection_resolution_not_display_resolution():
    """Regions are grouped where the detector grouped them, then scaled.

    ``cluster_detections`` joins two detections whose centroids are closer than
    50 PIXELS. Scale the boxes down first and the gaps between them shrink by
    the same factor, so the threshold reaches further across the road than it
    did in the real run and regions merge that the detector kept apart.
    Measured on the bundled drive: f00447 is two regions at detection
    resolution and collapses to one at display resolution.
    """
    from copy import deepcopy

    from app.stages import render_stages
    from src.detection.clustering import cluster_detections
    from src.detection.model import _draw_clusters

    record = next(
        f for f in _shipped_frames_with_detections() if f["file"] == "f00447.jpg"
    )
    path = FRAMES / record["file"]
    image = cv2.imread(str(path))
    source = tuple(_results()["detection_frame_size"])
    display = image.shape[1::-1]

    # The trap is real on this frame, not hypothetical: 2 regions, then 1.
    grouped_then_scaled = scale_detections(
        cluster_detections(deepcopy(record["detections"])), source, display
    )
    scaled_then_grouped = cluster_detections(
        scale_detections(deepcopy(record["detections"]), source, display)
    )
    assert len(grouped_then_scaled) == 2
    assert len(scaled_then_grouped) == 1

    stages = render_stages(
        str(path),
        tuple(json.dumps(d, sort_keys=True) for d in record["detections"]),
    )

    assert np.array_equal(
        stages[3], _draw_clusters(image.copy(), [], grouped_then_scaled)
    ), "stage 4 is not drawing the detector's own grouping"
    assert not np.array_equal(
        stages[3], _draw_clusters(image.copy(), [], scaled_then_grouped)
    ), "stage 4 regrouped the boxes at display resolution"
