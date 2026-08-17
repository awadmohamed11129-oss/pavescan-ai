"""Tests for road-surface gating: fail-open behavior, hole-fill, keep rule."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detection.road_gating import (
    MIN_ROAD_OVERLAP,
    ROAD_COVERAGE_THRESHOLD,
    detection_road_overlap,
    fill_road_holes,
    gate_detections,
    road_coverage,
)

H, W = 400, 600


def make_road_mask(top=200):
    """Road fills the frame below `top`."""
    mask = np.zeros((H, W), dtype=np.uint8)
    mask[top:, :] = 255
    return mask


def det(x1, y1, x2, y2, mask=None):
    return {
        "class_name": "D00",
        "confidence": 0.5,
        "bbox": [x1, y1, x2, y2],
        "mask": mask,
        "area_pixels": int((x2 - x1) * (y2 - y1)),
    }


# --- fail-open behavior ---------------------------------------------------


def test_no_mask_fails_open():
    dets = [det(0, 0, 50, 50)]
    kept, info = gate_detections(dets, None)
    assert kept == dets
    assert info["applied"] is False


def test_low_coverage_fails_open():
    # Road covers ~5% of the image — below the fail-open floor.
    mask = make_road_mask(top=int(H * 0.95))
    assert road_coverage(mask) < ROAD_COVERAGE_THRESHOLD
    dets = [det(0, 0, 50, 50)]  # off-road detection
    kept, info = gate_detections(dets, mask)
    assert kept == dets  # untouched: worst case = current behavior
    assert info["applied"] is False
    assert info["coverage"] < ROAD_COVERAGE_THRESHOLD


def test_empty_detections_gate_cleanly():
    kept, info = gate_detections([], make_road_mask())
    assert kept == []
    assert info["applied"] is True


# --- gating on/off road ---------------------------------------------------


def test_off_road_detection_removed_on_road_kept():
    mask = make_road_mask(top=200)
    on_road = det(100, 250, 200, 350)
    off_road = det(100, 20, 200, 120)  # entirely above the road line
    kept, info = gate_detections([on_road, off_road], mask)
    assert kept == [on_road]
    assert info["applied"] is True
    assert info["removed"] == [off_road]
    assert off_road["road_overlap"] == 0.0
    assert on_road["road_overlap"] == 1.0


def test_boundary_detection_survives_min_overlap():
    mask = make_road_mask(top=200)
    # Box straddles the road edge with 40% of its area on road.
    boundary = det(100, 120, 200, 320)
    kept, _ = gate_detections([boundary], mask)
    assert boundary["road_overlap"] >= MIN_ROAD_OVERLAP
    assert kept == [boundary]


def test_barely_touching_detection_removed():
    mask = make_road_mask(top=200)
    # Only 10% of the box on road — curb/sidewalk FP pattern.
    grazing = det(100, 90, 200, 210)
    kept, info = gate_detections([grazing], mask)
    assert kept == []
    assert info["removed"] == [grazing]


def test_seg_mask_used_over_bbox_when_present():
    road = make_road_mask(top=200)
    # Big bbox mostly off-road, but the seg mask pixels are all on road.
    seg = np.zeros((H, W), dtype=np.uint8)
    seg[250:300, 120:180] = 1
    d = det(0, 0, W, H, mask=seg)
    overlap = detection_road_overlap(d, road)
    assert overlap == 1.0


def test_seg_mask_at_model_resolution_is_resized():
    road = make_road_mask(top=200)
    # Seg masks come out of YOLO at model resolution, not frame resolution.
    seg = np.zeros((100, 150), dtype=np.uint8)
    seg[75:, :] = 1  # bottom quarter → maps onto road area of the frame
    d = det(0, 300, W, H, mask=seg)
    assert detection_road_overlap(d, road) == 1.0


# --- hole-fill ------------------------------------------------------------


def test_pothole_hole_is_filled_and_detection_kept():
    mask = make_road_mask(top=100)
    # A damaged patch inside the road segments as "not road".
    mask[220:280, 250:350] = 0
    filled = fill_road_holes(mask)
    assert filled[250, 300] == 255  # hole recovered

    pothole = det(250, 220, 350, 280)
    kept, info = gate_detections([pothole], mask)
    assert kept == [pothole]
    assert info["applied"] is True


def test_notch_open_to_border_not_filled():
    mask = make_road_mask(top=100)
    # Sidewalk notch connected to the image border is NOT an enclosed hole.
    mask[100:, :80] = 0
    filled = fill_road_holes(mask)
    assert filled[300, 20] == 0


def test_empty_mask_fill_is_noop():
    empty = np.zeros((H, W), dtype=np.uint8)
    assert fill_road_holes(empty).sum() == 0


def test_full_frame_road_with_hole_fills_only_hole():
    """Phone close-up: road touches every border including the flood seed."""
    mask = np.full((H, W), 255, dtype=np.uint8)
    mask[150:250, 200:400] = 0  # damaged patch
    filled = fill_road_holes(mask)
    assert filled[200, 300] == 255
    assert (filled == 255).all()


def test_road_touching_corner_does_not_flip_background():
    mask = np.zeros((H, W), dtype=np.uint8)
    mask[0:100, 0:100] = 255  # road patch at the flood-seed corner
    filled = fill_road_holes(mask)
    assert filled[300, 500] == 0  # far background must stay non-road


# --- hood mask interaction ------------------------------------------------


def test_coverage_measured_against_non_hood_area():
    """A large hood must not dilute road coverage below the fail-open floor."""
    road = np.zeros((H, W), dtype=np.uint8)
    road[200:260, :] = 255  # 15% of the full frame — under the floor raw
    hood = np.zeros((H, W), dtype=np.uint8)
    hood[260:, :] = 255  # hood eats the bottom 35%

    on_road = det(100, 210, 200, 250)
    off_road = det(100, 20, 200, 120)
    kept, info = gate_detections([on_road, off_road], road, hood_mask=hood)
    assert info["applied"] is True  # 15% / 65% non-hood = 23% > floor
    assert kept == [on_road]


def test_hood_mask_removes_hood_detections():
    mask = make_road_mask(top=100)  # road model painted everything incl. "hood"
    hood = np.zeros((H, W), dtype=np.uint8)
    hood[320:, :] = 255  # bottom band = static hood

    windshield_fp = det(200, 340, 400, 390)  # sits on the hood band
    real_crack = det(200, 150, 400, 250)
    kept, info = gate_detections([windshield_fp, real_crack], mask, hood_mask=hood)
    assert kept == [real_crack]
    assert info["removed"] == [windshield_fp]


def test_hood_subtracted_after_hole_fill():
    # The hood band must not be re-included by the hole-fill step even when
    # the road region fully encloses it after morphology.
    mask = make_road_mask(top=100)
    hood = np.zeros((H, W), dtype=np.uint8)
    hood[350:390, 100:500] = 255  # hood island inside the road area
    hood_det = det(150, 355, 450, 385)
    kept, _ = gate_detections([hood_det], mask, hood_mask=hood)
    assert kept == []
