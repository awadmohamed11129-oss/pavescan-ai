"""Smoke test for app-side confidence calibration wiring.

scripts/calibrate_confidence.py fits the curve offline; this covers the other
half — the app actually consuming models/calibration_v2_seg.json: the loader,
the per-detection stamping, and survival through both ensemble fusion paths.

Run from repo root:
    .venv/Scripts/python.exe scripts/smoke_test_calibration_wiring.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.detection.calibration import (
    apply_calibration,
    calibrated_confidence,
    load_calibration,
)

SEG_V2 = "pavescan_crack_seg_v2"


def test_shipped_table_loads():
    table = load_calibration(SEG_V2)
    assert table is not None, "shipped calibration_v2_seg.json did not load"
    assert len(table["input_grid"]) == len(table["calibrated_grid"])
    cal = np.asarray(table["calibrated_grid"], dtype=float)
    assert np.all(np.diff(cal) >= -1e-9), "calibrated grid is not monotone"
    assert cal.min() >= 0.0 and cal.max() <= 1.0
    print("[OK] shipped table loads, monotone, within [0, 1]")


def test_unknown_model_has_no_table():
    assert load_calibration("pavescan_rdd2022") is None
    assert load_calibration("nonexistent_model") is None
    print("[OK] models without a table -> None, no error")


def test_calibrated_values_sane():
    table = load_calibration(SEG_V2)
    # From the val-set fit: conf 0.50 corresponds to ~0.87 box precision, and
    # the isotonic curve at 0.50 sits in the 0.6-0.7 band.
    assert 0.6 <= calibrated_confidence(0.50, table) <= 0.7
    assert calibrated_confidence(0.90, table) >= 0.9
    assert calibrated_confidence(0.05, table) <= 0.1
    sweep = [calibrated_confidence(c, table) for c in np.linspace(0.0, 1.0, 101)]
    assert np.all(np.diff(sweep) >= -1e-9), (
        "calibrated output is not monotone in raw conf"
    )
    print("[OK] calibrated values match the fitted curve and stay monotone")


def test_apply_stamps_only_calibrated_models():
    dets = [{"confidence": 0.50}, {"confidence": 0.90}]
    apply_calibration(dets, SEG_V2)
    assert all("confidence_calibrated" in d for d in dets)
    assert dets[0]["confidence_calibrated"] < dets[1]["confidence_calibrated"]

    plain = [{"confidence": 0.50}]
    apply_calibration(plain, "pavescan_rdd2022")
    assert "confidence_calibrated" not in plain[0], "stamped a model with no table"
    print("[OK] apply_calibration stamps calibrated models only")


def test_survives_iou_dedup():
    from src.detection.model import deduplicate_detections

    seg_det = {
        "class_name": "crack",
        "confidence": 0.8,
        "confidence_calibrated": 0.9,
        "bbox": [0, 0, 100, 100],
        "mask": None,
        "area_pixels": 10000,
    }
    det_det = {
        "class_name": "Pothole",
        "confidence": 0.6,
        "bbox": [5, 5, 100, 100],
        "mask": None,
        "area_pixels": 9025,
    }
    merged = deduplicate_detections([seg_det, det_det])
    assert len(merged) == 1
    assert merged[0]["confidence_calibrated"] == 0.9
    print("[OK] calibrated confidence survives IoU dedup")


def test_survives_wbf():
    from src.detection.model import fuse_detections_wbf

    by_model = {
        SEG_V2: [
            {
                "class_name": "crack",
                "confidence": 0.8,
                "confidence_calibrated": 0.9,
                "bbox": [10, 10, 200, 200],
                "mask": None,
                "area_pixels": 36100,
            }
        ],
        "pavescan_rdd2022": [
            {
                "class_name": "crack",
                "confidence": 0.6,
                "bbox": [12, 12, 198, 198],
                "mask": None,
                "area_pixels": 34596,
            }
        ],
    }
    fused = fuse_detections_wbf(by_model, (500, 500, 3))
    assert len(fused) == 1
    assert fused[0].get("confidence_calibrated") == 0.9, (
        "calibrated confidence lost through WBF fusion"
    )
    print("[OK] calibrated confidence recovered through WBF fusion")


if __name__ == "__main__":
    test_shipped_table_loads()
    test_unknown_model_has_no_table()
    test_calibrated_values_sane()
    test_apply_stamps_only_calibrated_models()
    test_survives_iou_dedup()
    test_survives_wbf()
    print("\nAll calibration wiring smoke tests passed.")
