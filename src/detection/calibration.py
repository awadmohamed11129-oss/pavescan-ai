"""Confidence calibration: map raw YOLO confidence to P(true positive).

Tables are fit offline by scripts/calibrate_confidence.py (isotonic fit on a
val split) and ship as JSON in models/. A table only applies to the weights it
was fit on, so detections from uncalibrated models keep raw confidence only.
"""

import json
from pathlib import Path

import numpy as np

MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"

# Model file stem -> calibration table fit for those weights
CALIBRATION_FILES = {
    "pavescan_crack_seg_v2": "calibration_v2_seg.json",
}

_cache: dict[str, dict | None] = {}


def load_calibration(model_stem: str) -> dict | None:
    """Return the calibration table for a model stem, or None if it has none."""
    if model_stem not in _cache:
        table = None
        filename = CALIBRATION_FILES.get(model_stem)
        if filename and (MODELS_DIR / filename).exists():
            table = json.loads((MODELS_DIR / filename).read_text())
        _cache[model_stem] = table
    return _cache[model_stem]


def calibrated_confidence(raw_conf: float, table: dict) -> float:
    """Interpolate raw confidence on the table's isotonic curve."""
    return float(np.interp(raw_conf, table["input_grid"], table["calibrated_grid"]))


def apply_calibration(detections: list[dict], model_stem: str) -> None:
    """Stamp confidence_calibrated on each detection, when a table exists."""
    table = load_calibration(model_stem)
    if table is None:
        return
    for det in detections:
        det["confidence_calibrated"] = calibrated_confidence(det["confidence"], table)
