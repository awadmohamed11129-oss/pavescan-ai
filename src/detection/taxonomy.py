"""Defect taxonomy, model paths, and pure-Python detection helpers.

Deliberately imports nothing but the stdlib. This is the module the Streamlit
demo path (Map, Report) and the headless workers may import without paying for
cv2, numpy, ultralytics or torch — importing model.py for these constants used
to cost ~1.6 s and ~250 MB of RSS to read a dict of colour codes.

It is also a graph sink: it imports nothing from this package, which is what
dissolves the model<->clustering and model<->road_gating import cycles that
model.py works around with function-local imports.

Rule for this file: if a symbol needs numpy, cv2 or ultralytics, it does not
belong here — it belongs in model.py.
"""

from __future__ import annotations

from pathlib import Path

# Where trained models live
MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"

# Structural failure types: these indicate the pavement structure itself is failing.
# ANY detection of these at ANY size is safety-relevant.
STRUCTURAL_FAILURE_TYPES = {
    "D40",
    "Pothole",  # Active structural failure
    "D20",
    "Alligator_Crack",  # Fatigue cracking → imminent structural failure
}

# The two spellings of the same defect: D40 is the RDD2022 class code, Pothole
# the segmentation model's name. Safety priority treats them identically.
POTHOLE_CLASSES = {"D40", "Pothole"}

# Safety priority levels — answers "what to fix FIRST" (separate from severity).
#
# There is deliberately no `timeline` here any more. Until B-Phase 7 each level
# carried an invented one ("Immediate — within 24-48 hours", "Planned — within
# 1-3 months") that no standard backs and that a city engineer would not
# recognise. Ontario legislates repair timelines in O. Reg. 239/02, keyed by
# defect type and highway class rather than by our priority buckets, so the
# timeline now comes from `src/reporting/mms.py` per defect and this dict says
# only what it can defend: an ordering and a recommended action.
SAFETY_PRIORITIES = {
    "critical": {
        "label": "CRITICAL",
        "color_hex": "#FF1744",  # Red
        "color_bgr": (68, 23, 255),  # BGR for OpenCV
        "icon": "\u26a0\ufe0f",
        "order": 0,  # Sort order (0 = first)
        "action": "Emergency repair or barricade required",
    },
    "urgent": {
        "label": "URGENT",
        "color_hex": "#FF9100",  # Orange
        "color_bgr": (0, 145, 255),
        "icon": "\U0001f7e0",
        "order": 1,
        "action": "Schedule priority maintenance",
    },
    "monitor": {
        "label": "MONITOR",
        "color_hex": "#FFC400",  # Amber
        "color_bgr": (0, 196, 255),
        "icon": "\U0001f7e1",
        "order": 2,
        "action": "Include in next maintenance cycle",
    },
    "routine": {
        "label": "ROUTINE",
        "color_hex": "#00C853",  # Green
        "color_bgr": (83, 200, 0),
        "icon": "\U0001f7e2",
        "order": 3,
        "action": "Log and monitor at next inspection",
    },
}


def compute_iou(box_a: list, box_b: list) -> float:
    """Compute Intersection over Union between two [x1, y1, x2, y2] boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    if intersection == 0:
        return 0.0

    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def is_suspected_pothole(detection: dict) -> bool:
    """A pothole-class detection no judge has confirmed and no judge has excused.

    Cover-flagged detections are not potholes at all as far as this counter is
    concerned - the trained manhole judge already called them infrastructure.
    """
    return (
        detection.get("class_name") in POTHOLE_CLASSES
        and detection.get("pothole_confirmed") is not True
        and not detection.get("manhole_suspect")
    )


def is_confirmed_pothole(detection: dict) -> bool:
    """Confirmed by the trained pothole judge. Nothing sets this before Lane B."""
    return (
        detection.get("class_name") in POTHOLE_CLASSES
        and detection.get("pothole_confirmed") is True
        and not detection.get("manhole_suspect")
    )


# The defect viewer's ordering, in one place. It was copied into 5_Scans.py,
# build_demo_assets.py and test_demo_samples.py, and the copies are exactly
# what test_top_defects_all_have_a_bundled_thumbnail exists to catch drifting.
_SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}


def defect_sort_key(detection: dict) -> tuple:
    """Worst first, and within a band the defects that need a person first.

    A suspected pothole outranks the rest of its priority band: it is the one
    finding on the page asking someone to go and look at it.
    """
    priority = detection.get("safety_priority", "routine")
    return (
        SAFETY_PRIORITIES.get(priority, SAFETY_PRIORITIES["routine"])["order"],
        0 if is_suspected_pothole(detection) else 1,
        _SEVERITY_ORDER.get(detection.get("severity", "low"), 9),
        -detection.get("confidence", 0.0),
    )


def summarize_detections(detections: list[dict]) -> dict:
    """Produce a summary of detection results including safety priority breakdown."""
    if not detections:
        return {
            "total_detections": 0,
            "by_severity": {"low": 0, "medium": 0, "high": 0},
            "by_priority": {"critical": 0, "urgent": 0, "monitor": 0, "routine": 0},
            "by_class": {},
            "avg_confidence": 0.0,
            "cluster_risk": False,
            "has_structural_failure": False,
            "suspected_potholes": 0,
            "confirmed_potholes": 0,
        }

    by_severity = {"low": 0, "medium": 0, "high": 0}
    by_priority = {"critical": 0, "urgent": 0, "monitor": 0, "routine": 0}
    by_class: dict[str, int] = {}
    has_structural = False

    for d in detections:
        by_severity[d.get("severity", "low")] += 1
        priority = d.get("safety_priority", "routine")
        by_priority[priority] = by_priority.get(priority, 0) + 1
        by_class[d["class_name"]] = by_class.get(d["class_name"], 0) + 1
        if d["class_name"] in STRUCTURAL_FAILURE_TYPES:
            has_structural = True

    # Cluster risk: 6+ defects or 3+ structural
    structural_count = sum(
        1 for d in detections if d["class_name"] in STRUCTURAL_FAILURE_TYPES
    )
    cluster_risk = len(detections) >= 6 or structural_count >= 3

    return {
        "total_detections": len(detections),
        "by_severity": by_severity,
        "by_priority": by_priority,
        "by_class": by_class,
        "avg_confidence": sum(d["confidence"] for d in detections) / len(detections),
        "cluster_risk": cluster_risk,
        "has_structural_failure": has_structural,
        "suspected_potholes": sum(1 for d in detections if is_suspected_pothole(d)),
        "confirmed_potholes": sum(1 for d in detections if is_confirmed_pothole(d)),
    }


def scale_detections(
    detections: list[dict],
    from_size: tuple[int, int] | None,
    to_size: tuple[int, int],
) -> list[dict]:
    """Detection records with their boxes moved into ``to_size``'s pixel space.

    A bounding box is only meaningful next to the frame it was measured on.
    The bundled demo ships its twenty frames re-encoded to 1200 px wide so the
    repository can carry them, while results.json keeps the boxes in the
    2560 x 1440 space the detector ran in. Drawing one on the other put every
    box off the bottom of the canvas -- measured, all twenty frames, zero
    pixels changed -- so "How it finds them" showed a road with nothing found
    on it.

    ``from_size`` is (width, height) of the space the boxes were measured in,
    or None when it is unrecorded. Unrecorded means the frames ARE at detection
    resolution, which is true of every real scan the pipeline writes, so the
    boxes pass through untouched rather than being scaled by a guess.

    Records are copied, never mutated: the app draws from session state and a
    scaled-in-place box would corrupt the record for every later reader.

    Both box-shaped keys move: ``bbox`` on a detection and ``bbox_union`` on a
    cluster record, so a cluster grouped at detection resolution can be drawn
    on a downscaled frame without being regrouped there. Fields measured in
    pixels but not drawn -- ``area_pixels``, ``width_pixels`` -- are deliberately
    left alone: severity and the PCI are derived from them, and moving them
    would move the canonical figures.
    """
    if not from_size:
        return detections
    scale_x = to_size[0] / from_size[0]
    scale_y = to_size[1] / from_size[1]
    if scale_x == 1.0 and scale_y == 1.0:
        return detections

    scaled = []
    for det in detections:
        moved = {
            key: [
                det[key][0] * scale_x,
                det[key][1] * scale_y,
                det[key][2] * scale_x,
                det[key][3] * scale_y,
            ]
            for key in ("bbox", "bbox_union")
            if det.get(key)
        }
        scaled.append({**det, **moved} if moved else det)
    return scaled
