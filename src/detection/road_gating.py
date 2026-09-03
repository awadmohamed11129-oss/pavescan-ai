"""Road-surface gating — filter detections to the drivable road area.

Kills the dashcam false-positive modes seen on real footage (windshield
reflections, own car body, other vehicles, sidewalk cracks, curb/crosswalk
elevation edges) by keeping only detections that sit on a road mask.

Locked design (HANDOFF-dashcam.md section 2):
- FAIL-OPEN: gate only when the road mask covers > ROAD_COVERAGE_THRESHOLD of
  the image; otherwise (low coverage, missing model, inference error) return
  every detection untouched. Worst case = current behavior.
- Holes inside the road region are filled BEFORE gating — damaged pavement
  classifies as "not road", and that damage is exactly what we want to keep.
- An optional hood mask (auto-calibrated per clip, see hood_calibration.py)
  is subtracted AFTER hole-filling so the fill never re-includes the hood.
"""

from pathlib import Path

import cv2
import numpy as np

from .taxonomy import MODELS_DIR

# Fail-open floor: gate only when the road mask covers more than this fraction
# of the gateable (non-hood) area. The scene guard (SKY_MIN_FRACTION below)
# already rejects non-road-scene images, so this floor's job is road scenes
# where the model can't find usable road (spike's winter shot: 6%). Real driving
# frames measure 0.12-0.34 of non-hood area (all 7 clips, 2026-08-17) — the
# locked "~20%" was calibrated on full-frame coverage before hood exclusion;
# 10% of non-hood area is the equivalent operating point.
ROAD_COVERAGE_THRESHOLD = 0.10

# A detection survives gating when at least this fraction of its area (seg mask
# when available, else bbox) lies on the road mask. Boundary cracks straddle
# the road edge, so this is deliberately looser than 0.5.
MIN_ROAD_OVERLAP = 0.30

# Road model file — dropped into models/ like the detector weights (git-ignored).
# SegFormer-b2-cityscapes, ONNX export (scripts/roadseg_export.py): bake-off winner
# on real M95 frames 2026-08-17 — Cityscapes "road" semantic keeps crosswalks and
# all lanes, unlike BDD100K "drivable area" (ego-lane only, rejected).
ROAD_MODEL_FILE = "roadseg_segformer_b2.onnx"
ROAD_MODEL_INPUT = 512  # matches SegformerImageProcessor default used in the bake-off
CITYSCAPES_ROAD_ID = 0
CITYSCAPES_SKY_ID = 10
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Scene guard: gating applies to forward-looking SCENE imagery, never to surface
# close-ups. On close-up pavement/concrete crops the road model hallucinates
# fragmented high-confidence "road" and gating removes real cracks (measured
# 2026-08-17: 8 real-damage losses on the 113-image eval set; neither coverage
# nor softmax confidence separates them). Sky presence does, perfectly: every
# real dashcam/standing frame measured >= 0.139 sky fraction, every close-up
# exactly 0.000. Below this floor the image gets no road mask (fail-open).
SKY_MIN_FRACTION = 0.02

_road_session = None  # lazily created ONNX Runtime session, cached per process
_road_session_failed = False


def fill_road_holes(mask: np.ndarray) -> np.ndarray:
    """Fill enclosed holes in a binary road mask (uint8, 0/255).

    Damaged patches (potholes, alligator cracking) segment as "not road" and
    punch holes in the road region; filling them keeps that damage gateable.
    A morphological close first seals thin gaps so flood fill can't leak into
    a hole through a one-pixel channel.
    """
    if mask is None or mask.size == 0 or not mask.any():
        return mask

    h, w = mask.shape[:2]
    k = max(3, int(0.01 * max(h, w)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Flood-fill the background from outside the image (1px zero pad guarantees
    # the seed is background even when road touches every border); anything the
    # fill can't reach and isn't road = enclosed hole.
    flood = cv2.copyMakeBorder(closed, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    ff_mask = np.zeros((h + 4, w + 4), dtype=np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood[1:-1, 1:-1])
    return cv2.bitwise_or(closed, holes)


def road_coverage(
    mask: np.ndarray | None, hood_mask: np.ndarray | None = None
) -> float:
    """Fraction of gateable pixels the road mask covers (0.0 when unavailable).

    The hood region can never be road, so it is excluded from the denominator —
    otherwise a large hood (34% of frame on the repositioned Aug-16 camera)
    dilutes coverage below the fail-open floor and silently disables gating
    on exactly the footage it was built for (measured 2026-08-17).
    """
    if mask is None or mask.size == 0:
        return 0.0
    if hood_mask is None:
        return float((mask > 0).mean())
    gateable = hood_mask == 0
    total = int(gateable.sum())
    if total == 0:
        return 0.0
    return float((mask[gateable] > 0).sum() / total)


def detection_road_overlap(det: dict, road_mask: np.ndarray) -> float:
    """Fraction of a detection's area lying on the road mask.

    Uses the segmentation mask when present (resized to frame resolution,
    same as _draw_detections does), else the bounding box.
    """
    h, w = road_mask.shape[:2]
    det_mask = det.get("mask")
    if det_mask is not None and det_mask.any():
        if det_mask.shape[:2] != (h, w):
            det_mask = cv2.resize(det_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        det_pixels = det_mask > 0
        total = int(det_pixels.sum())
        if total == 0:
            return 0.0
        on_road = int((road_mask[det_pixels] > 0).sum())
        return on_road / total

    x1, y1, x2, y2 = (round(v) for v in det["bbox"])
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    region = road_mask[y1:y2, x1:x2]
    return float((region > 0).mean())


def gate_detections(
    detections: list[dict],
    road_mask: np.ndarray | None,
    hood_mask: np.ndarray | None = None,
    coverage_threshold: float = ROAD_COVERAGE_THRESHOLD,
    min_overlap: float = MIN_ROAD_OVERLAP,
) -> tuple[list[dict], dict]:
    """Filter detections to the road surface, fail-open.

    Args:
        detections: raw detection dicts (bbox, optional mask).
        road_mask: binary road mask at frame resolution, or None (fail-open).
        hood_mask: optional binary static-hood mask, subtracted after hole-fill.
        coverage_threshold: fail-open floor on road coverage.
        min_overlap: per-detection road-overlap keep rule.

    Returns:
        (kept_detections, info) where info records whether gating applied,
        the measured coverage, and the removed detections with their overlap
        scores (for transparency in the UI and eval harnesses).
    """
    info = {
        "applied": False,
        "coverage": 0.0,
        "removed": [],
        "kept": len(detections),
    }
    if road_mask is None:
        return detections, info

    effective = fill_road_holes(road_mask)
    if hood_mask is not None:
        effective = cv2.bitwise_and(effective, cv2.bitwise_not(hood_mask))

    coverage = road_coverage(effective, hood_mask=hood_mask)
    info["coverage"] = round(coverage, 4)
    if coverage <= coverage_threshold:
        return detections, info

    kept = []
    removed = []
    for det in detections:
        overlap = detection_road_overlap(det, effective)
        det["road_overlap"] = round(overlap, 4)
        if overlap >= min_overlap:
            kept.append(det)
        else:
            removed.append(det)

    info["applied"] = True
    info["kept"] = len(kept)
    info["removed"] = removed
    return kept, info


# ---------------------------------------------------------------------------
# Road-mask inference (winner of the 2026-08-17 bake-off on real M95 frames)
# ---------------------------------------------------------------------------


def _get_road_session():
    """Load the road model once per process; None when unavailable.

    The CPU memory arena is switched OFF deliberately, and it is the single
    largest memory decision in this repo. onnxruntime's default allocator keeps
    every block it ever grew: measured on the bundled demo (2026-09-03), one
    1200x675 road mask took the process from 186 MB to 878 MB and four masks to
    1120 MB, and none of it came back. With the arena off the same four masks
    settle at 193 MB — the transient forward pass still touches ~630 MB, but it
    is released instead of hoarded.

    That difference is what decides whether this app fits a 690 MB-1 GB
    container, so the flag is not a micro-optimisation and must not be dropped
    as one. Numbers and the command that produced them:
    `deploy/bench/mem-baseline-2026-09-03.json` vs `mem-lite-2026-09-03.json`.
    """
    global _road_session, _road_session_failed
    if _road_session is not None or _road_session_failed:
        return _road_session
    model_path = Path(MODELS_DIR) / ROAD_MODEL_FILE
    if not model_path.exists():
        _road_session_failed = True
        return None
    try:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.enable_cpu_mem_arena = False
        _road_session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
    except Exception:  # noqa: BLE001 — any load failure must fail open (locked design)
        _road_session_failed = True
        return None
    return _road_session


def compute_road_mask(image: np.ndarray) -> np.ndarray | None:
    """Segment the road surface of a BGR frame (Cityscapes "road" class).

    Returns a binary uint8 mask (0/255) at frame resolution, or None when the
    road model is unavailable or fails — callers fail open on None.
    """
    session = _get_road_session()
    if session is None:
        return None
    try:
        h, w = image.shape[:2]
        square = cv2.resize(
            image, (ROAD_MODEL_INPUT, ROAD_MODEL_INPUT), interpolation=cv2.INTER_LINEAR
        )
        rgb = cv2.cvtColor(square, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = ((rgb - _IMAGENET_MEAN) / _IMAGENET_STD).transpose(2, 0, 1)[None]
        logits = session.run(["logits"], {"pixel_values": tensor})[0]
        pred = logits[0].argmax(axis=0).astype(np.uint8)
        if (pred == CITYSCAPES_SKY_ID).mean() < SKY_MIN_FRACTION:
            return None  # surface close-up, not a road scene — fail open
        road = (pred == CITYSCAPES_ROAD_ID).astype(np.uint8) * 255
        return cv2.resize(road, (w, h), interpolation=cv2.INTER_NEAREST)
    except Exception:  # noqa: BLE001 — any inference failure must fail open (locked design)
        return None


def apply_road_gating(
    detections: list[dict],
    image: np.ndarray,
    road_mask: np.ndarray | None = None,
    hood_mask: np.ndarray | None = None,
) -> tuple[list[dict], dict]:
    """Convenience wrapper: compute the road mask (unless given) and gate.

    The future dashcam video pipeline passes a precomputed per-clip road_mask/
    hood_mask; the app's per-image path lets this compute the mask itself.
    """
    if road_mask is None:
        road_mask = compute_road_mask(image)
    return gate_detections(detections, road_mask, hood_mask=hood_mask)
