"""Per-detection manhole/utility-cover likelihood scoring.

Sewer and utility covers get detected as potholes (and occasionally cracks)
on real dashcam footage: they are dark, round, and sit on the road surface.
This module judges each detection individually and tags likely covers — it
NEVER deletes a detection and NEVER masks out image regions:

- A flagged detection stays in the results with ``manhole_suspect=True`` and a
  downgraded confidence (original kept in ``confidence_raw``) so a real pothole
  misjudged as a cover is still visible for review.
- Reports treat flagged detections as infrastructure, not damage: they are
  excluded from PCI scoring (src/reporting/generator.py).

FLAGGING REQUIRES THE TRAINED JUDGE (``models/manhole_judge.pt``). The
heuristic blend below (ellipse fit, solidity, compactness, bbox fill) was
measured on real scan footage (2026-08-20, scan_20260815-072223_404a) and
CANNOT separate covers from faint cracks on noisy asphalt: Otsu fabricates a
solid box-filling "dark region" out of asphalt speckle, and a real crack
scored 0.88 while a confirmed manhole scored 0.80 — no threshold orders them
correctly. Rim-edge coverage, intensity z-score, and texture change were
measured too; none separate. So without the trained judge this module stamps
informational scores but never flags — a false "manhole" flag would suppress
real damage from PCI, the one failure mode this module must not have.

The heuristic still earns its keep as a candidate PROPOSER: anything scoring
high is worth a human look or a training label, and the physical pre-gates
(dark core, elongation) run before the CNN exactly like the shadow judge's
darkness gate.
"""

import warnings
from pathlib import Path

import cv2
import numpy as np

from .shadow_filter import _dark_core_mask, crop_for_judge

# Trained judge flag threshold. Calibrated 2026-08-20 and re-measured
# 2026-08-23 (scripts/eval_manhole_judge.py, scan_20260815-072223_404a): at
# 0.80, ZERO of the 598 non-cover detections flag — worst real damage scores
# 0.731 — while 8 of 14 verified cover sightings flag. Conservative on
# purpose: a flagged real pothole would be suppressed from PCI, the one
# failure mode this module must not have. Missed covers stay visible.
#
# Correction (2026-08-23): the 0.775 top offender was recorded here as "one
# cast-shadow FP". It is not — it is the same hatched cover as f00466 seen one
# frame earlier (the box moves down-frame and doubles in width, 92 -> 183 px,
# as the car halves the distance), i.e. an unlabelled 15th cover sighting. The
# threshold basis is unchanged either way, but the judge was nearly-RIGHT
# there, not nearly-wrong.
#
# 8/14 is the measured CEILING, not a tuning gap: 11 retrained configurations
# x 3 seeds each, and the most covers reachable at ZERO damage false positives
# is 8/14 for every model tried, with these weights holding the best margin.
# Every missed sighting is a 4:1-10:1 grazing-angle cover, which is what a
# faint transverse crack looks like at this crop size. Raising recall needs
# more real labelled covers, not more synthetic tuning.
MANHOLE_JUDGE_THRESHOLD = 0.80

# Same location model.py uses (kept local: model.py imports this module, so
# importing MODELS_DIR from it would be a cycle).
_MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"

# Trained manhole-judge classifier. When the file exists, score_manhole uses
# its probability and flagging becomes possible; without it, scores are
# informational only (see module docstring).
MANHOLE_JUDGE_PATH = _MODELS_DIR / "manhole_judge.pt"

_judge_cache: list = []  # [model] once loaded; [None] if load failed/absent

# Judge input geometry. Covers and grates seen at dashcam grazing angles are
# 4:1 to 10:1 wide — every one of the six sightings the 2026-08-20 judge missed
# is in that shape family (measured 2026-08-23). The shadow judge's square
# 64x64 resize compresses their width roughly 5x more than their height, which
# aliases away the periodic rib/rim texture that is the only cue separating a
# grate from a transverse crack. A 160x64 crop keeps it. The judge CNN ends in
# AdaptiveAvgPool2d(1), so the wider input needs no architecture change.
#
# Deliberately NOT a change to shadow_filter.crop_for_judge: that crop spec is
# baked into the trained shadow judge and must not move.
MANHOLE_CROP_W = 160
MANHOLE_CROP_H = 64

# Which crop the INSTALLED models/manhole_judge.pt was trained with. The CNN
# accepts either shape, so a mismatch fails silently with plausible-looking
# scores — this constant and the weights file must always change together.
MANHOLE_JUDGE_CROP = "square"


def crop_for_manhole_judge(image_bgr: np.ndarray, bbox) -> np.ndarray | None:
    """Manhole-judge input crop: bbox + 30% pad, resized to a wide canvas.

    Same padding contract as ``shadow_filter.crop_for_judge`` so both judges
    still see the same region of the image — only the output shape differs.
    Shared by training (scripts/train_manhole_judge.py) and inference so the
    two can never drift apart.
    """
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = (round(float(v)) for v in bbox)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    pad_x = max(12, (x2 - x1) * 3 // 10)
    pad_y = max(12, (y2 - y1) * 3 // 10)
    px1, py1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    px2, py2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
    crop = image_bgr[py1:py2, px1:px2]
    if crop.size == 0:
        return None
    return cv2.resize(
        crop, (MANHOLE_CROP_W, MANHOLE_CROP_H), interpolation=cv2.INTER_AREA
    )


# Confidence multiplier for flagged detections (downgrade, never delete).
MANHOLE_CONF_FACTOR = 0.5

# Heuristic signal weights (sum to 1.0) — candidate-proposal score only.
_W_ELLIPSE = 0.40
_W_SOLIDITY = 0.25
_W_COMPACTNESS = 0.20
_W_FILL = 0.15

# Fitted-ellipse minor/major axis ratio below which the region is a sliver
# (crack/shadow band), ramping to full credit at the upper bound. Dashcam
# perspective squashes distant covers, but never this far.
_ELONGATION_MIN = 0.12
_ELONGATION_FULL = 0.28

# Same far-field deployment scope as the shadow judge: a detection covering
# more than this fraction of the image is a close-up crop where these
# photometric cues are ambiguous. Never scored.
_MAX_AREA_FRAC = 0.04

# The dark region must be at least this many pixels for shape statistics
# (ellipse fit, perimeter) to mean anything.
_MIN_CONTOUR_AREA = 60


def _load_judge():
    """Lazy-load the TorchScript judge; None when absent or unloadable.

    A file that exists but will not load is reported, never swallowed. Failing
    open is the correct behaviour, but a fail-open judge that says nothing is
    indistinguishable from a working one: flagging silently stops, covers go
    back to counting as damage, and PCI moves with no visible cause. The
    Detection page reads judge_status() to tell the two apart.
    """
    if not _judge_cache:
        model = None
        if MANHOLE_JUDGE_PATH.exists():
            try:
                import torch

                model = torch.jit.load(str(MANHOLE_JUDGE_PATH), map_location="cpu")
                model.eval()
            except (RuntimeError, OSError, ValueError) as e:
                model = None  # informational scores only, and say so
                warnings.warn(
                    f"manhole judge at {MANHOLE_JUDGE_PATH} exists but failed to "
                    f"load ({e}); cover flagging is DISABLED and utility covers "
                    f"will count toward PCI as damage.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        _judge_cache.append(model)
    return _judge_cache[0]


def judge_status() -> str:
    """ "ready" | "absent" | "unloadable" — why flagging is or is not possible."""
    if _load_judge() is not None:
        return "ready"
    return "absent" if not MANHOLE_JUDGE_PATH.exists() else "unloadable"


def _judge_probability(image_bgr: np.ndarray, bbox) -> float | None:
    model = _load_judge()
    if model is None:
        return None
    crop = (
        crop_for_manhole_judge(image_bgr, bbox)
        if MANHOLE_JUDGE_CROP == "wide"
        else crop_for_judge(image_bgr, bbox)
    )
    if crop is None:
        return None
    import torch

    x = torch.from_numpy(crop.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        return float(torch.sigmoid(model(x)))


def _smoothstep(x: float, lo: float, hi: float) -> float:
    """Linear ramp clamped to [0, 1]."""
    if hi <= lo:
        return 1.0 if x >= hi else 0.0
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


def _score_manhole(image_bgr: np.ndarray, detection: dict) -> dict:
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = (round(float(v)) for v in detection["bbox"])
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return {"score": 0.0, "signals": {"reason": "bbox too small"}}
    if ((x2 - x1) * (y2 - y1)) / float(h * w) > _MAX_AREA_FRAC:
        return {"score": 0.0, "signals": {"reason": "close-up (out of scope)"}}

    # Pad by 30% of each dimension (min 12px) — same crop spec as the shadow
    # judge, so both judges see a detection the same way.
    pad_x = max(12, (x2 - x1) * 3 // 10)
    pad_y = max(12, (y2 - y1) * 3 // 10)
    px1, py1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    px2, py2 = min(w, x2 + pad_x), min(h, y2 + pad_y)

    gray = cv2.cvtColor(image_bgr[py1:py2, px1:px2], cv2.COLOR_BGR2GRAY)
    inner = (x1 - px1, y1 - py1, x2 - px1, y2 - py1)

    core = _dark_core_mask(gray, inner)
    if core is None:
        return {"score": 0.0, "signals": {"reason": "no dark core"}}

    # Cover lids carry embossed patterns that punch holes in the Otsu mask;
    # close them so the outline statistics see one solid region.
    core = cv2.morphologyEx(core, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    contours, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return {"score": 0.0, "signals": {"reason": "no contour"}}
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    if area < _MIN_CONTOUR_AREA or len(contour) < 5:
        return {"score": 0.0, "signals": {"reason": "dark region too small"}}

    # --- elongation gate off the fitted ellipse ------------------------------
    # Physical precondition that runs BEFORE the CNN: a sliver can never be a
    # cover, whatever a classifier thinks.
    ellipse = cv2.fitEllipse(contour)
    ax_a, ax_b = ellipse[1]
    if max(ax_a, ax_b) <= 0:
        return {"score": 0.0, "signals": {"reason": "degenerate ellipse"}}
    elongation = min(ax_a, ax_b) / max(ax_a, ax_b)
    gate = _smoothstep(elongation, _ELONGATION_MIN, _ELONGATION_FULL)
    if gate == 0.0:
        return {
            "score": 0.0,
            "signals": {
                "elongation": round(elongation, 3),
                "reason": "sliver (crack/band)",
            },
        }

    # Trained judge is the only scorer allowed to flag (module docstring).
    prob = _judge_probability(image_bgr, detection["bbox"])
    if prob is not None:
        return {
            "score": round(prob, 3),
            "flag_threshold": MANHOLE_JUDGE_THRESHOLD,
            "signals": {
                "judge": "cnn",
                "prob": round(prob, 3),
                "elongation": round(elongation, 3),
            },
        }

    # --- heuristic blend: informational / candidate-proposal only ------------
    # 1. ellipse fit (IoU of dark region vs its fitted ellipse)
    region_mask = np.zeros_like(core)
    cv2.drawContours(region_mask, [contour], -1, 1, -1)
    ellipse_mask = np.zeros_like(core)
    cv2.ellipse(ellipse_mask, ellipse, 1, -1)
    inter = float(np.logical_and(region_mask, ellipse_mask).sum())
    union = float(np.logical_or(region_mask, ellipse_mask).sum())
    ellipse_iou = inter / union if union else 0.0

    # 2. solidity
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    solidity = area / hull_area if hull_area else 0.0

    # 3. compactness
    perimeter = float(cv2.arcLength(contour, True))
    compactness = 4.0 * np.pi * area / (perimeter * perimeter) if perimeter else 0.0
    compactness = float(np.clip(compactness, 0.0, 1.0))

    # 4. bbox fill
    ix1, iy1, ix2, iy2 = inner
    fill = area / max((ix2 - ix1) * (iy2 - iy1), 1)
    fill = float(np.clip(fill, 0.0, 1.0))

    score = gate * (
        _W_ELLIPSE * ellipse_iou
        + _W_SOLIDITY * solidity
        + _W_COMPACTNESS * compactness
        + _W_FILL * fill
    )

    return {
        "score": round(float(score), 3),
        "signals": {
            "ellipse_iou": round(ellipse_iou, 3),
            "solidity": round(solidity, 3),
            "compactness": round(compactness, 3),
            "fill": round(fill, 3),
            "elongation": round(elongation, 3),
        },
    }


def score_manhole(image_bgr: np.ndarray, detection: dict) -> dict:
    """Compute the manhole-likelihood score for one detection.

    Returns {"score": float in [0, 1], "signals": {...}}, plus
    ``"flag_threshold"`` when the trained judge ran (only then may the score
    trigger a flag). Fail-open: any unexpected error scores 0 (same
    blanket-except stance as road_gating), so the worst case is today's
    behavior.
    """
    try:
        return _score_manhole(image_bgr, detection)
    except Exception as e:  # noqa: BLE001 — judging must never break inference
        return {"score": 0.0, "signals": {"reason": f"error: {e}"}}


def flag_suspected_manholes(
    image_bgr: np.ndarray,
    detections: list[dict],
    threshold: float | None = None,
    conf_factor: float = MANHOLE_CONF_FACTOR,
) -> list[dict]:
    """Stamp every detection with its manhole score; tag + downgrade suspects.

    Flagging happens only when the trained judge scored the detection (its
    result carries ``flag_threshold``) or when an explicit ``threshold`` is
    passed — the heuristic blend never flags on its own (module docstring).

    Mutates the detection dicts in place (same contract as
    flag_suspected_shadows):
    - every detection gets ``manhole_score`` and ``manhole_signals``
    - suspects get ``manhole_suspect=True``, original confidence preserved in
      ``confidence_raw`` (setdefault — the shadow judge runs first and its
      pre-downgrade value must survive), and ``confidence`` multiplied by
      ``conf_factor``.
    Never removes a detection. Returns the same list.
    """
    for det in detections:
        result = score_manhole(image_bgr, det)
        det["manhole_score"] = result["score"]
        det["manhole_signals"] = result["signals"]
        cut = threshold if threshold is not None else result.get("flag_threshold")
        if cut is not None and result["score"] >= cut:
            det["manhole_suspect"] = True
            det.setdefault("confidence_raw", det["confidence"])
            det["confidence"] = det["confidence"] * conf_factor
    return detections
