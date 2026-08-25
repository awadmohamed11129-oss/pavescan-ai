"""Per-detection pothole confirmation.

`classify_safety_priority` Rule 1 sends every Pothole-class detection to
CRITICAL with no gate on confidence, severity or size. On the bundled demo scan
that is 18 CRITICALs and not one of them is a pothole -- they are utility
covers, grates, seams and transverse cracks seen at a grazing angle. The
recruiter-facing Report prints "Emergency repair: pothole poses immediate
danger to all road users" eighteen times.

This module exists to earn that sentence back. It judges each Pothole-class
detection individually and marks the ones that look like a real pothole:

- a confirmed detection gets ``pothole_confirmed=True``, which is the only
  thing allowed to put a pothole in CRITICAL;
- everything else keeps its detection and its "suspected pothole" tier.

THIS MODULE IS THE OPPOSITE POLARITY TO THE OTHER TWO JUDGES, and the
difference is deliberate. `shadow_filter` and `manhole_filter` SUPPRESS: they
flag a detection and halve its confidence, so a wrong flag hides real damage.
This one PROMOTES: it never deletes a detection, never touches ``confidence``,
and its silence costs nothing, because an unconfirmed pothole still reports as
"suspected pothole -- field-verify". A judge that says nothing simply leaves
today's honest default in place. That asymmetry is why there is no confidence
downgrade here and no heuristic fallback: confirming is the only power it has,
so confirming is the only thing it is allowed to get wrong.

CONFIRMATION REQUIRES THE TRAINED JUDGE (``models/pothole_judge.pt``). There is
no heuristic path, and that is not an omission. T6 measured the two obvious
hand-built gates on real footage (2026-08-23): the two real potholes then
believed to be in the built-in samples scored confidence 0.220 and 0.248 with
box aspect 1.44 and 2.67, sitting INSIDE the false-positive band on both axes
(conf 0.064-0.295, aspect 1.48-3.59). Forward-camera foreshortening flattens a
genuine pothole into the same wide thin shape as a sealed seam. No threshold on
confidence or shape orders them correctly, so none is offered.

The physical pre-gates below are scope guards only -- a box too small to judge,
or so large it is a close-up rather than a road-scene detection. There is
deliberately NO elongation gate, unlike `manhole_filter`: a real dashcam pothole
IS elongated, so that gate would reject exactly what this module is for.

See docs/model-cards/pothole-judge.md for what "confirmed" does and does not
mean, and for the measured limits of the shipped state.
"""

import warnings
from pathlib import Path

import numpy as np

from .shadow_filter import crop_for_judge

# The only classes this module will ever confirm. A crack detection must never
# be promoted into a pothole: the judge answers "is this box a pothole", not
# "is there a pothole nearby", and the priority ladder reads the answer as a
# licence to print an emergency-repair instruction.
POTHOLE_CLASSES = frozenset({"D40", "Pothole"})

# Operating threshold. Calibrated 2026-08-24 (scripts/eval_pothole_judge.py) --
# see the model card for the frontier table and the split discipline behind it.
POTHOLE_JUDGE_THRESHOLD = 0.90

# Same location model.py uses (kept local: model.py imports this module, so
# importing MODELS_DIR from it would be a cycle).
_MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"

POTHOLE_JUDGE_PATH = _MODELS_DIR / "pothole_judge.pt"

_judge_cache: list = []  # [model] once loaded; [None] if load failed/absent

# Which crop the INSTALLED weights were trained with. The CNN ends in
# AdaptiveAvgPool2d(1) and so accepts either shape, which means a mismatch fails
# SILENTLY with plausible-looking scores -- this constant and the weights file
# must always change together. Same guard as manhole_filter.MANHOLE_JUDGE_CROP.
POTHOLE_JUDGE_CROP = "square"

# Scope guards. A detection covering more than this fraction of the frame is a
# close-up photo, not a road-scene detection, and the judge was trained on
# neither. Matches the shadow and manhole judges' deployment scope.
_MAX_AREA_FRAC = 0.04

# Below this the crop is mostly padding and the CNN is reading interpolation.
_MIN_BOX_PX = 8


def _load_judge():
    """Lazy-load the judge; None when absent or unloadable.

    A file that exists but will not load is reported, never swallowed. Failing
    open is correct here -- nothing gets confirmed, which is exactly today's
    behaviour -- but failing open SILENTLY is not: confirmation would just stop,
    every pothole would sit at "suspected" forever, and the Detection page would
    still show an enabled toggle. judge_status() is what tells the two apart.
    """
    if not _judge_cache:
        model = None
        if POTHOLE_JUDGE_PATH.exists():
            try:
                from .judge_net import load_judge_weights

                model = load_judge_weights(POTHOLE_JUDGE_PATH)
            except (RuntimeError, OSError, ValueError) as e:
                model = None
                warnings.warn(
                    f"pothole judge at {POTHOLE_JUDGE_PATH} exists but failed to "
                    f"load ({e}); pothole confirmation is DISABLED and every "
                    "pothole will report as suspected, never confirmed.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        _judge_cache.append(model)
    return _judge_cache[0]


def judge_status() -> str:
    """ "ready" | "absent" | "unloadable" -- why confirmation is or is not possible."""
    if _load_judge() is not None:
        return "ready"
    return "absent" if not POTHOLE_JUDGE_PATH.exists() else "unloadable"


def _judge_probability(image_bgr: np.ndarray, bbox) -> float | None:
    model = _load_judge()
    if model is None:
        return None
    crop = crop_for_judge(image_bgr, bbox)
    if crop is None:
        return None
    import torch

    x = torch.from_numpy(crop.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        return float(torch.sigmoid(model(x)))


def _score_pothole(image_bgr: np.ndarray, detection: dict) -> dict:
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = (round(float(v)) for v in detection["bbox"])
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    if x2 - x1 < _MIN_BOX_PX or y2 - y1 < _MIN_BOX_PX:
        return {"score": 0.0, "signals": {"reason": "bbox too small"}}
    if ((x2 - x1) * (y2 - y1)) / float(h * w) > _MAX_AREA_FRAC:
        return {"score": 0.0, "signals": {"reason": "close-up (out of scope)"}}

    prob = _judge_probability(image_bgr, detection["bbox"])
    if prob is None:
        # No judge, no confirmation. Deliberately not a heuristic score: an
        # informational number here would eventually be read as evidence, and
        # T6 showed the hand-built signals do not separate.
        return {"score": 0.0, "signals": {"reason": "no trained judge"}}

    return {
        "score": round(prob, 3),
        "flag_threshold": POTHOLE_JUDGE_THRESHOLD,
        "signals": {"judge": "cnn", "prob": round(prob, 3)},
    }


def score_pothole(image_bgr: np.ndarray, detection: dict) -> dict:
    """Pothole likelihood for one detection.

    Returns {"score": float in [0, 1], "signals": {...}}, plus
    ``"flag_threshold"`` when the trained judge actually ran (only then may the
    score confirm anything).

    Fail-open: any unexpected error scores 0, same blanket-except stance as
    score_manhole and road_gating. This wrapper is load-bearing -- an unwrapped
    judge once ended whole scans, and the worst case here has to be "nothing is
    confirmed", which is precisely the behaviour that exists without the module.
    """
    try:
        return _score_pothole(image_bgr, detection)
    except Exception as e:  # noqa: BLE001 -- judging must never break inference
        return {"score": 0.0, "signals": {"reason": f"error: {e}"}}


def confirm_potholes(
    image_bgr: np.ndarray,
    detections: list[dict],
    threshold: float | None = None,
) -> list[dict]:
    """Stamp every Pothole-class detection with its score; confirm the strong ones.

    Mutates the detection dicts in place:
    - Pothole-class detections get ``pothole_score`` and ``pothole_signals``
    - those at or above the threshold also get ``pothole_confirmed=True``

    Non-pothole classes are not touched at all -- not even a score -- so this
    function cannot move any other class's priority. Confirmation happens only
    when the trained judge scored the detection (its result carries
    ``flag_threshold``) or when an explicit ``threshold`` is passed.

    Never removes a detection and never changes ``confidence``. Returns the same
    list.
    """
    for det in detections:
        if det.get("class_name") not in POTHOLE_CLASSES:
            continue
        result = score_pothole(image_bgr, det)
        det["pothole_score"] = result["score"]
        det["pothole_signals"] = result["signals"]
        cut = threshold if threshold is not None else result.get("flag_threshold")
        if cut is not None and result["score"] >= cut:
            det["pothole_confirmed"] = True
    return detections
