"""Per-detection shadow-likelihood scoring.

Shadows cast on the road (streetlight columns, poles, cars, overhead wires)
get detected as cracks/potholes on real dashcam footage. This module judges
each detection individually and tags likely shadows — it NEVER deletes a
detection and NEVER masks out image regions:

- A flagged detection stays in the results with ``shadow_suspect=True`` and a
  downgraded confidence (original kept in ``confidence_raw``) so a real crack
  misjudged as shadow is still visible for review.
- Judging is strictly per-detection, so damage INSIDE a shadowed area is still
  detectable — a detection is flagged only when it looks like the shadow
  itself, not because it sits somewhere dark.

Signals (cheap OpenCV ops on the bbox plus a surrounding ring):

1. darkness gate — a shadow FP must be darker than its surround. Not darker →
   score 0, whatever the other signals say.
2. edge softness — shadow borders are penumbra gradients spread over many
   pixels; crack edges are sharp steps. Measured as the median Sobel gradient
   on the dark-region boundary relative to the inside/outside intensity step.
3. texture preservation — a shadow is the same asphalt texture, only darker:
   brightness-normalized high-frequency energy inside the dark region stays
   close to the surround's. Crack and pothole interiors change texture.
4. band continuation — pole/wire shadows are straight bands whose caster is
   elsewhere: the dark band continues OUTSIDE the detection box. Probed along
   the dark region's principal axis. Long cracks can continue too, so this
   signal gets the smallest weight.
"""

import warnings
from pathlib import Path

import cv2
import numpy as np

# Flag thresholds, one per scorer (their scores live on different scales).
# Heuristic blend: calibrated on the 2026-08-17 dashcam ground truth vs the
# 113-image eval set (scripts/eval_shadow_filter.py).
SHADOW_SCORE_THRESHOLD = 0.60
# Trained judge: at 0.95 all 6 graded real shadows flag (p >= 0.998, incl.
# both held-outs) with 1/659 eval-set flags (0.15%, visible + reviewable,
# never deleted). That one flag is a REAL transverse crack, not a shadow —
# reviewed 2026-08-18 and accepted deliberately: a letter-strict 0/659 exists
# at 0.997, but it rides a 0.001 margin over real shadows, so 0.95 trades one
# reviewable badge for headroom against unseen real-world shadows.
# Re-measured 2026-08-23 after the state_dict migration: 659 detections,
# 1 flagged, same image, p=0.996 — the baseline reproduces exactly.
SHADOW_JUDGE_THRESHOLD = 0.95
# Default cut for flag_suspected_shadows. None = score only, never flag.
# Turned off 2026-12-31: the six "real shadow" labels the judge was trained
# and accepted on (dashcam-samples/shadow-fp-2026-08-17) are jagged
# longitudinal cracks, so it learned to call cracks shadows. On 80 demo
# findings labelled by eye without seeing the scores, it flagged 41 of 50
# clear cracks and 1 of 2 real shadows; the heuristic caught 0 of 2. Turn it
# back on only with a judge validated on real dashcam shadows.
SHADOW_FLAG_THRESHOLD: float | None = None

# Same location model.py uses (kept local: model.py imports this module, so
# importing MODELS_DIR from it would be a cycle).
_MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"

# Trained shadow-judge classifier (scripts/train_shadow_judge.py). When the
# file exists, score_shadow uses its probability instead of the heuristic
# signal blend; without it the heuristics still work.
SHADOW_JUDGE_PATH = _MODELS_DIR / "shadow_judge.pt"

# Crop spec shared by training and inference: bbox padded 30% per side (min
# 12px), resized square.
CROP_SIZE = 64

_judge_cache: list = []  # [model] once loaded; [None] if load failed/absent

# Confidence multiplier for flagged detections (downgrade, never delete).
SHADOW_CONF_FACTOR = 0.5

# Signal weights (sum to 1.0).
_W_SOFTNESS = 0.30
_W_TEXTURE = 0.25
_W_STRAIGHTNESS = 0.25
_W_CONTINUATION = 0.20

# Darkness gate is a BAND-PASS: a shadow dims illumination moderately
# (~8-35% here and in the calibration data); a crack void is far darker.
# Ramp up from MIN..FULL, then back down from HIGH..MAX (crack-dark).
_DARKNESS_MIN = 0.05
_DARKNESS_FULL = 0.14
_DARKNESS_HIGH = 0.32
_DARKNESS_MAX = 0.50

# Deployment scope: cast shadows appear as FAR-FIELD detections (dashcam and
# standing road scenes). A detection covering more than this fraction of the
# image is a close-up crop — a domain where shadow FPs don't occur and where
# photometric cues are ambiguous (calibration: close-up hairline cracks mimic
# soft bands). Those are never scored.
_MAX_AREA_FRAC = 0.04


def crop_for_judge(image_bgr: np.ndarray, bbox) -> np.ndarray | None:
    """Extract the classifier's input crop: bbox + 30% pad, resized square.

    Shared by training (scripts/train_shadow_judge.py) and inference so the
    two can never drift apart."""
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
    return cv2.resize(crop, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)


def _load_judge():
    """Lazy-load the judge; None when absent or unloadable.

    Falling open is deliberate — a judge that will not load must degrade to
    pre-judge behaviour rather than crash a scan. But falling open SILENTLY is
    not: a present-but-corrupt weights file used to make every detection stop
    being flagged with nothing raised and nothing logged, and the file still
    passes an `.exists()` check, so the UI showed an enabled toggle and no
    warning. Announce it instead.
    """
    if not _judge_cache:
        model = None
        if SHADOW_JUDGE_PATH.exists():
            try:
                from .judge_net import load_judge_weights

                model = load_judge_weights(SHADOW_JUDGE_PATH)
            except (RuntimeError, OSError, ValueError) as exc:
                model = None  # unloadable file — fall back to heuristics
                warnings.warn(
                    f"Shadow judge at {SHADOW_JUDGE_PATH} exists but could not be "
                    f"loaded ({exc}). Shadow flagging is now a no-op; detections "
                    "will not be tagged as possible shadows.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        _judge_cache.append(model)
    return _judge_cache[0]


def judge_status() -> str:
    """'ready' | 'absent' | 'unloadable' — so callers can tell the last two apart.

    `.exists()` alone cannot: a corrupt file exists and still flags nothing.
    """
    if not SHADOW_JUDGE_PATH.exists():
        return "absent"
    return "ready" if _load_judge() is not None else "unloadable"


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


def _smoothstep(x: float, lo: float, hi: float) -> float:
    """Linear ramp clamped to [0, 1]."""
    if hi <= lo:
        return 1.0 if x >= hi else 0.0
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


def _dark_core_mask(gray_padded: np.ndarray, inner: tuple) -> np.ndarray | None:
    """Otsu-threshold the padded crop and return the dark-class mask limited to
    the inner (bbox) region. Returns None when there is no meaningful dark core."""
    ix1, iy1, ix2, iy2 = inner
    thresh, _ = cv2.threshold(gray_padded, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = (gray_padded < thresh).astype(np.uint8)

    core = np.zeros_like(dark)
    core[iy1:iy2, ix1:ix2] = dark[iy1:iy2, ix1:ix2]
    # Under ~2% dark pixels inside the bbox there is nothing to judge.
    inner_area = max((ix2 - ix1) * (iy2 - iy1), 1)
    if core.sum() < 0.02 * inner_area:
        return None
    return core


def _score_shadow(image_bgr: np.ndarray, detection: dict) -> dict:
    """Compute the shadow-likelihood score for one detection.

    Returns {"score": float in [0, 1], "signals": {...}} — score 0 means
    "confidently not a shadow" or "nothing dark to judge".
    """
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = (round(float(v)) for v in detection["bbox"])
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return {"score": 0.0, "signals": {"reason": "bbox too small"}}
    if ((x2 - x1) * (y2 - y1)) / float(h * w) > _MAX_AREA_FRAC:
        return {"score": 0.0, "signals": {"reason": "close-up (out of scope)"}}

    # Pad by 30% of each dimension (min 12px) to get the surround ring.
    pad_x = max(12, (x2 - x1) * 3 // 10)
    pad_y = max(12, (y2 - y1) * 3 // 10)
    px1, py1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    px2, py2 = min(w, x2 + pad_x), min(h, y2 + pad_y)

    gray = cv2.cvtColor(image_bgr[py1:py2, px1:px2], cv2.COLOR_BGR2GRAY)
    inner = (x1 - px1, y1 - py1, x2 - px1, y2 - py1)
    ix1, iy1, ix2, iy2 = inner

    core = _dark_core_mask(gray, inner)
    if core is None:
        return {"score": 0.0, "signals": {"reason": "no dark core"}}

    ring = np.ones_like(core)
    ring[iy1:iy2, ix1:ix2] = 0

    core_vals = gray[core > 0].astype(np.float32)
    ring_vals = gray[ring > 0].astype(np.float32)
    if ring_vals.size < 50:
        return {"score": 0.0, "signals": {"reason": "no surround ring"}}

    core_mean = float(core_vals.mean())
    ring_mean = float(ring_vals.mean())
    step = ring_mean - core_mean

    # --- 1. darkness band-pass gate ------------------------------------------
    darkness = step / max(ring_mean, 1.0)
    gate = _smoothstep(darkness, _DARKNESS_MIN, _DARKNESS_FULL) * (
        1.0 - _smoothstep(darkness, _DARKNESS_HIGH, _DARKNESS_MAX)
    )
    if gate == 0.0:
        reason = (
            "not darker than surround"
            if darkness < _DARKNESS_MIN
            else "crack-dark (beyond shadow dimming)"
        )
        return {
            "score": 0.0,
            "signals": {"darkness": round(darkness, 3), "reason": reason},
        }

    # Trained judge takes precedence over the heuristic blend when present.
    # It runs behind the physical preconditions above — "not darker than the
    # surround" can never be a shadow, whatever a classifier thinks.
    prob = _judge_probability(image_bgr, detection["bbox"])
    if prob is not None:
        return {
            "score": round(prob, 3),
            "flag_threshold": SHADOW_JUDGE_THRESHOLD,
            "signals": {
                "judge": "cnn",
                "prob": round(prob, 3),
                "darkness": round(darkness, 3),
            },
        }

    # --- 2. edge softness ---------------------------------------------------
    # Light smoothing first: asphalt speckle puts sharp micro-gradients on the
    # boundary of a genuinely soft penumbra; a 3x3 blur suppresses the speckle
    # while a real crack edge (a coherent step) keeps most of its magnitude.
    smoothed = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(smoothed, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smoothed, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    boundary = core - cv2.erode(core, np.ones((3, 3), np.uint8))
    boundary_grads = grad[boundary > 0]
    ring_grads = grad[ring > 0]
    if boundary_grads.size and ring_grads.size:
        # Relative sharpness: the dark region's boundary vs the surround's own
        # texture edges. Invariant to image resolution/blur — a crack edge
        # out-sharpens its surround; a penumbra blends into it.
        ring_edge = float(np.percentile(ring_grads, 75))
        sharp_ratio = float(np.median(boundary_grads)) / max(ring_edge, 1.0)
        softness = float(np.clip(1.0 - sharp_ratio / 2.0, 0.0, 1.0))
    else:
        softness = 0.0

    # --- 3. texture preservation --------------------------------------------
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    # Erode so we sample the interior, not the boundary response.
    interior = cv2.erode(core, np.ones((5, 5), np.uint8))
    if interior.sum() < 30:
        interior = core
    tex_core = float(lap[interior > 0].mean()) / max(core_mean, 1.0)
    tex_ring = float(lap[ring > 0].mean()) / max(ring_mean, 1.0)
    if tex_ring > 1e-6:
        log_ratio = abs(float(np.log(max(tex_core, 1e-6) / tex_ring)))
        texture_preservation = float(np.exp(-log_ratio))
    else:
        texture_preservation = 0.0

    # --- 4. straightness ------------------------------------------------------
    # A cast shadow is a straight, parallel-edged band: gradient orientations
    # on its boundary concentrate at one angle (mod 180°). Crack boundaries
    # meander; alligator/pothole boundaries spread orientations everywhere.
    straightness = 0.0
    if boundary_grads.size:
        bmask = boundary > 0
        angles = np.arctan2(gy[bmask], gx[bmask])  # gradient normal direction
        weights = grad[bmask]
        if float(weights.sum()) > 1e-6:
            # Doubled-angle circular mean handles the mod-180° symmetry.
            c = float((weights * np.cos(2 * angles)).sum() / weights.sum())
            s = float((weights * np.sin(2 * angles)).sum() / weights.sum())
            straightness = float(np.hypot(c, s))  # 1 = one dominant orientation

    # --- 5. band continuation -------------------------------------------------
    continuation = _band_continuation(image_bgr, core, (px1, py1), core_mean, step)

    score = gate * (
        _W_SOFTNESS * softness
        + _W_TEXTURE * texture_preservation
        + _W_STRAIGHTNESS * straightness
        + _W_CONTINUATION * continuation
    )

    return {
        "score": round(float(score), 3),
        "signals": {
            "darkness": round(darkness, 3),
            "softness": round(softness, 3),
            "texture_preservation": round(texture_preservation, 3),
            "straightness": round(straightness, 3),
            "continuation": round(continuation, 3),
        },
    }


def score_shadow(image_bgr: np.ndarray, detection: dict) -> dict:
    """Compute the shadow-likelihood score for one detection.

    Returns {"score": float in [0, 1], "signals": {...}}. Fail-open: any
    unexpected error scores 0 (same blanket-except stance as `score_manhole`
    and road_gating), so the worst case is pre-judge behaviour.

    Shadow scoring runs first on every detection of every frame, so an
    exception escaping here does not spoil one score — it ends the scan.
    """
    try:
        return _score_shadow(image_bgr, detection)
    except Exception as e:  # noqa: BLE001 — judging must never break inference
        return {"score": 0.0, "signals": {"reason": f"error: {e}"}}


def _band_continuation(
    image_bgr: np.ndarray,
    core: np.ndarray,
    pad_origin: tuple,
    core_mean: float,
    step: float,
) -> float:
    """Probe beyond the bbox along the dark region's principal axis.

    Returns the fraction of probe windows (3 per side) whose median intensity
    is still shadow-dark. A pole/wire shadow band continues outside the box in
    both directions; most road damage ends at the detection."""
    ys, xs = np.nonzero(core)
    if xs.size < 20:
        return 0.0

    pts = np.column_stack([xs, ys]).astype(np.float32)
    mean = pts.mean(axis=0)
    centered = pts - mean
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, int(np.argmax(eigvals))]  # unit vector, crop coords

    # Probe relative to the dark region's OWN extent along its axis, not the
    # bbox diagonal — bbox-based distances overshoot a diagonal band and land
    # on clean road.
    core_half_len = float(np.abs(centered @ axis).max())
    if core_half_len < 6:
        return 0.0

    h, w = image_bgr.shape[:2]
    gray_full = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    center_full = mean + np.array(pad_origin, dtype=np.float32)

    dark_cut = core_mean + 0.4 * step

    hits = 0
    probes = 0
    for direction in (1.0, -1.0):
        for dist_factor in (1.15, 1.4, 1.65):
            p = center_full + direction * axis * core_half_len * dist_factor
            cx, cy = int(np.rint(p[0])), int(np.rint(p[1]))
            r = 7
            if cx - r < 0 or cy - r < 0 or cx + r >= w or cy + r >= h:
                continue
            window = gray_full[cy - r : cy + r, cx - r : cx + r]
            probes += 1
            # 25th percentile: the band may fill only part of the window.
            if float(np.percentile(window, 25)) <= dark_cut:
                hits += 1

    return hits / probes if probes else 0.0


def normalize_shadows(image_bgr: np.ndarray, max_gain: float = 2.2) -> np.ndarray:
    """Brighten broad shadowed regions before inference (recall booster).

    Estimates the illumination field with a large-kernel blur — thin dark
    structures (cracks) barely move the estimate, so they stay dark relative
    to their surround, while broad shadow patches get lifted toward the
    image's median illumination. Never darkens anything (gain clipped >= 1).
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    # Kernel ~1/8 of the short side, odd-sized: big enough to ignore cracks.
    k = max(31, (min(h, w) // 8) | 1)
    illum = cv2.GaussianBlur(gray, (k, k), 0)
    illum = np.maximum(illum, 1.0)

    target = float(np.median(illum))
    gain = np.clip(target / illum, 1.0, max_gain)
    out = image_bgr.astype(np.float32) * gain[..., None]
    return out.clip(0, 255).astype(np.uint8)


def flag_suspected_shadows(
    image_bgr: np.ndarray,
    detections: list[dict],
    threshold: float | None = None,
    conf_factor: float = SHADOW_CONF_FACTOR,
) -> list[dict]:
    """Stamp every detection with its shadow score; optionally tag suspects.

    ``threshold=None`` (default) uses SHADOW_FLAG_THRESHOLD, which is off
    (see its comment): scores are recorded and nothing is downgraded. Pass a
    float to flag anyway.

    Mutates the detection dicts in place (same contract as apply_calibration):
    - every detection gets ``shadow_score``
    - suspects get ``shadow_suspect=True``, original confidence preserved in
      ``confidence_raw``, and ``confidence`` multiplied by ``conf_factor``.
    Never removes a detection. Returns the same list.
    """
    cut = SHADOW_FLAG_THRESHOLD if threshold is None else threshold
    for det in detections:
        result = score_shadow(image_bgr, det)
        det["shadow_score"] = result["score"]
        det["shadow_signals"] = result["signals"]
        if cut is not None and result["score"] >= cut:
            det["shadow_suspect"] = True
            det["confidence_raw"] = det["confidence"]
            det["confidence"] = det["confidence"] * conf_factor
    return detections
