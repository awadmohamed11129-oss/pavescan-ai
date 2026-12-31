"""Tests for per-detection shadow-likelihood scoring.

Synthetic fixtures mimic the two cases the filter must separate:
- a soft-edged dark band on textured asphalt (pole/wire shadow)
- a sharp thin dark polyline (crack) and a sharp dark blob (pothole)
"""

import cv2
import numpy as np
import pytest

from src.detection import shadow_filter
from src.detection.shadow_filter import (
    SHADOW_SCORE_THRESHOLD,
    flag_suspected_shadows,
    normalize_shadows,
    score_shadow,
)

RNG = np.random.default_rng(42)


@pytest.fixture(autouse=True)
def _heuristic_scorer(monkeypatch):
    """Force the heuristic path: these tests validate the hand-built signals
    and the flagging mechanism deterministically against SHADOW_SCORE_THRESHOLD.
    The trained judge (models/shadow_judge.pt) scores synthetic fixtures on its
    own scale and is validated on real data by scripts/eval_shadow_filter.py."""
    monkeypatch.setattr(shadow_filter, "_judge_cache", [None])


def _asphalt(h=800, w=1200, base=150):
    """Textured asphalt-like background: speckle noise, lightly blurred."""
    img = RNG.normal(base, 18, (h, w)).clip(0, 255).astype(np.uint8)
    img = cv2.blur(img, (2, 2))
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def _add_soft_band(img, factor=0.62, blur=31):
    """Multiply a diagonal band by `factor`, penumbra via heavy blur.

    The band crosses the whole image (caster elsewhere), like a pole shadow."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.float32)
    cv2.line(mask, (0, int(h * 0.75)), (w, int(h * 0.35)), 1.0, 60)
    mask = cv2.GaussianBlur(mask, (blur, blur), 0)
    scale = 1.0 - (1.0 - factor) * mask
    out = (img.astype(np.float32) * scale[..., None]).clip(0, 255).astype(np.uint8)
    return out


def _add_sharp_crack(img):
    """Thin, sharp, dark polyline contained inside the detection box."""
    out = img.copy()
    pts = np.array([[260, 150], [285, 190], [275, 230], [305, 270]], np.int32)
    cv2.polylines(out, [pts], False, (35, 35, 35), 3)
    return out


def _add_sharp_pothole(img):
    """Dark filled ellipse with a hard edge and a smooth interior."""
    out = img.copy()
    cv2.ellipse(out, (300, 210), (55, 35), 0, 0, 360, (45, 45, 45), -1)
    return out


def _det(bbox, conf=0.4):
    return {"class_name": "crack", "confidence": conf, "bbox": list(bbox), "mask": None}


# The band runs (0, 0.75h) -> (w, 0.35h); near x~240-330 it sits at y~512-536.
BAND_BBOX = (240, 460, 330, 610)
CRACK_BBOX = (240, 140, 330, 290)


def test_soft_band_scores_higher_than_sharp_crack():
    band_img = _add_soft_band(_asphalt())
    crack_img = _add_sharp_crack(_asphalt())
    band_score = score_shadow(band_img, _det(BAND_BBOX))["score"]
    crack_score = score_shadow(crack_img, _det(CRACK_BBOX))["score"]
    assert band_score > crack_score
    assert band_score >= SHADOW_SCORE_THRESHOLD
    assert crack_score < SHADOW_SCORE_THRESHOLD


def test_sharp_pothole_not_flagged():
    img = _add_sharp_pothole(_asphalt())
    score = score_shadow(img, _det((240, 170, 360, 250)))["score"]
    assert score < SHADOW_SCORE_THRESHOLD


def test_bright_region_scores_zero():
    """Not darker than surround → cannot be a shadow, whatever the texture."""
    img = _asphalt()
    cv2.rectangle(img, (250, 150), (330, 230), (230, 230, 230), -1)
    score = score_shadow(img, _det((250, 150, 330, 230)))["score"]
    assert score == 0.0


def test_flagging_never_deletes_and_downgrades():
    band_img = _add_soft_band(_asphalt())
    crack_img = _add_sharp_crack(_asphalt())
    dets = [_det(BAND_BBOX, conf=0.4), _det(CRACK_BBOX, conf=0.3)]
    # Score det 0 on the band image, det 1 on the crack image, via two calls.
    cut = SHADOW_SCORE_THRESHOLD
    flag_suspected_shadows(band_img, dets[:1], threshold=cut)
    flag_suspected_shadows(crack_img, dets[1:], threshold=cut)

    assert len(dets) == 2  # nothing removed, ever
    flagged, clean = dets[0], dets[1]

    assert flagged.get("shadow_suspect") is True
    assert flagged["confidence_raw"] == pytest.approx(0.4)
    assert flagged["confidence"] < 0.4  # downgraded, still present

    assert "shadow_suspect" not in clean
    assert clean["confidence"] == pytest.approx(0.3)  # untouched
    assert "shadow_score" in clean  # every det gets its score stamped


def test_default_scores_but_never_downgrades():
    """The shipped default must not halve a finding's confidence."""
    det = _det(BAND_BBOX, conf=0.4)
    flag_suspected_shadows(_add_soft_band(_asphalt()), [det])
    assert det["shadow_score"] >= SHADOW_SCORE_THRESHOLD
    assert "shadow_suspect" not in det
    assert det["confidence"] == pytest.approx(0.4)


def test_tiny_bbox_is_safe():
    img = _asphalt()
    result = score_shadow(img, _det((10, 10, 14, 14)))
    assert result["score"] == 0.0


def test_normalize_shadows_lifts_shadow_keeps_crack_contrast():
    img = _add_soft_band(_asphalt(), factor=0.5)
    img = _add_sharp_crack(img)
    out = normalize_shadows(img)

    assert out.shape == img.shape and out.dtype == img.dtype

    gray_in = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(float)
    gray_out = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(float)

    # The broad shadow band (away from the crack) gets meaningfully brighter.
    # (The band runs (0, 0.75h) -> (w, 0.35h); at x~100 it sits near y~573.)
    band_region = (slice(560, 590), slice(60, 140))
    assert gray_out[band_region].mean() > gray_in[band_region].mean() + 10

    # Nothing gets darker (gain clipped >= 1).
    assert (gray_out >= gray_in - 1).all()

    # The thin crack stays clearly darker than its immediate surround.
    crack_val = float(gray_out[188:192, 282:288].mean())
    surround_val = float(gray_out[160:180, 240:260].mean())
    assert crack_val < surround_val - 25


def test_fail_open_on_garbage_input():
    """Any unexpected error must score 0, never raise.

    The manhole judge already behaves this way (test_manhole_filter.py's
    test_fail_open_on_garbage_input). Shadow scoring runs first on every
    detection of every frame, so an exception escaping here does not degrade
    one score — it takes the whole scan down.
    """
    grayscale_2d = np.zeros((800, 1200), np.uint8)  # cvtColor(BGR2GRAY) will fail
    result = score_shadow(grayscale_2d, _det((400, 300, 520, 380)))
    assert result["score"] == 0.0
    assert "error" in result["signals"]["reason"]
