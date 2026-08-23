"""Tests for per-detection manhole/utility-cover likelihood scoring.

Synthetic fixtures mimic the cases the scorer must separate:
- a smooth dark ellipse on textured asphalt (manhole cover)
- a jagged dark blob (ragged pothole) and a thin dark polyline (crack)

The heuristic blend is a candidate proposer only — flagging requires the
trained judge (models/manhole_judge.pt) or an explicit threshold. These tests
force the heuristic path and validate both the scoring order and the
no-flagging-without-a-judge safety property.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detection import manhole_filter
from src.detection.manhole_filter import flag_suspected_manholes, score_manhole
from src.reporting.generator import compute_pci_score, exclude_manhole_suspects

RNG = np.random.default_rng(42)


@pytest.fixture(autouse=True)
def _heuristic_scorer(monkeypatch):
    """Force the heuristic path: these tests validate the hand-built signals
    and the flagging mechanism deterministically. The trained judge
    (models/manhole_judge.pt) is validated separately on real scan data."""
    monkeypatch.setattr(manhole_filter, "_judge_cache", [None])


def _asphalt(h=800, w=1200, base=150):
    """Textured asphalt-like background: speckle noise, lightly blurred."""
    img = RNG.normal(base, 18, (h, w)).clip(0, 255).astype(np.uint8)
    img = cv2.blur(img, (2, 2))
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def _add_manhole(img, center=(300, 210), axes=(55, 32)):
    """Smooth dark ellipse with a faint embossed pattern, like a cover lid."""
    out = img.copy()
    cv2.ellipse(out, center, axes, 0, 0, 360, (70, 70, 70), -1)
    # Embossed pattern: slightly lighter arcs punch small holes in a naive
    # dark mask — the scorer must still see one solid region.
    cv2.ellipse(out, center, (axes[0] - 14, axes[1] - 9), 0, 0, 360, (100, 100, 100), 2)
    cv2.line(
        out,
        (center[0] - axes[0] + 12, center[1]),
        (center[0] + axes[0] - 12, center[1]),
        (100, 100, 100),
        2,
    )
    return out


def _add_ragged_pothole(img, center=(300, 210)):
    """Jagged dark star-shaped blob: broken-edge pothole, not a smooth disc."""
    out = img.copy()
    pts = []
    for i in range(12):
        angle = i * np.pi / 6
        r = 50 if i % 2 == 0 else 22
        pts.append(
            [center[0] + int(r * np.cos(angle)), center[1] + int(r * np.sin(angle))]
        )
    cv2.fillPoly(out, [np.array(pts, np.int32)], (40, 40, 40))
    return out


def _add_sharp_crack(img):
    """Thin, sharp, dark polyline contained inside the detection box."""
    out = img.copy()
    pts = np.array([[260, 150], [285, 190], [275, 230], [305, 270]], np.int32)
    cv2.polylines(out, [pts], False, (35, 35, 35), 3)
    return out


def _det(bbox, conf=0.4):
    return {
        "class_name": "Pothole",
        "confidence": conf,
        "bbox": list(bbox),
        "mask": None,
    }


MANHOLE_BBOX = (243, 176, 357, 244)  # hugs the ellipse at (300, 210), axes (55, 32)
POTHOLE_BBOX = (248, 158, 352, 262)  # hugs the star blob
CRACK_BBOX = (240, 140, 330, 290)


def test_heuristic_orders_manhole_above_damage():
    manhole_score = score_manhole(_add_manhole(_asphalt()), _det(MANHOLE_BBOX))["score"]
    pothole_score = score_manhole(_add_ragged_pothole(_asphalt()), _det(POTHOLE_BBOX))[
        "score"
    ]
    crack_score = score_manhole(_add_sharp_crack(_asphalt()), _det(CRACK_BBOX))["score"]

    assert manhole_score > pothole_score
    assert manhole_score > crack_score
    assert manhole_score >= 0.7  # a clean synthetic cover proposes strongly


def test_heuristic_never_flags_without_trained_judge():
    """Safety property: the heuristic was measured non-separating on real
    footage (2026-08-20) — without the trained judge, nothing may be flagged,
    not even a perfect synthetic cover."""
    det = _det(MANHOLE_BBOX, conf=0.4)
    flag_suspected_manholes(_add_manhole(_asphalt()), [det])

    assert "manhole_suspect" not in det
    assert det["confidence"] == 0.4  # untouched
    assert det["manhole_score"] >= 0.7  # still stamped as information


def test_flagging_never_deletes_and_downgrades():
    manhole_img = _add_manhole(_asphalt())
    crack_img = _add_sharp_crack(_asphalt())
    dets = [_det(MANHOLE_BBOX, conf=0.4), _det(CRACK_BBOX, conf=0.3)]
    # Explicit threshold stands in for the trained judge's flag_threshold.
    flag_suspected_manholes(manhole_img, dets[:1], threshold=0.5)
    flag_suspected_manholes(crack_img, dets[1:], threshold=0.5)

    assert len(dets) == 2  # nothing removed, ever
    flagged, clean = dets[0], dets[1]

    assert flagged.get("manhole_suspect") is True
    assert flagged["confidence_raw"] == 0.4
    assert flagged["confidence"] < 0.4  # downgraded, still present

    assert "manhole_suspect" not in clean
    assert clean["confidence"] == 0.3  # untouched
    assert "manhole_score" in clean  # every det gets its score stamped


def test_confidence_raw_survives_prior_shadow_downgrade():
    """When the shadow judge already downgraded a detection, the true original
    confidence it stored must not be overwritten by the manhole judge."""
    det = _det(MANHOLE_BBOX, conf=0.4)
    det["confidence_raw"] = 0.8  # as stamped by flag_suspected_shadows
    flag_suspected_manholes(_add_manhole(_asphalt()), [det], threshold=0.5)

    assert det["manhole_suspect"] is True
    assert det["confidence_raw"] == 0.8  # preserved, not clobbered
    assert det["confidence"] == 0.2  # compounded downgrade


def test_tiny_bbox_is_safe():
    result = score_manhole(_asphalt(), _det((10, 10, 14, 14)))
    assert result["score"] == 0.0


def test_thin_crack_is_gated_as_sliver():
    """A thin polyline region fits a sliver ellipse — the physical gate must
    zero it before any scorer (heuristic or CNN) gets a say."""
    result = score_manhole(_add_sharp_crack(_asphalt()), _det((250, 140, 320, 290)))
    # Either the sliver gate fired or the blend stayed far from proposing.
    assert result["score"] < 0.5


def test_fail_open_on_garbage_input():
    """Any unexpected error must score 0 (today's behavior), never raise."""
    grayscale_2d = np.zeros((400, 600), np.uint8)  # cvtColor(BGR2GRAY) will fail
    result = score_manhole(grayscale_2d, _det((100, 100, 200, 160)))
    assert result["score"] == 0.0
    assert "error" in result["signals"]["reason"]


def test_report_excludes_manhole_suspects_from_pci():
    suspect = {"class_name": "Pothole", "severity": "high", "manhole_suspect": True}
    real = {"class_name": "Pothole", "severity": "high"}

    kept = exclude_manhole_suspects([suspect, real])
    assert kept == [real]

    pci_with_suspect, _, _ = compute_pci_score([suspect, real])
    pci_filtered, _, _ = compute_pci_score(kept)
    pci_real_only, _, _ = compute_pci_score([real])
    assert pci_filtered == pci_real_only
    assert pci_with_suspect < pci_real_only  # the suspect was inflating deducts


def test_judge_actually_loads_when_weights_are_present(monkeypatch):
    """The suite must fail if the shipped judge stops loading.

    Without this, every test here passes identically whether the judge works
    or has silently become a no-op — which is exactly how a broken weights
    file would reach production: flagging just stops, covers go back to
    counting as damage, and nothing raises.
    """
    monkeypatch.setattr(manhole_filter, "_judge_cache", [])
    if not manhole_filter.MANHOLE_JUDGE_PATH.exists():
        pytest.skip("judge weights not present in this checkout")
    assert manhole_filter.judge_status() == "ready"


def test_unloadable_judge_is_reported_not_swallowed(tmp_path, monkeypatch):
    """Failing open is correct; failing open SILENTLY is not."""
    corrupt = tmp_path / "manhole_judge.pt"
    corrupt.write_bytes(b"not a torchscript archive")
    monkeypatch.setattr(manhole_filter, "MANHOLE_JUDGE_PATH", corrupt)
    monkeypatch.setattr(manhole_filter, "_judge_cache", [])

    with pytest.warns(RuntimeWarning, match="failed to load"):
        assert manhole_filter._load_judge() is None
    assert manhole_filter.judge_status() == "unloadable"


def test_absent_judge_is_distinguishable_from_a_broken_one(tmp_path, monkeypatch):
    monkeypatch.setattr(manhole_filter, "MANHOLE_JUDGE_PATH", tmp_path / "missing.pt")
    monkeypatch.setattr(manhole_filter, "_judge_cache", [])
    assert manhole_filter.judge_status() == "absent"


def test_manhole_crop_is_wide_and_default_stays_square():
    """The wide crop must keep its declared shape, and the INSTALLED weights
    were trained square — the CNN accepts either, so a mismatch would fail
    silently with plausible-looking scores."""
    crop = manhole_filter.crop_for_manhole_judge(_asphalt(), MANHOLE_BBOX)
    assert crop.shape == (
        manhole_filter.MANHOLE_CROP_H,
        manhole_filter.MANHOLE_CROP_W,
        3,
    )
    assert manhole_filter.MANHOLE_CROP_W > manhole_filter.MANHOLE_CROP_H
    assert manhole_filter.MANHOLE_JUDGE_CROP == "square"
