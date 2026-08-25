"""Tests for per-detection pothole confirmation.

The module's whole job is to hand out the one label that lets the Report print
"Emergency repair: pothole poses immediate danger", so the properties worth
testing are the ones that stop it handing that label out wrongly:

- only Pothole-class detections are ever confirmed, and no other class is even
  touched (so this module can never move another class's priority);
- nothing is confirmed without the trained judge;
- confirmation never deletes a detection and never edits ``confidence`` --
  unlike the shadow and manhole judges, which suppress;
- every failure path fails open to "not confirmed", never to an exception.

The judge CNN itself is graded separately, on real data, by
scripts/eval_pothole_judge.py. These tests use a stubbed probability so they
stay deterministic and do not depend on which weights are installed.
"""

import numpy as np
import pytest

from src.detection import pothole_filter
from src.detection.pothole_filter import (
    POTHOLE_CLASSES,
    confirm_potholes,
    judge_status,
    score_pothole,
)

RNG = np.random.default_rng(42)


def _asphalt(h=800, w=1200, base=150):
    return np.repeat(
        RNG.normal(base, 18, (h, w)).clip(0, 255).astype(np.uint8)[:, :, None],
        3,
        axis=2,
    )


def _det(bbox, cls="Pothole", conf=0.3):
    return {"class_name": cls, "confidence": conf, "bbox": list(bbox), "mask": None}


BOX = (300, 400, 420, 470)  # ~0.9% of an 800x1200 frame: inside the scope guard


@pytest.fixture
def stub_judge(monkeypatch):
    """Force a fixed judge probability, so tests do not depend on the weights."""

    def _set(prob):
        monkeypatch.setattr(pothole_filter, "_judge_cache", [object()])
        monkeypatch.setattr(
            pothole_filter, "_judge_probability", lambda img, bbox: prob
        )

    return _set


def test_only_pothole_classes_are_confirmable():
    assert POTHOLE_CLASSES == {"D40", "Pothole"}


def test_other_classes_are_not_touched_at_all(stub_judge):
    """A crack must not even be scored -- the judge answers "is this box a
    pothole", and a stray score on a crack would eventually be read as one."""
    stub_judge(0.99)
    crack = _det(BOX, cls="Longitudinal_Crack")
    confirm_potholes(_asphalt(), [crack], threshold=0.5)

    assert "pothole_confirmed" not in crack
    assert "pothole_score" not in crack
    assert sorted(crack) == ["bbox", "class_name", "confidence", "mask"]


def test_confirms_above_threshold_and_leaves_confidence_alone(stub_judge):
    stub_judge(0.95)
    det = _det(BOX, conf=0.3)
    confirm_potholes(_asphalt(), [det], threshold=0.9)

    assert det["pothole_confirmed"] is True
    assert det["pothole_score"] == 0.95
    assert det["confidence"] == 0.3  # PROMOTES, never suppresses
    assert "confidence_raw" not in det


def test_below_threshold_is_scored_but_not_confirmed(stub_judge):
    stub_judge(0.4)
    det = _det(BOX)
    confirm_potholes(_asphalt(), [det], threshold=0.9)

    assert "pothole_confirmed" not in det
    assert det["pothole_score"] == 0.4  # stamped as information


def test_confirmation_never_deletes(stub_judge):
    stub_judge(0.95)
    dets = [_det(BOX), _det(BOX, cls="Transverse_Crack"), _det(BOX, cls="D40")]
    returned = confirm_potholes(_asphalt(), dets, threshold=0.9)

    assert len(returned) == 3
    assert returned is dets


def test_d40_is_confirmable_like_pothole(stub_judge):
    """The two detectors label the same class differently; both must work."""
    stub_judge(0.95)
    det = _det(BOX, cls="D40")
    confirm_potholes(_asphalt(), [det], threshold=0.9)
    assert det["pothole_confirmed"] is True


def test_nothing_is_confirmed_without_the_trained_judge(monkeypatch):
    """Safety property: no judge means no CRITICAL. There is deliberately no
    heuristic fallback -- T6 measured the hand-built gates as non-separating."""
    monkeypatch.setattr(pothole_filter, "_judge_cache", [None])
    det = _det(BOX)
    confirm_potholes(_asphalt(), [det])

    assert "pothole_confirmed" not in det
    assert det["pothole_score"] == 0.0
    assert det["pothole_signals"]["reason"] == "no trained judge"


def test_score_carries_flag_threshold_only_when_the_judge_ran(stub_judge, monkeypatch):
    monkeypatch.setattr(pothole_filter, "_judge_cache", [None])
    assert "flag_threshold" not in score_pothole(_asphalt(), _det(BOX))

    stub_judge(0.5)
    assert "flag_threshold" in score_pothole(_asphalt(), _det(BOX))


def test_tiny_bbox_is_safe():
    result = score_pothole(_asphalt(), _det((10, 10, 14, 14)))
    assert result["score"] == 0.0
    assert result["signals"]["reason"] == "bbox too small"


def test_closeup_is_out_of_scope(stub_judge):
    """A box covering most of the frame is a close-up photo, not a road-scene
    detection, and the judge was trained on neither."""
    stub_judge(0.99)
    result = score_pothole(_asphalt(), _det((10, 10, 900, 700)))
    assert result["score"] == 0.0
    assert result["signals"]["reason"] == "close-up (out of scope)"


def test_no_elongation_gate(stub_judge):
    """Unlike manhole_filter, a wide thin box must still reach the CNN: forward
    -camera foreshortening flattens a real pothole to aspect 2.67 (T6), so a
    sliver gate here would reject exactly what this module exists to confirm."""
    stub_judge(0.95)
    wide = _det((300, 400, 560, 440))  # 260x40, aspect 6.5
    result = score_pothole(_asphalt(), wide)
    assert result["score"] == 0.95
    assert result["signals"]["judge"] == "cnn"


def test_fail_open_on_scoring_error(monkeypatch):
    """Any unexpected error must score 0, never raise. An unwrapped judge once
    ended whole scans; the worst case here has to be 'nothing is confirmed'."""

    def boom(img, bbox):
        raise ValueError("judge exploded")

    monkeypatch.setattr(pothole_filter, "_judge_cache", [object()])
    monkeypatch.setattr(pothole_filter, "_judge_probability", boom)

    det = _det(BOX)
    result = score_pothole(_asphalt(), det)
    assert result["score"] == 0.0
    assert "judge exploded" in result["signals"]["reason"]

    confirm_potholes(_asphalt(), [det])  # must not raise either
    assert "pothole_confirmed" not in det


def test_unloadable_judge_is_reported_not_swallowed(tmp_path, monkeypatch):
    """Failing open is correct; failing open SILENTLY is not."""
    corrupt = tmp_path / "pothole_judge.pt"
    corrupt.write_bytes(b"not a state dict")
    monkeypatch.setattr(pothole_filter, "POTHOLE_JUDGE_PATH", corrupt)
    monkeypatch.setattr(pothole_filter, "_judge_cache", [])

    with pytest.warns(RuntimeWarning, match="failed to load"):
        assert pothole_filter._load_judge() is None
    assert judge_status() == "unloadable"


def test_absent_judge_is_distinguishable_from_a_broken_one(tmp_path, monkeypatch):
    monkeypatch.setattr(pothole_filter, "POTHOLE_JUDGE_PATH", tmp_path / "missing.pt")
    monkeypatch.setattr(pothole_filter, "_judge_cache", [])
    assert judge_status() == "absent"


def test_judge_loads_when_weights_are_present(monkeypatch):
    """If weights ever ship, the suite must fail when they stop loading.

    Without this, every test above passes identically whether the judge works or
    has silently become a no-op -- which is exactly how a broken weights file
    would reach production: confirmation just stops and nothing raises.
    """
    monkeypatch.setattr(pothole_filter, "_judge_cache", [])
    if not pothole_filter.POTHOLE_JUDGE_PATH.exists():
        pytest.skip("no pothole judge shipped in this checkout")
    assert judge_status() == "ready"


def test_crop_contract_is_declared():
    """The CNN ends in AdaptiveAvgPool2d(1) and accepts either crop shape, so a
    crop/weights mismatch fails silently with plausible scores. This constant
    and the weights file must always move together."""
    assert pothole_filter.POTHOLE_JUDGE_CROP == "square"
