"""The sheet is the product: it has to arrive on a phone and be legible there.

Three numbers decide that and all three are asserted here -- how many crops a
sheet may hold, how wide it may be, and how big the file may get. The fourth
property, that a small crop is not blown up to look like detail nobody
captured, is the one a reviewer cannot check for themselves, so it is the one
most worth a test.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "labeler"))

from contact_sheet import (
    DEFAULT_CELL_PX,
    MAX_BYTES,
    MAX_PER_SHEET,
    MAX_UPSCALE,
    _fit,
    build_sheet,
    caption_for,
)

_MAX_WIDTH_PX = 1600


@pytest.fixture
def crops(tmp_path):
    """Sixty crops of assorted sizes, the way a real scan produces them."""
    labels = tmp_path / "labels"
    (labels / "crops").mkdir(parents=True)
    rng = np.random.default_rng(0)
    entries = []
    for i in range(MAX_PER_SHEET):
        w, h = 128 + (i % 5) * 90, 128 + (i % 3) * 70
        cv2.imwrite(
            str(labels / "crops" / f"{i}.jpg"),
            rng.integers(0, 255, (h, w, 3), dtype=np.uint8),
        )
        entries.append(
            {"index": i + 1, "image": f"crops/{i}.jpg", "caption": f"crack {i}%"}
        )
    return labels, entries


def test_a_full_sheet_is_phone_sized_and_under_two_megabytes(crops, tmp_path):
    labels, entries = crops

    summary = build_sheet(entries, tmp_path / "sheet.jpg", labels_dir=labels)

    assert summary["n_crops"] == MAX_PER_SHEET == 60
    assert summary["width"] <= _MAX_WIDTH_PX
    # Sixty crops of pure noise are the worst case a real scan cannot reach;
    # the builder drops quality until it fits rather than shipping an
    # undeliverable file.
    assert summary["bytes"] <= MAX_BYTES == 2 * 1024 * 1024
    assert summary["within_budget"] is True


def test_a_sheet_refuses_to_hold_more_than_it_should(crops, tmp_path):
    labels, entries = crops

    with pytest.raises(SystemExit, match="at most"):
        build_sheet(entries * 2, tmp_path / "sheet.jpg", labels_dir=labels)


def test_a_small_crop_is_not_enlarged_past_the_honest_limit():
    tiny = np.zeros((40, 40, 3), dtype=np.uint8)

    _, scale = _fit(tiny, DEFAULT_CELL_PX, DEFAULT_CELL_PX * 3 // 4)

    assert scale == MAX_UPSCALE == 2.0


def test_a_large_crop_is_shrunk_to_fit_rather_than_cropped():
    wide = np.zeros((900, 2400, 3), dtype=np.uint8)

    fitted, scale = _fit(wide, DEFAULT_CELL_PX, DEFAULT_CELL_PX * 3 // 4)

    assert scale < 1
    assert fitted.shape[1] == DEFAULT_CELL_PX


def test_a_missing_crop_leaves_a_placeholder_rather_than_shifting_every_number(
    crops, tmp_path
):
    """The indices are the interface; one unreadable file must not renumber."""
    labels, entries = crops
    (labels / "crops" / "3.jpg").unlink()

    summary = build_sheet(entries, tmp_path / "sheet.jpg", labels_dir=labels)

    assert summary["n_crops"] == MAX_PER_SHEET


def test_the_caption_says_what_the_detector_thought():
    assert caption_for({"class": "cover", "detector_confidence": 0.25}) == "cover 25%"
    assert caption_for({"class": "crack"}) == "crack"
