"""The crop cutter: same ids twice, real pixels only, and the right space.

A crop is a view, not a fact. The facts are the id and the bbox, which is why
determinism matters more here than anything about the image: crops can be
deleted, re-cut on another machine, or regenerated after a disk fills, and the
store has to still be talking about the same detections afterwards.

The other two properties are the ones round 10 taught the hard way. A bbox read
against the wrong resolution drew a page full of nothing, so the cutter reads
the space from the results file rather than assuming it. And a crop that was
enlarged to look better is an image of pixels the camera never captured, which
is not what you train a judge on.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "labeler"))

from cut_crops import crop_window, cut, cut_scan, detector_class

from src.labels import query


def _frame(width=2560, height=1440):
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (height, width, 3), dtype=np.uint8)


def _scan(tmp_path, *, detection_frame_size=None, n=3, frame_size=(2560, 1440)):
    """A minimal scan on disk: one frame, `n` deduped defects on it."""
    frames = tmp_path / "frames"
    frames.mkdir()
    cv2.imwrite(str(frames / "f00001.jpg"), _frame(*frame_size))

    payload = {
        "defects": [
            {
                "class_name": "Pothole" if i == 0 else "Longitudinal_Crack",
                "confidence": 0.5,
                "bbox": [100.0 + 200 * i, 900.0, 180.0 + 200 * i, 960.0],
                "best_frame": "f00001.jpg",
                "manhole_suspect": i == 2,
            }
            for i in range(n)
        ]
    }
    if detection_frame_size:
        payload["detection_frame_size"] = list(detection_frame_size)
    results = tmp_path / "results.json"
    results.write_text(json.dumps(payload), encoding="utf-8")
    return results, frames


# --- geometry ---------------------------------------------------------------


def test_a_window_never_leaves_the_frame():
    for bbox in ([0, 0, 40, 30], [2500, 1400, 2560, 1440], [-20, -20, 60, 60]):
        left, top, right, bottom = crop_window(
            bbox, 2560, 1440, context=0.2, min_window=128
        )
        assert 0 <= left < right <= 2560, bbox
        assert 0 <= top < bottom <= 1440, bbox


def test_a_small_box_still_gets_a_window_worth_looking_at():
    """A 40 px box plus 20 % is a postage stamp; the floor buys real context."""
    left, top, right, bottom = crop_window(
        [1000, 700, 1040, 730], 2560, 1440, context=0.2, min_window=128
    )

    assert right - left >= 128
    assert bottom - top >= 128


def test_a_crop_is_a_slice_and_never_an_enlargement():
    image = _frame()
    crop = cut(image, [1000, 700, 1100, 760])

    assert crop.shape[0] <= image.shape[0]
    assert crop.shape[1] <= image.shape[1]
    # Pixel-identical to the region it claims to be, i.e. no resampling at all.
    left, top, right, bottom = crop_window(
        [1000, 700, 1100, 760], 2560, 1440, context=0.2, min_window=128
    )
    assert np.array_equal(crop, image[top:bottom, left:right])


def test_a_degenerate_box_yields_no_crop():
    assert cut(_frame(64, 64), [10, 10, 10, 10], min_window=4) is None


# --- classes ----------------------------------------------------------------


def test_a_flagged_cover_is_recorded_as_a_cover():
    """The detector has no class for it; the flag is how it says so."""
    assert detector_class({"class_name": "Pothole", "manhole_suspect": True}) == "cover"


def test_a_shadow_suspect_keeps_the_damage_class_it_was_given():
    """The detector still asserts damage there. The doubt is a note, not a class."""
    assert (
        detector_class({"class_name": "Longitudinal_Crack", "shadow_suspect": True})
        == "crack"
    )


def test_an_unmapped_class_becomes_other_rather_than_a_guess():
    assert detector_class({"class_name": "Kangaroo"}) == "other"


# --- the run ----------------------------------------------------------------


def test_every_detection_becomes_one_crop_and_one_row(tmp_path):
    results, frames = _scan(tmp_path)
    store = tmp_path / "labels.jsonl"

    summary = cut_scan(
        results, frames, "scan_t", crops_dir=tmp_path / "crops", store=store
    )

    assert summary["n_detections"] == 3
    assert summary["n_rows_appended"] == 3
    assert len(list((tmp_path / "crops" / "scan_t").glob("*.jpg"))) == 3

    rows = query(store=store)
    assert {r["source"] for r in rows} == {"detector"}
    assert {r["class"] for r in rows} == {"pothole", "crack", "cover"}
    assert all(r["licence"] for r in rows)
    assert all(r["frame_size"] == [2560, 1440] for r in rows)


def test_the_same_scan_cut_twice_yields_the_same_ids(tmp_path):
    results, frames = _scan(tmp_path)

    first = cut_scan(
        results, frames, "scan_t", crops_dir=tmp_path / "a", store=tmp_path / "a.jsonl"
    )
    second = cut_scan(
        results, frames, "scan_t", crops_dir=tmp_path / "b", store=tmp_path / "b.jsonl"
    )

    assert first["n_detections"] == second["n_detections"]
    ids_a = [r["id"] for r in query(store=tmp_path / "a.jsonl")]
    ids_b = [r["id"] for r in query(store=tmp_path / "b.jsonl")]
    assert ids_a == ids_b == ["scan_t_f00001_0", "scan_t_f00001_1", "scan_t_f00001_2"]


def test_a_recorded_bbox_space_is_scaled_onto_the_frame_that_ships(tmp_path):
    """The round-10 defect, as a cutter test.

    Boxes measured at 2560 px against a 1200 px frame land off the canvas; the
    cutter has to move them, not crop empty road.
    """
    results, frames = _scan(
        tmp_path, detection_frame_size=(2560, 1440), frame_size=(1200, 675)
    )
    store = tmp_path / "labels.jsonl"

    summary = cut_scan(
        results, frames, "scan_t", crops_dir=tmp_path / "crops", store=store
    )

    assert summary["bbox_space"] == [2560, 1440]
    for row in query(store=store):
        x1, y1, x2, y2 = row["bbox"]
        assert 0 <= x1 < x2 <= 1200, row["bbox"]
        assert 0 <= y1 < y2 <= 675, row["bbox"]
        assert row["frame_size"] == [1200, 675]


def test_no_recorded_space_means_the_frame_is_its_own_space(tmp_path):
    results, frames = _scan(tmp_path)
    store = tmp_path / "labels.jsonl"

    summary = cut_scan(
        results, frames, "scan_t", crops_dir=tmp_path / "crops", store=store
    )

    assert summary["bbox_space"] == "the frame's own"
    assert query(store=store)[0]["bbox"][0] == pytest.approx(100.0)


def test_a_missing_frame_is_counted_rather_than_crashing(tmp_path):
    results, frames = _scan(tmp_path)
    (frames / "f00001.jpg").unlink()

    summary = cut_scan(
        results, frames, "scan_t", crops_dir=tmp_path / "crops", store=tmp_path / "s"
    )

    assert summary["n_detections"] == 0
    assert summary["n_frames_missing"] == 1


def test_a_dry_run_writes_nothing(tmp_path):
    results, frames = _scan(tmp_path)
    store = tmp_path / "labels.jsonl"

    summary = cut_scan(
        results,
        frames,
        "scan_t",
        crops_dir=tmp_path / "crops",
        store=store,
        dry_run=True,
    )

    assert summary["n_detections"] == 3
    assert summary["n_rows_appended"] == 0
    assert not store.exists()
    assert not (tmp_path / "crops").exists()
