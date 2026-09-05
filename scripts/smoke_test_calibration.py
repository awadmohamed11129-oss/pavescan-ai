"""Smoke test for scripts/calibrate_confidence.py.

Covers the label-parsing bug that made segmentation calibration useless: polygon
labels were read as cx/cy/w/h boxes, so predictions almost never matched ground
truth. The polygon tests below fail against that old parser.

The last test re-runs the same assertions against the copy of the helpers living
in notebooks/train_crack_detector.ipynb, so the notebook and this script cannot
drift apart.

Run from repo root:
    .venv/Scripts/python.exe scripts/smoke_test_calibration.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.calibrate_confidence import (
    box_iou,
    isotonic_calibration,
    load_yolo_labels,
    match_frame,
)

# A 4-point polygon spanning most of the image width, low in the frame.
# Read as cx/cy/w/h, its first four numbers would give a tall sliver at the far
# left instead -- the bug.
POLYGON_LINE = "0 0.10 0.60 0.90 0.60 0.90 0.80 0.10 0.80"
DETECTION_LINE = "0 0.50 0.50 0.20 0.40"


def _write(tmpdir: Path, name: str, text: str) -> Path:
    path = tmpdir / name
    path.write_text(text)
    return path


def test_polygon_label_uses_extents(loader=load_yolo_labels, label=""):
    with tempfile.TemporaryDirectory() as td:
        path = _write(Path(td), "poly.txt", POLYGON_LINE)
        labels = loader(path, 1000, 500)
    assert len(labels) == 1, f"{label}expected 1 label, got {len(labels)}"
    cls, box = labels[0]
    assert cls == 0
    assert np.allclose(box, [100.0, 300.0, 900.0, 400.0]), f"{label}got {box}"
    print(f"[OK] {label}polygon label -> bounding box of its extents")


def test_polygon_not_read_as_box(loader=load_yolo_labels, label=""):
    """The regression guard: the old parser produced this wrong box."""
    with tempfile.TemporaryDirectory() as td:
        path = _write(Path(td), "poly.txt", POLYGON_LINE)
        _, box = loader(path, 1000, 500)[0]
    # Old behaviour: cx=0.10, cy=0.60, w=0.90, h=0.60 -> [-350, 150, 550, 450]
    old_box = [-350.0, 150.0, 550.0, 450.0]
    assert not np.allclose(box, old_box), f"{label}still parsing polygons as cx/cy/w/h"
    assert box[0] >= 0.0, f"{label}box starts outside the image: {box}"
    assert box_iou(box, old_box) < 0.5, f"{label}box still matches the buggy reading"
    print(f"[OK] {label}polygon is not misread as cx/cy/w/h")


def test_detection_label_still_works(loader=load_yolo_labels, label=""):
    """Detection-format labels must parse exactly as before the fix."""
    with tempfile.TemporaryDirectory() as td:
        path = _write(Path(td), "det.txt", DETECTION_LINE)
        labels = loader(path, 1000, 500)
    cls, box = labels[0]
    assert cls == 0
    assert np.allclose(box, [400.0, 150.0, 600.0, 350.0]), f"{label}got {box}"
    print(f"[OK] {label}detection label (cls cx cy w h) unchanged by the fix")


def test_malformed_lines_skipped(loader=load_yolo_labels, label=""):
    with tempfile.TemporaryDirectory() as td:
        path = _write(
            Path(td),
            "mixed.txt",
            f"0 0.1 0.2\nnot a label at all\n{DETECTION_LINE}\n",
        )
        labels = loader(path, 1000, 500)
    assert len(labels) == 1, f"{label}expected only the valid line, got {len(labels)}"
    print(f"[OK] {label}short and malformed lines are skipped")


def test_missing_label_file(loader=load_yolo_labels, label=""):
    assert loader(Path("does-not-exist.txt"), 100, 100) == []
    print(f"[OK] {label}missing label file -> no ground truth")


def test_box_iou():
    assert box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert box_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    # Half-overlap: intersection 50, union 150
    assert abs(box_iou([0, 0, 10, 10], [5, 0, 15, 10]) - 50 / 150) < 1e-9
    print("[OK] box_iou exact on identical, disjoint, and half-overlapping boxes")


def test_match_claims_each_gt_once():
    gts = [(0, [0, 0, 100, 100])]
    preds = [
        (0.9, 0, [0, 0, 100, 100]),  # perfect match, highest confidence
        (0.8, 0, [2, 2, 98, 98]),  # also overlaps, but GT is taken
        (0.7, 0, [500, 500, 600, 600]),  # nowhere near
    ]
    out = match_frame(preds, gts, iou_thresh=0.5)
    assert out == [(0.9, 1), (0.8, 0), (0.7, 0)], out
    print(
        "[OK] each ground-truth box is claimed once, by the highest-confidence prediction"
    )


def test_match_requires_same_class():
    gts = [(1, [0, 0, 100, 100])]
    out = match_frame([(0.9, 0, [0, 0, 100, 100])], gts, iou_thresh=0.5)
    assert out == [(0.9, 0)], out
    print("[OK] a perfect overlap of the wrong class is not a true positive")


def test_isotonic_pools_violators():
    # Alternating labels: the middle pair pools to 0.5, ends stay 0 and 1.
    grid = np.array([0.1, 0.2, 0.3, 0.4])
    curve = isotonic_calibration([0.1, 0.2, 0.3, 0.4], [0, 1, 0, 1], grid)
    assert np.allclose(curve, [0.0, 0.5, 0.5, 1.0]), curve
    print("[OK] isotonic fit pools adjacent violators (hand-checked case)")


def test_isotonic_keeps_monotone_input():
    grid = np.array([0.1, 0.5, 0.9])
    curve = isotonic_calibration([0.1, 0.5, 0.9], [0, 0, 1], grid)
    assert np.allclose(curve, [0.0, 0.0, 1.0]), curve
    print("[OK] already-monotone data passes through unchanged")


def test_isotonic_pools_duplicate_confidences():
    # Same confidence, three outcomes -> one pooled point at 2/3.
    curve = isotonic_calibration([0.4, 0.4, 0.4], [1, 1, 0], np.array([0.4]))
    assert np.allclose(curve, [2 / 3]), curve
    print("[OK] duplicate confidences pool into a single weighted point")


def test_isotonic_clips_outside_observed_range():
    curve = isotonic_calibration([0.3, 0.7], [0, 1], np.array([0.001, 1.0]))
    assert np.allclose(curve, [0.0, 1.0]), curve
    print("[OK] curve is held flat beyond the observed confidence range")


def test_isotonic_is_non_decreasing_on_noise():
    rng = np.random.default_rng(0)
    confs = rng.random(500)
    labels = (rng.random(500) < confs).astype(int)
    curve = isotonic_calibration(confs, labels, np.linspace(0.001, 1.0, 41))
    assert np.all(np.diff(curve) >= -1e-9), "curve is not monotone"
    assert curve[-1] >= curve[0]
    print("[OK] fit on noisy data is non-decreasing")


def test_real_val_label():
    """Parse a real crack-seg polygon if the dataset is on this machine."""
    val_lbls = Path(r"C:\Garage\civil-drone\datasets\crack-seg\labels\val")
    if not val_lbls.exists():
        print("[SKIP] crack-seg dataset not present - real label test")
        return
    label_path = min(val_lbls.glob("*.txt"))
    labels = load_yolo_labels(label_path, 416, 416)
    assert labels, "no labels parsed from a real val file"
    for _, box in labels:
        assert 0 <= box[0] < box[2] <= 416 and 0 <= box[1] < box[3] <= 416, box
        area_frac = (box[2] - box[0]) * (box[3] - box[1]) / (416 * 416)
        assert area_frac > 0.01, f"suspiciously tiny ground-truth box: {box}"
    print(f"[OK] real val label {label_path.name} -> {len(labels)} sane box(es)")


def test_notebook_cells_compile():
    nb_path = REPO_ROOT / "notebooks" / "train_crack_detector.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"cell{i}", "exec")
    print(f"[OK] all {len(nb['cells'])} notebook cells parse as Python")


def test_notebook_helpers_match():
    """The notebook ships its own copy of these helpers; it must behave identically."""
    nb_path = REPO_ROOT / "notebooks" / "train_crack_detector.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cell_src = None
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        if "def _load_yolo_labels" in src:
            cell_src = src
            break
    assert cell_src is not None, "no calibration helper cell found in the notebook"

    lines = cell_src.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("def _box_iou"))
    namespace = {"np": np, "Path": Path, "_PILImage": None}
    exec("\n".join(lines[start:]), namespace)  # noqa: S102 - executing our own notebook

    nb_loader = namespace["_load_yolo_labels"]
    nb_isotonic = namespace["_isotonic_calibration"]

    test_polygon_label_uses_extents(nb_loader, "notebook: ")
    test_polygon_not_read_as_box(nb_loader, "notebook: ")
    test_detection_label_still_works(nb_loader, "notebook: ")
    test_malformed_lines_skipped(nb_loader, "notebook: ")
    test_missing_label_file(nb_loader, "notebook: ")

    grid = np.linspace(0.001, 1.0, 41)
    rng = np.random.default_rng(1)
    confs = rng.random(300)
    labels = (rng.random(300) < confs).astype(int)
    assert np.allclose(
        nb_isotonic(confs, labels, grid), isotonic_calibration(confs, labels, grid)
    ), "notebook isotonic fit differs from the script's"
    print("[OK] notebook: isotonic fit identical to the script's")


if __name__ == "__main__":
    test_polygon_label_uses_extents()
    test_polygon_not_read_as_box()
    test_detection_label_still_works()
    test_malformed_lines_skipped()
    test_missing_label_file()
    test_box_iou()
    test_match_claims_each_gt_once()
    test_match_requires_same_class()
    test_isotonic_pools_violators()
    test_isotonic_keeps_monotone_input()
    test_isotonic_pools_duplicate_confidences()
    test_isotonic_clips_outside_observed_range()
    test_isotonic_is_non_decreasing_on_noise()
    test_real_val_label()
    test_notebook_cells_compile()
    test_notebook_helpers_match()
    print("\nAll calibration smoke tests passed.")
