"""Fit a confidence-calibration curve for PaveScan YOLO weights.

Runs inference over a val set, matches each prediction to ground truth by box
IoU, and fits an isotonic curve mapping raw confidence -> P(true positive).
Writes the calibration JSON that ships in models/.

Segmentation labels are polygons (`cls x1 y1 x2 y2 ... xn yn`), not boxes
(`cls cx cy w h`). Reading the first four polygon coordinates as a box yields a
sliver somewhere near the first vertex, which almost never overlaps the real
crack -- that is what produced ~6 true positives out of ~8000 predictions. The
loader below derives the bounding box from the polygon extents instead, so
segmentation and detection labels both match against predicted boxes.

Run from repo root:
    .venv/Scripts/python.exe scripts/calibrate_confidence.py \
        --weights models/pavescan_crack_seg_v2.pt \
        --val-images ../../datasets/crack-seg/images/val \
        --val-labels ../../datasets/crack-seg/labels/val \
        --out models/calibration_v2_seg.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

GRID_POINTS = 41


def load_yolo_labels(
    label_path: Path, img_w: int, img_h: int
) -> list[tuple[int, list[float]]]:
    """Read a YOLO label file as (class_id, [x1, y1, x2, y2]) in pixels.

    Accepts both label formats: 4 coordinates are a detection box in
    cx/cy/w/h form, anything longer is a segmentation polygon reduced to its
    bounding box.
    """
    if not label_path.exists():
        return []
    out = []
    for line in label_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls = int(parts[0])
            coords = [float(v) for v in parts[1:]]
        except ValueError:
            continue
        if len(coords) == 4:
            cx, cy, bw, bh = coords
            box = [
                (cx - bw / 2.0) * img_w,
                (cy - bh / 2.0) * img_h,
                (cx + bw / 2.0) * img_w,
                (cy + bh / 2.0) * img_h,
            ]
        else:
            xs = np.asarray(coords[0::2], dtype=float) * img_w
            ys = np.asarray(coords[1::2], dtype=float) * img_h
            if xs.size != ys.size or xs.size < 3:
                continue
            box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
        out.append((cls, box))
    return out


def box_iou(b1, b2) -> float:
    """IoU between two xyxy boxes."""
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def match_frame(preds, gts, iou_thresh: float) -> list[tuple[float, int]]:
    """Greedy match one image's predictions to its ground truth.

    preds: list of (confidence, class_id, xyxy). Highest confidence claims a
    ground-truth box first, and each ground-truth box can only be claimed once.
    """
    gt_used = [False] * len(gts)
    out = []
    for conf, cls, xyxy in sorted(preds, key=lambda p: -p[0]):
        best_iou, best_idx = 0.0, -1
        for k, (gcls, gbox) in enumerate(gts):
            if gt_used[k] or gcls != cls:
                continue
            iou = box_iou(xyxy, gbox)
            if iou > best_iou:
                best_iou, best_idx = iou, k
        is_tp = best_iou >= iou_thresh and best_idx >= 0
        if is_tp:
            gt_used[best_idx] = True
        out.append((conf, 1 if is_tp else 0))
    return out


def isotonic_calibration(confs, labels, grid) -> np.ndarray:
    """Isotonic (pool-adjacent-violators) fit of confidence -> P(TP), sampled on grid.

    Equivalent to sklearn's IsotonicRegression(out_of_bounds='clip') for this
    use: duplicate confidences are pooled, the fit is non-decreasing, and the
    curve is held flat beyond the observed confidence range.
    """
    x = np.asarray(confs, dtype=float)
    y = np.asarray(labels, dtype=float)
    order = np.argsort(x, kind="mergesort")
    x, y = x[order], y[order]

    x_unique, first_idx, counts = np.unique(x, return_index=True, return_counts=True)
    y_mean = np.add.reduceat(y, first_idx) / counts

    # Pool adjacent violators: merge blocks until the sequence is non-decreasing.
    values: list[float] = []
    weights: list[float] = []
    sizes: list[int] = []
    for value, weight in zip(y_mean, counts.astype(float)):
        values.append(float(value))
        weights.append(float(weight))
        sizes.append(1)
        while len(values) > 1 and values[-2] > values[-1]:
            w = weights[-2] + weights[-1]
            v = (values[-2] * weights[-2] + values[-1] * weights[-1]) / w
            n = sizes[-2] + sizes[-1]
            values[-2:], weights[-2:], sizes[-2:] = [v], [w], [n]
    fitted = np.repeat(np.asarray(values), np.asarray(sizes))

    return np.interp(np.asarray(grid, dtype=float), x_unique, fitted)


def calibrate_yolo_model(
    model,
    val_imgs_dir: Path,
    val_lbls_dir: Path,
    imgsz: int = 1280,
    iou_thresh: float = 0.5,
    conf_thresh: float = 0.001,
    max_imgs: int | None = None,
) -> dict:
    """Run val inference, match preds to GT by IoU, fit isotonic on confidence -> P(TP)."""
    img_paths = sorted(val_imgs_dir.glob("*.jpg")) + sorted(val_imgs_dir.glob("*.png"))
    if max_imgs is not None:
        img_paths = img_paths[:max_imgs]
    if not img_paths:
        raise RuntimeError(f"No val images found in {val_imgs_dir}")

    confs: list[float] = []
    is_tp: list[int] = []
    n_gt = 0
    for i, img_path in enumerate(img_paths):
        if i % 25 == 0:
            print(
                f"  Calibration progress: {i}/{len(img_paths)} images, {len(confs)} preds so far"
            )
        with Image.open(img_path) as im:
            img_w, img_h = im.size
        gts = load_yolo_labels(val_lbls_dir / (img_path.stem + ".txt"), img_w, img_h)
        n_gt += len(gts)

        results = model.predict(
            str(img_path), conf=conf_thresh, imgsz=imgsz, verbose=False
        )
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            continue
        boxes = results[0].boxes
        preds = [
            (float(boxes.conf[j]), int(boxes.cls[j]), boxes.xyxy[j].tolist())
            for j in range(len(boxes))
        ]
        for conf, tp in match_frame(preds, gts, iou_thresh):
            confs.append(conf)
            is_tp.append(tp)

    if len(confs) < 50:
        raise RuntimeError(
            f"Too few predictions ({len(confs)}) for reliable calibration."
        )

    grid = np.linspace(0.001, 1.0, GRID_POINTS)
    calibrated = isotonic_calibration(confs, is_tp, grid)

    # Cumulative precision/recall above each threshold, so the curve can be
    # sanity-checked against the model's published P/R numbers.
    conf_arr = np.asarray(confs)
    tp_arr = np.asarray(is_tp)
    sweep = {}
    for t in (0.10, 0.25, 0.50, 0.75, 0.90):
        kept = conf_arr >= t
        n_kept = int(kept.sum())
        n_hit = int(tp_arr[kept].sum())
        sweep[f"{t:.2f}"] = {
            "n_predictions": n_kept,
            # null, not 0.0: no predictions above this threshold means no measurement
            "precision": float(n_hit / n_kept) if n_kept else None,
            "recall": float(n_hit / n_gt) if n_gt else None,
        }

    return {
        "method": "isotonic",
        "iou_threshold": float(iou_thresh),
        "conf_threshold": float(conf_thresh),
        "imgsz": int(imgsz),
        "n_images": len(img_paths),
        "n_ground_truth": int(n_gt),
        "n_predictions": len(confs),
        "n_true_positives": int(sum(is_tp)),
        "precision_uncalibrated": float(sum(is_tp) / len(confs)),
        "recall_at_iou": float(sum(is_tp) / n_gt) if n_gt else 0.0,
        "precision_at_threshold": sweep,
        "input_grid": grid.tolist(),
        "calibrated_grid": calibrated.tolist(),
        "_note": (
            "Confidence -> P(true positive) at the box level: predicted boxes are matched "
            "to ground-truth boxes by IoU, and segmentation polygons are reduced to their "
            "bounding box. Mask quality is not measured here. Apply with np.interp("
            "raw_conf, input_grid, calibrated_grid)."
        ),
    }


def summarize(cal: dict) -> None:
    grid = np.asarray(cal["input_grid"])
    curve = np.asarray(cal["calibrated_grid"])
    print()
    print(f"  images            : {cal['n_images']}")
    print(f"  ground-truth boxes: {cal['n_ground_truth']}")
    print(f"  predictions       : {cal['n_predictions']}")
    print(f"  true positives    : {cal['n_true_positives']}")
    print(f"  raw precision     : {cal['precision_uncalibrated']:.4f}")
    print(f"  recall @ IoU {cal['iou_threshold']:.2f} : {cal['recall_at_iou']:.4f}")
    print("  calibrated P(TP) at raw confidence:")
    for probe in (0.05, 0.25, 0.5, 0.75, 0.9):
        print(f"    conf {probe:.2f} -> {float(np.interp(probe, grid, curve)):.4f}")
    print("  cumulative precision / recall above threshold:")
    for t, row in cal["precision_at_threshold"].items():
        if row["precision"] is None:
            print(f"    conf >= {t}: no predictions")
            continue
        print(
            f"    conf >= {t}: P={row['precision']:.4f}  R={row['recall']:.4f}  "
            f"({row['n_predictions']} preds)"
        )
    monotone = bool(np.all(np.diff(curve) >= -1e-9))
    print(f"  curve non-decreasing: {monotone}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--val-images", type=Path, required=True)
    ap.add_argument("--val-labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("models/calibration_v2_seg.json"))
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--max-imgs", type=int, default=None)
    ap.add_argument(
        "--version", default="v2", help="stamped into the JSON as 'version'"
    )
    args = ap.parse_args()

    from ultralytics import YOLO

    print(f"Calibrating {args.weights} against {args.val_images}")
    model = YOLO(str(args.weights))
    cal = calibrate_yolo_model(
        model,
        val_imgs_dir=args.val_images,
        val_lbls_dir=args.val_labels,
        imgsz=args.imgsz,
        iou_thresh=args.iou,
        conf_thresh=args.conf,
        max_imgs=args.max_imgs,
    )
    cal["version"] = args.version
    cal["model"] = args.weights.name

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(cal, indent=2))
    summarize(cal)
    print(f"\nCalibration saved to: {args.out}")


if __name__ == "__main__":
    main()
