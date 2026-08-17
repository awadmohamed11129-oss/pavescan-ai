"""Shadow-filter calibration + zero-loss verification harness.

Two checks, matching the shadow-FP session's DONE gates (2026-08-17):

--groundtruth DIR : run the V3 ensemble on the graded dashcam frames and score
    every detection with the shadow filter. Detections matching the manifest's
    shadow bboxes (IoU >= 0.3) are the shadow-FP set — the filter should flag
    >= 70% of them. Prints per-detection signal breakdowns.

--evalset : run the V3 ensemble over the same held-out images the old-vs-new
    harness uses (data/raw/user_phase_a + ../datasets/crack-seg/images/test)
    and score every detection. These images are real road damage — ZERO
    detections may be flagged at the shipping threshold (any flag needs manual
    review and either a threshold bump or an explicit sign-off).

Run (from the repo root, project venv):
  python scripts/eval_shadow_filter.py --groundtruth \
      ../../dashcam-samples/shadow-fp-2026-08-17 [--limit N]
  python scripts/eval_shadow_filter.py --evalset [--limit N]
"""

import argparse
import json
import sys
from pathlib import Path

import cv2

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.detection.model import (
    compute_iou,
    load_ensemble_models,
    run_ensemble_inference,
)
from src.detection.shadow_filter import (
    SHADOW_SCORE_THRESHOLD,
    score_shadow,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def _iter_images(dirs, limit=None):
    paths = []
    for d in dirs:
        d = Path(d)
        if not d.is_absolute():
            d = project_root / d
        if d.is_dir():
            paths.extend(
                sorted(p for p in d.iterdir() if p.suffix.lower() in IMAGE_EXTS)
            )
    return paths[:limit] if limit else paths


def _detect(models, image):
    # flag_shadows=False: the harness scores explicitly — keep raw confidences.
    result = run_ensemble_inference(
        models, image, confidence=0.15, imgsz=1280, flag_shadows=False
    )
    return result["detections"]


def run_groundtruth(gt_dir: Path, limit=None):
    manifest = json.loads((gt_dir / "groundtruth.json").read_text())
    frames_dir = gt_dir / manifest["frames_dir"]
    shadow_by_frame: dict[str, list] = {}
    for entry in manifest["shadow_fps"]:
        shadow_by_frame.setdefault(entry["frame"], []).append(entry["bbox"])

    models, _ = load_ensemble_models("v3")
    flagged, total = 0, 0
    rows = []
    for frame, gt_boxes in list(shadow_by_frame.items())[:limit]:
        image = cv2.imread(str(frames_dir / f"{frame}.png"))
        if image is None:
            print(f"  MISSING frame {frame}")
            continue
        for det in _detect(models, image):
            is_shadow_gt = any(compute_iou(det["bbox"], b) >= 0.3 for b in gt_boxes)
            if not is_shadow_gt:
                continue
            total += 1
            res = score_shadow(image, det)
            hit = res["score"] >= res.get("flag_threshold", SHADOW_SCORE_THRESHOLD)
            flagged += hit
            rows.append((frame, det["class_name"], det["confidence"], res))
            mark = "FLAG" if hit else "miss"
            print(
                f"  [{mark}] {frame} {det['class_name']} conf={det['confidence']:.2f} "
                f"score={res['score']:.3f} signals={res['signals']}"
            )

    pct = 100.0 * flagged / total if total else 0.0
    print(
        f"\nGround truth: {flagged}/{total} shadow FPs flagged ({pct:.0f}%) "
        f"at threshold {SHADOW_SCORE_THRESHOLD}"
    )
    return flagged, total


def run_evalset(limit=None, dirs=None):
    dirs = dirs or ["data/raw/user_phase_a", "../datasets/crack-seg/images/test"]
    paths = _iter_images(dirs, limit)
    print(f"Eval set: {len(paths)} images")
    models, _ = load_ensemble_models("v3")

    total, flagged = 0, 0
    flagged_rows = []
    score_buckets = {"0-0.2": 0, "0.2-0.4": 0, "0.4-0.6": 0, "0.6+": 0}
    for i, path in enumerate(paths):
        image = cv2.imread(str(path))
        if image is None:
            continue
        for det in _detect(models, image):
            total += 1
            res = score_shadow(image, det)
            s = res["score"]
            if s >= 0.6:
                score_buckets["0.6+"] += 1
            elif s >= 0.4:
                score_buckets["0.4-0.6"] += 1
            elif s >= 0.2:
                score_buckets["0.2-0.4"] += 1
            else:
                score_buckets["0-0.2"] += 1
            if s >= res.get("flag_threshold", SHADOW_SCORE_THRESHOLD):
                flagged += 1
                flagged_rows.append(
                    (path.name, det["class_name"], det["confidence"], res)
                )
        if (i + 1) % 20 == 0:
            print(f"  ...{i + 1}/{len(paths)} images, {total} dets, {flagged} flagged")

    print(
        f"\nEval set: {flagged}/{total} detections flagged at threshold "
        f"{SHADOW_SCORE_THRESHOLD}"
    )
    print(f"Score distribution: {score_buckets}")
    for name, cls, conf, res in flagged_rows:
        print(
            f"  FLAGGED {name} {cls} conf={conf:.2f} score={res['score']:.3f} "
            f"signals={res['signals']}"
        )
    return flagged, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--groundtruth", type=Path, help="dir with groundtruth.json + frames/"
    )
    ap.add_argument("--evalset", action="store_true")
    ap.add_argument(
        "--images",
        nargs="*",
        default=None,
        help="eval image dirs (default: the old-vs-new harness pair, repo-relative)",
    )
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    if args.groundtruth:
        run_groundtruth(args.groundtruth, args.limit)
    if args.evalset:
        run_evalset(args.limit, args.images)
    if not args.groundtruth and not args.evalset:
        ap.error("pass --groundtruth DIR and/or --evalset")


if __name__ == "__main__":
    main()
