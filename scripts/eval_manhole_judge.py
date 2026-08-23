"""Measure a manhole judge on a labeled scan WITHOUT retraining.

The trainer's validation block can only grade the model it just produced, so
every experiment used to cost a full training run to measure. This script
grades any ``manhole_judge.pt`` against the same scan and the same label table
(imported from scripts/train_manhole_judge.py — never duplicated), so runs are
comparable by construction.

Reports, in one pass over the scan:
- the cover table: score per verified sighting, whether it flags, and the
  PRE-GATE reason when a physical gate zeroed it (a pre-gated cover cannot be
  rescued by better training — that redirects the work to the gate).
- the non-cover sweep: flags at threshold, the max score, and the top
  offenders with class names.
- ``--fp-list``: a frozen hand-review verdict per offender ("fp" = not real
  damage, e.g. a cast shadow). Anything unlisted counts as real damage, so the
  reported "max real damage" is pessimistic until the review is done.

Run:
  python scripts/eval_manhole_judge.py --scan data/scans/scan_20260815-072223_404a
  python scripts/eval_manhole_judge.py --scan ... --judge models/candidate.pt --json
"""

import argparse
import json
import sys
from pathlib import Path

import cv2

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from scripts.train_manhole_judge import (
    AMBIGUOUS,
    HOLDOUT_REAL,
    REAL_POSITIVES,
    _key,
)
from src.detection import manhole_filter

# Frozen hand review (2026-08-23) of the non-cover detections that score
# highest, so "max real damage" is graded against the same denominator in
# every experiment. Anything unlisted counts as real damage, so this number is
# pessimistic by construction.
#
# f00465 is an unlabelled 15th COVER sighting, not damage and not a shadow: it
# is the same hatched cover as f00466 one frame earlier. Verified by tracking
# it across consecutive frames — the box moves down-frame and its width goes
# 92 -> 183 px as the car halves the distance. (First reviewed from the crop
# alone it looks like the leading edge of a nearby tree shadow, which is how
# both this pass and the 2026-08-20 calibration comment initially misfiled it.)
# Left out of REAL_POSITIVES deliberately: that table is the 2026-08-20
# training label set and moving it would silently change what the trainer
# fits. Every other top offender (0.731 raveled patch, 0.709 / 0.701 faint
# transverse cracks) is real damage and stays in the denominator.
REVIEWED_NON_DAMAGE = {
    ("f00465.jpg", 1653, 853): "15th cover sighting (same cover as f00466)",
}


def _use_judge(judge_path: Path | None) -> None:
    """Point the filter at a specific judge file and drop the cached model."""
    if judge_path is not None:
        manhole_filter.MANHOLE_JUDGE_PATH = judge_path
    manhole_filter._judge_cache.clear()


def _save_context_crop(img, bbox, out_path: Path, label: str) -> None:
    """Write a zoomed, boxed view of one detection for hand review."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (round(float(v)) for v in bbox)
    pad_x = max(40, x2 - x1)
    pad_y = max(40, y2 - y1)
    cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
    view = img[cy1:cy2, cx1:cx2].copy()
    if view.size == 0:
        return
    cv2.rectangle(view, (x1 - cx1, y1 - cy1), (x2 - cx1, y2 - cy1), (0, 255, 255), 2)
    scale = max(1, int(360 / max(view.shape[0], 1)))
    if scale > 1:
        view = cv2.resize(
            view, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST
        )
    cv2.putText(
        view,
        label,
        (6, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), view)


def evaluate(scan_dir: Path, threshold: float, fp_keys: set, dump_dir: Path | None):
    frames_dir = scan_dir / "frames"
    covers, noncover, ambiguous = [], [], []

    with (scan_dir / "detections.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            frame = json.loads(line)
            if not frame["detections"]:
                continue
            img = cv2.imread(str(frames_dir / frame["file"]))
            if img is None:
                continue
            for det in frame["detections"]:
                k = _key(frame["file"], det)
                res = manhole_filter.score_manhole(img, det)
                # A pre-gate zeroed the detection when no judge threshold came
                # back — the CNN never got a say.
                gated = "flag_threshold" not in res
                row = {
                    "key": k,
                    "score": res["score"],
                    "gated": gated,
                    "reason": res["signals"].get("reason", ""),
                    "class_name": det.get("class_name", "?"),
                    "bbox": det["bbox"],
                }
                if k in REAL_POSITIVES:
                    row["label"] = REAL_POSITIVES[k]
                    row["holdout"] = k in HOLDOUT_REAL
                    covers.append(row)
                    if dump_dir is not None and res["score"] < threshold:
                        _save_context_crop(
                            img,
                            det["bbox"],
                            dump_dir / f"miss_{k[0]}_{k[1]}_{k[2]}.jpg",
                            f"{REAL_POSITIVES[k]} {res['score']:.3f}",
                        )
                elif k in AMBIGUOUS:
                    ambiguous.append(row)
                else:
                    row["is_fp"] = k in fp_keys
                    noncover.append(row)

    if dump_dir is not None:
        for row in sorted(noncover, key=lambda r: -r["score"])[:15]:
            k = row["key"]
            img = cv2.imread(str(frames_dir / k[0]))
            if img is not None:
                _save_context_crop(
                    img,
                    row["bbox"],
                    dump_dir / f"offender_{row['score']:.3f}_{k[0]}_{k[1]}_{k[2]}.jpg",
                    f"{row['class_name']} {row['score']:.3f}",
                )
    return covers, noncover, ambiguous


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--scan",
        type=Path,
        default=project_root / "data" / "scans" / "scan_20260815-072223_404a",
    )
    ap.add_argument("--judge", type=Path, default=None, help="judge .pt to grade")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument(
        "--crop-mode",
        choices=("square", "wide"),
        default=None,
        help="crop the candidate was trained with (default: the installed setting)",
    )
    ap.add_argument("--fp-list", type=Path, default=None, help="frozen hand review")
    ap.add_argument("--dump-crops", type=Path, default=None)
    ap.add_argument("--label", default="", help="tag for the one-line JSON summary")
    ap.add_argument("--json", action="store_true", help="print the summary line only")
    args = ap.parse_args()

    if args.crop_mode is not None:
        manhole_filter.MANHOLE_JUDGE_CROP = args.crop_mode
    _use_judge(args.judge)
    threshold = (
        args.threshold
        if args.threshold is not None
        else manhole_filter.MANHOLE_JUDGE_THRESHOLD
    )

    fp_keys = set(REVIEWED_NON_DAMAGE)
    if args.fp_list and args.fp_list.exists():
        for k, verdict in json.loads(args.fp_list.read_text(encoding="utf-8")).items():
            if verdict == "fp":
                file, x, y = k.rsplit("|", 2)
                fp_keys.add((file, int(x), int(y)))

    covers, noncover, ambiguous = evaluate(
        args.scan, threshold, fp_keys, args.dump_crops
    )

    flagged = [c for c in covers if c["score"] >= threshold]
    holdout = [c for c in covers if c["holdout"]]
    holdout_flagged = [c for c in holdout if c["score"] >= threshold]
    nc_flagged = [n for n in noncover if n["score"] >= threshold]
    damage = [n for n in noncover if not n["is_fp"]]
    damage_flagged = [n for n in damage if n["score"] >= threshold]
    max_nc = max((n["score"] for n in noncover), default=0.0)
    max_damage = max((n["score"] for n in damage), default=0.0)

    summary = {
        "label": args.label,
        "judge": str(args.judge or manhole_filter.MANHOLE_JUDGE_PATH),
        "threshold": threshold,
        "covers_flagged": len(flagged),
        "covers_total": len(covers),
        "holdout_flagged": len(holdout_flagged),
        "holdout_total": len(holdout),
        "noncover_total": len(noncover),
        "noncover_flagged": len(nc_flagged),
        "damage_flagged": len(damage_flagged),
        "max_noncover": round(max_nc, 3),
        "max_damage": round(max_damage, 3),
        "covers_gated": sum(1 for c in covers if c["gated"]),
    }

    if not args.json:
        print(f"judge: {summary['judge']}   threshold: {threshold}")
        print(f"\nCover sightings ({len(flagged)}/{len(covers)} flag)   H = held out:")
        for c in sorted(covers, key=lambda r: -r["score"]):
            mark = "FLAG" if c["score"] >= threshold else "miss"
            tag = "H" if c["holdout"] else " "
            note = f"  [GATED: {c['reason']}]" if c["gated"] else ""
            print(
                f"  [{tag}] {mark} {c['score']:.3f}  {c['key'][0]} {c['label']}{note}"
            )
        for a in ambiguous:
            print(f"  [A] ---- {a['score']:.3f}  {a['key'][0]} ambiguous (cover+crack)")

        print(f"\nNon-cover sweep, n={len(noncover)}:")
        for thr in (0.5, 0.7, threshold, 0.9):
            n = sum(1 for x in noncover if x["score"] >= thr)
            print(f"  score>={thr:.2f}: {n} would flag")
        print(f"  max non-cover score  : {max_nc:.3f}")
        print(
            f"  max real-damage score: {max_damage:.3f}"
            f"  (fp-list marks {len(fp_keys)} as not-damage)"
        )
        print("  top offenders:")
        for n in sorted(noncover, key=lambda r: -r["score"])[:15]:
            tag = "FP " if n["is_fp"] else "DMG"
            print(f"    {tag} {n['score']:.3f} {n['key']} {n['class_name']}")
        print()
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
