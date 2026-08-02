"""Old-vs-new detector evaluation harness for the incoming RDD2022 model.

Two-level honest comparison on held-out imagery (images neither detector
trained on — e.g. data/raw/user_phase_a or datasets/crack-seg/images/test):

Level 1 — detector head-to-head (no seg model): per-class counts, confidence
  stats, and IoU>=0.5 box matching (agree / old-only / new-only). Without
  ground-truth labels this measures DISAGREEMENT, not accuracy — true mAP for
  the new model comes from its own Kaggle validation metrics.

Level 2 — app-verdict comparison: the full ensemble pipeline exactly as the
  app runs it (V2 seg + detector, default knobs) for each arm, then
  summarize_detections. An image's verdict "changes" when any headline signal
  flips: critical present, urgent present, cluster risk, structural failure.
  Pothole→CRITICAL inflation is reported explicitly (Rule 1 has no
  confidence gate — a stronger pothole detector raises critical counts).

Run examples:
  python scripts/eval_old_vs_new.py --new models/pavescan_rdd2022_v2.pt
  python scripts/eval_old_vs_new.py --new <checkpoint.pt> \
      --images data/raw/user_phase_a ../datasets/crack-seg/images/test --limit 20

Self-check (harness sanity): pass --new models/pavescan_rdd2022.pt (= --old)
and expect 100% agreement and zero verdict changes.

Outputs reports/eval_old_vs_new_<stamp>/: report.md, results.json, and
side-by-side annotated JPGs for verdict-changed images.
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from ultralytics import YOLO

from src.detection.model import (
    MODELS_DIR,
    _extract_detections,
    compute_iou,
    run_ensemble_inference,
    summarize_detections,
)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
MATCH_IOU = 0.5
VERDICT_SIGNALS = (
    "critical_present",
    "urgent_present",
    "cluster_risk",
    "structural_failure",
)


def gather_images(dirs: list[str], limit: int) -> list[Path]:
    images: list[Path] = []
    for d in dirs:
        p = Path(d)
        if not p.is_dir():
            raise SystemExit(f"--images dir not found: {p}")
        images.extend(sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS))
    if not images:
        raise SystemExit(f"no images found under {dirs}")
    return images[:limit] if limit else images


def detect_raw(model: YOLO, image: np.ndarray, conf: float, imgsz: int) -> list[dict]:
    """Raw single-detector output — no calibration, clustering, or severity."""
    result = model.predict(image, conf=conf, imgsz=imgsz, verbose=False)[0]
    return _extract_detections(result, image.shape)


def match_detections(old: list[dict], new: list[dict]) -> dict:
    """Greedy IoU>=MATCH_IOU matching between the two detectors' boxes."""
    used_new: set[int] = set()
    same_class = cross_class = 0
    for o in old:
        best_j, best_iou = -1, 0.0
        for j, n in enumerate(new):
            if j in used_new:
                continue
            iou = compute_iou(o["bbox"], n["bbox"])
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_iou >= MATCH_IOU:
            used_new.add(best_j)
            if o["class_name"] == new[best_j]["class_name"]:
                same_class += 1
            else:
                cross_class += 1
    return {
        "matched_same_class": same_class,
        "matched_diff_class": cross_class,
        "old_only": len(old) - same_class - cross_class,
        "new_only": len(new) - len(used_new),
    }


def class_stats(detections: list[dict]) -> dict:
    stats: dict[str, dict] = {}
    for d in detections:
        s = stats.setdefault(d["class_name"], {"count": 0, "conf_sum": 0.0})
        s["count"] += 1
        s["conf_sum"] += d["confidence"]
    return {
        name: {"count": s["count"], "mean_conf": round(s["conf_sum"] / s["count"], 3)}
        for name, s in stats.items()
    }


def verdict_signals(summary: dict) -> dict:
    return {
        "critical_present": summary["by_priority"].get("critical", 0) > 0,
        "urgent_present": summary["by_priority"].get("urgent", 0) > 0,
        "cluster_risk": bool(summary.get("cluster_risk")),
        "structural_failure": bool(summary.get("has_structural_failure")),
    }


def merge_class_totals(total: dict, per_image: dict) -> None:
    for name, s in per_image.items():
        t = total.setdefault(name, {"count": 0, "conf_sum": 0.0})
        t["count"] += s["count"]
        t["conf_sum"] += s["mean_conf"] * s["count"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--old", default=str(MODELS_DIR / "pavescan_rdd2022.pt"))
    parser.add_argument("--new", default=str(MODELS_DIR / "pavescan_rdd2022_v2.pt"))
    parser.add_argument("--seg", default=str(MODELS_DIR / "pavescan_crack_seg_v2.pt"))
    parser.add_argument(
        "--images",
        nargs="+",
        default=[str(project_root / "data" / "raw" / "user_phase_a")],
    )
    parser.add_argument("--limit", type=int, default=0, help="max images (0 = all)")
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--out", default=str(project_root / "reports"))
    parser.add_argument(
        "--max-sidebysides",
        type=int,
        default=8,
        help="cap on side-by-side JPGs written for verdict-changed images",
    )
    args = parser.parse_args()

    for path_arg in (args.old, args.new, args.seg):
        if not Path(path_arg).exists():
            raise SystemExit(f"model file not found: {path_arg}")

    images = gather_images(args.images, args.limit)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) / f"eval_old_vs_new_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"old: {args.old}\nnew: {args.new}\nseg (level 2): {args.seg}")
    print(
        f"images: {len(images)} | conf {args.conf} | imgsz {args.imgsz}\nout: {out_dir}\n"
    )

    old_det, new_det = YOLO(args.old), YOLO(args.new)
    seg = YOLO(args.seg)
    old_stem, new_stem, seg_stem = (
        Path(p).stem for p in (args.old, args.new, args.seg)
    )

    level1_totals: dict[str, dict] = {"old": {}, "new": {}}
    match_totals = {
        "matched_same_class": 0,
        "matched_diff_class": 0,
        "old_only": 0,
        "new_only": 0,
    }
    priority_totals = {
        "old": {"critical": 0, "urgent": 0, "monitor": 0, "routine": 0},
        "new": {"critical": 0, "urgent": 0, "monitor": 0, "routine": 0},
    }
    per_image_rows: list[dict] = []
    changed_images: list[str] = []
    sidebysides_written = 0
    t_start = time.perf_counter()

    for idx, img_path in enumerate(images, 1):
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"  [skip] unreadable image: {img_path.name}")
            continue

        # --- Level 1: raw detector head-to-head ---
        old_raw = detect_raw(old_det, image, args.conf, args.imgsz)
        new_raw = detect_raw(new_det, image, args.conf, args.imgsz)
        matches = match_detections(old_raw, new_raw)
        for key in match_totals:
            match_totals[key] += matches[key]
        old_classes, new_classes = class_stats(old_raw), class_stats(new_raw)
        merge_class_totals(level1_totals["old"], old_classes)
        merge_class_totals(level1_totals["new"], new_classes)

        # --- Level 2: full app ensemble pipeline, one arm per detector ---
        arm_results = {}
        for arm, det_model, det_stem in (
            ("old", old_det, old_stem),
            ("new", new_det, new_stem),
        ):
            arm_results[arm] = run_ensemble_inference(
                {seg_stem: seg, det_stem: det_model},
                image,
                confidence=args.conf,
                imgsz=args.imgsz,
            )
        summary_old = summarize_detections(arm_results["old"]["detections"])
        summary_new = summarize_detections(arm_results["new"]["detections"])
        signals_old, signals_new = (
            verdict_signals(summary_old),
            verdict_signals(summary_new),
        )
        verdict_changed = signals_old != signals_new
        for arm, summary in (("old", summary_old), ("new", summary_new)):
            for level, n in summary["by_priority"].items():
                priority_totals[arm][level] = priority_totals[arm].get(level, 0) + n

        row = {
            "image": img_path.name,
            "level1": {"old": old_classes, "new": new_classes, "matches": matches},
            "level2": {
                "old": {
                    "total": summary_old["total_detections"],
                    "by_priority": summary_old["by_priority"],
                    "signals": signals_old,
                },
                "new": {
                    "total": summary_new["total_detections"],
                    "by_priority": summary_new["by_priority"],
                    "signals": signals_new,
                },
            },
            "verdict_changed": verdict_changed,
            "changed_signals": [
                s for s in VERDICT_SIGNALS if signals_old[s] != signals_new[s]
            ],
        }
        per_image_rows.append(row)

        if verdict_changed:
            changed_images.append(img_path.name)
            if sidebysides_written < args.max_sidebysides:
                side = np.hstack(
                    [
                        arm_results["old"]["annotated_image"],
                        arm_results["new"]["annotated_image"],
                    ]
                )
                cv2.imwrite(str(out_dir / f"changed_{img_path.stem}.jpg"), side)
                sidebysides_written += 1

        flag = "VERDICT CHANGED" if verdict_changed else "same verdict"
        print(
            f"  [{idx}/{len(images)}] {img_path.name}: old {len(old_raw)} / "
            f"new {len(new_raw)} raw dets — {flag}"
        )

    elapsed = time.perf_counter() - t_start

    def finalize(totals: dict) -> dict:
        return {
            name: {
                "count": t["count"],
                "mean_conf": round(t["conf_sum"] / t["count"], 3)
                if t["count"]
                else 0.0,
            }
            for name, t in sorted(totals.items())
        }

    results = {
        "generated": stamp,
        "settings": {
            "old": args.old,
            "new": args.new,
            "seg": args.seg,
            "conf": args.conf,
            "imgsz": args.imgsz,
            "images_dirs": args.images,
            "images_evaluated": len(per_image_rows),
        },
        "level1": {
            "per_class": {arm: finalize(level1_totals[arm]) for arm in ("old", "new")},
            "matching": match_totals,
        },
        "level2": {
            "priority_totals": priority_totals,
            "verdict_changed_images": changed_images,
            "verdict_changed_count": len(changed_images),
        },
        "per_image": per_image_rows,
        "elapsed_seconds": round(elapsed, 1),
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))

    write_report(out_dir, results)
    print(
        f"\ndone in {elapsed:.0f}s — {len(changed_images)}/{len(per_image_rows)} verdicts "
        f"changed. Report: {out_dir / 'report.md'}"
    )


def write_report(out_dir: Path, r: dict) -> None:
    s = r["settings"]
    l1, l2 = r["level1"], r["level2"]
    all_classes = sorted(set(l1["per_class"]["old"]) | set(l1["per_class"]["new"]))
    m = l1["matching"]

    lines = [
        "# Old vs New Detector Evaluation",
        "",
        (
            f"Generated {r['generated']} — {s['images_evaluated']} held-out images "
            f"({', '.join(s['images_dirs'])}), conf {s['conf']}, imgsz {s['imgsz']}."
        ),
        "",
        f"- Old detector: `{s['old']}`",
        f"- New detector: `{s['new']}`",
        f"- Seg model (level 2 ensembles): `{s['seg']}`",
        "",
        "**Honesty note:** these images have no ground-truth labels, so level 1",
        "measures detector DISAGREEMENT, not accuracy. The new model's true",
        "per-class accuracy (mAP) comes from its Kaggle validation metrics.",
        "Level 2 answers the question that matters for the app: does the",
        "severity/priority VERDICT a road manager sees actually change?",
        "",
        "## Level 1 — raw detector head-to-head",
        "",
        "| Class | Old count | Old mean conf | New count | New mean conf |",
        "|---|---|---|---|---|",
    ]
    for cls in all_classes:
        o = l1["per_class"]["old"].get(cls, {"count": 0, "mean_conf": 0.0})
        n = l1["per_class"]["new"].get(cls, {"count": 0, "mean_conf": 0.0})
        lines.append(
            f"| {cls} | {o['count']} | {o['mean_conf']} | {n['count']} | {n['mean_conf']} |"
        )
    lines += [
        "",
        (
            f"Box matching at IoU>={MATCH_IOU}: **{m['matched_same_class']} same-class**, "
            f"{m['matched_diff_class']} different-class, {m['old_only']} old-only, "
            f"{m['new_only']} new-only."
        ),
        "",
        "## Level 2 — app verdict comparison (full ensemble pipeline)",
        "",
        "| Priority | Old ensemble | New ensemble |",
        "|---|---|---|",
    ]
    for level in ("critical", "urgent", "monitor", "routine"):
        lines.append(
            f"| {level.upper()} | {l2['priority_totals']['old'].get(level, 0)} "
            f"| {l2['priority_totals']['new'].get(level, 0)} |"
        )
    crit_old = l2["priority_totals"]["old"].get("critical", 0)
    crit_new = l2["priority_totals"]["new"].get("critical", 0)
    lines += [
        "",
        f"**Verdict changed on {l2['verdict_changed_count']} of "
        f"{s['images_evaluated']} images**"
        + (
            f": {', '.join(l2['verdict_changed_images'])}"
            if l2["verdict_changed_images"]
            else "."
        ),
        "",
        (
            f"Pothole→CRITICAL inflation check: critical detections went "
            f"{crit_old} → {crit_new}. Every Pothole detection is CRITICAL by app "
            f"rule regardless of confidence — if the new detector inflates this, "
            f"consider a calibrated-confidence gate before shipping it as default."
        ),
        "",
        (
            "Side-by-side annotated images (old | new) for changed verdicts are in "
            "this folder as `changed_*.jpg`."
        ),
    ]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
