"""Grade a pothole judge against the frozen acceptance set, without retraining.

Everything is scored THROUGH THE DEPLOYED PATH (pothole_filter.score_pothole:
scope pre-gates plus the CNN), so a number here is a number the app would
produce. The manhole track learned that the hard way -- a trainer's own
validation block can only grade the model it just made, which made every
experiment cost a full training run and made runs incomparable.

Four measurements, all pre-registered before any weights existed:

1. The 18 demo-scan false positives. The safety half. The zero-FP threshold is
   the smallest cut at which none of them confirms.
2. The 7 nominated "real potholes" -- the ORIGINAL pre-registered ship rule.
   Hand review (2026-08-24, see pothole_acceptance) found none of the 7 is a
   pothole, so a correct judge scores 0/7 here. Reported anyway, graded as
   written, never quietly dropped.
3. Held-out RDD2022 D40 -- real labelled potholes the model never saw. The
   supplementary recall axis the amended rule grades.
4. Held-out RDD2022 non-D40 -- false-confirm rate on cracks, seams and plain
   road.

The operating threshold T is chosen on the VALIDATION fifth (smallest cut at
which validation non-D40 false-confirms stay at or under 2%), never on the
acceptance crops and never on the holdout. Selection and reporting live on
different data; that is the whole point of the three-way split.

Run:
  python scripts/eval_pothole_judge.py --judge models/exp/pothole_seed42.pt
  python scripts/eval_pothole_judge.py --judges models/exp/*.pt --json
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from collections import Counter

from scripts.fetch_rdd2022_crops import NEGATIVE_CLASSES, POSITIVE_CLASSES, _parse_boxes
from scripts.pothole_acceptance import (
    ACCEPTANCE_FP,
    ACCEPTANCE_POS,
    DEFAULT_SCAN,
    rdd_split,
    resolve_source,
)
from src.detection import pothole_filter
from src.detection.pothole_filter import POTHOLE_CLASSES, confirm_potholes

DEFAULT_CROPS = Path(r"C:\Garage\civil-drone\datasets\rdd2022\crops")
DEFAULT_RAW = Path(r"C:\Garage\civil-drone\datasets\rdd2022\raw")

# Amended ship rule, 2026-08-24 (planner session, before any result was seen).
FP_MARGIN = 0.05  # worst FP score must sit this far below T
MIN_HOLDOUT_RECALL = 0.80
MAX_HOLDOUT_FALSE_CONFIRM = 0.02
VAL_FALSE_CONFIRM_TARGET = 0.02  # what T is tuned to on validation


def _use_judge(judge_path: Path | None) -> None:
    """Point the filter at a specific judge file and drop the cached model."""
    if judge_path is not None:
        pothole_filter.POTHOLE_JUDGE_PATH = judge_path
    pothole_filter._judge_cache.clear()


def _scan_detection(scan_dir: Path, fname: str, x1: int, y1: int) -> dict:
    """The full detection dict for a keyed acceptance FP, read from the scan."""
    for line in (scan_dir / "detections.jsonl").open(encoding="utf-8"):
        fr = json.loads(line)
        if fr["file"] != fname:
            continue
        for det in fr["detections"]:
            b = det["bbox"]
            if round(float(b[0])) == x1 and round(float(b[1])) == y1:
                return det
    raise KeyError(f"{fname} {x1},{y1} not found in the scan")


def score_acceptance_fp(scan_dir: Path) -> list[tuple]:
    """(key, note, score) for each of the 18, through the deployed path."""
    frames = scan_dir / "frames"
    out = []
    for key, (_conf, note) in sorted(ACCEPTANCE_FP.items()):
        img = cv2.imread(str(frames / key[0]))
        if img is None:
            print(f"  MISSING frame {key[0]}")
            continue
        det = _scan_detection(scan_dir, *key)
        out.append((key, note, pothole_filter.score_pothole(img, det)["score"]))
    return out


def score_acceptance_pos() -> list[tuple]:
    """(id, verdict, score) for each of the 7 nominated positives."""
    out = []
    for p in ACCEPTANCE_POS:
        src = resolve_source(p["source"])
        img = cv2.imread(str(src))
        if img is None:
            print(f"  MISSING {src}")
            continue
        det = {"class_name": "Pothole", "confidence": p["det_conf"], "bbox": p["bbox"]}
        out.append(
            (p["id"], p["verdict"], pothole_filter.score_pothole(img, det)["score"])
        )
    return out


# ---------------------------------------------------------------------------
# RDD2022 splits, scored through the deployed path
# ---------------------------------------------------------------------------
def _resolve_rdd_crop(name: str, raw_root: Path):
    """Recover (source image path, bbox) for one RDD2022 crop filename.

    The fetcher encodes country, image stem, box index and class in the name,
    and the box index is an index into the same deterministically-filtered list
    the fetcher built -- so the original box is recoverable without a manifest.
    Re-cutting from the source is what lets these crops go through
    score_pothole's pre-gates instead of straight into the CNN.
    """
    stem = name[:-4]  # drop .png
    parts = stem.rsplit("_", 2)
    if len(parts) != 3:  # road patch: country_stem_rN
        return None
    head, idx_s, cls = parts
    if not idx_s.isdigit():
        return None
    country = next((c for c in _COUNTRIES if head.startswith(c + "_")), None)
    if country is None:
        return None
    img_stem = head[len(country) + 1 :]
    xml = raw_root / country / "train" / "annotations" / "xmls" / f"{img_stem}.xml"
    if not xml.exists():
        return None
    boxes = _parse_boxes(xml)
    wanted = [b for b in boxes if b[0] in POSITIVE_CLASSES | NEGATIVE_CLASSES]
    i = int(idx_s)
    if i >= len(wanted) or wanted[i][0] != cls:
        return None
    return raw_root / country / "train" / "images" / f"{img_stem}.jpg", wanted[i][1:]


_COUNTRIES = ["Japan", "India", "Czech", "United_States", "China_MotorBike"]


def score_rdd_split(crops_root: Path, raw_root: Path, want: str, limit: int):
    """(pothole_scores, other_scores) for one split, through the deployed path."""
    pos_scores, neg_scores = [], []

    for path in sorted((crops_root / "pos_D40").glob("*.png")):
        if rdd_split(path.name) != want or len(pos_scores) >= limit:
            continue
        resolved = _resolve_rdd_crop(path.name, raw_root)
        if resolved is None:
            continue
        img = cv2.imread(str(resolved[0]))
        if img is None:
            continue
        det = {"class_name": "Pothole", "confidence": 1.0, "bbox": list(resolved[1])}
        pos_scores.append(pothole_filter.score_pothole(img, det)["score"])

    for d in ("neg_D00", "neg_D10", "neg_D20"):
        for path in sorted((crops_root / d).glob("*.png")):
            if rdd_split(path.name) != want or len(neg_scores) >= limit:
                continue
            resolved = _resolve_rdd_crop(path.name, raw_root)
            if resolved is None:
                continue
            img = cv2.imread(str(resolved[0]))
            if img is None:
                continue
            det = {
                "class_name": "Pothole",
                "confidence": 1.0,
                "bbox": list(resolved[1]),
            }
            neg_scores.append(pothole_filter.score_pothole(img, det)["score"])

    return np.array(pos_scores), np.array(neg_scores)


def pick_threshold(val_neg: np.ndarray) -> float:
    """Smallest T on a 0.001 grid keeping validation false-confirms <= 2%.

    Pre-registered before training. Uses ONLY validation negatives -- never the
    acceptance crops, never the holdout.
    """
    if val_neg.size == 0:
        return 1.0
    for t in np.arange(0.0, 1.0001, 0.001):
        if float((val_neg >= t).mean()) <= VAL_FALSE_CONFIRM_TARGET:
            return round(float(t), 3)
    return 1.0


def grade(judge: Path, scan_dir: Path, crops: Path, raw: Path, limit: int) -> dict:
    _use_judge(judge)
    if pothole_filter.judge_status() != "ready":
        sys.exit(f"FATAL: judge at {judge} is {pothole_filter.judge_status()}")

    val_pos, val_neg = score_rdd_split(crops, raw, "val", limit)
    t = pick_threshold(val_neg)

    hold_pos, hold_neg = score_rdd_split(crops, raw, "holdout", limit)
    fps = score_acceptance_fp(scan_dir)
    poss = score_acceptance_pos()

    fp_scores = np.array([s for _, _, s in fps])
    worst_fp = float(fp_scores.max()) if fp_scores.size else 0.0
    zero_fp_t = round(min(1.0, worst_fp + 0.001), 3)

    # The frontier the ORIGINAL plan asked for: how much recall survives if the
    # threshold is raised until not one demo false positive confirms. Reporting
    # only -- it is derived from the acceptance FPs, so it can never be used to
    # pick T.
    zfp = zero_fp_t

    return {
        "judge": str(judge),
        "T": t,
        "zero_fp_frontier": {
            "threshold": zfp,
            "holdout_recall": float((hold_pos >= zfp).mean()) if hold_pos.size else 0.0,
            "holdout_false_confirm": (
                float((hold_neg >= zfp).mean()) if hold_neg.size else 0.0
            ),
            "nominated_confirm": sum(1 for _, _, s in poss if s >= zfp),
        },
        "val": {
            "n_pos": int(val_pos.size),
            "n_neg": int(val_neg.size),
            "recall_at_T": float((val_pos >= t).mean()) if val_pos.size else 0.0,
            "false_confirm_at_T": float((val_neg >= t).mean()) if val_neg.size else 0.0,
        },
        "holdout": {
            "n_pos": int(hold_pos.size),
            "n_neg": int(hold_neg.size),
            "recall_at_T": float((hold_pos >= t).mean()) if hold_pos.size else 0.0,
            "false_confirm_at_T": float((hold_neg >= t).mean())
            if hold_neg.size
            else 0.0,
        },
        "demo_fp": {
            "n": int(fp_scores.size),
            "confirm_at_T": int((fp_scores >= t).sum()),
            "worst_score": round(worst_fp, 3),
            "zero_fp_threshold": zero_fp_t,
            "margin_at_T": round(t - worst_fp, 3),
            "scores": [{"frame": k[0], "note": n, "score": s} for k, n, s in fps],
        },
        "nominated_pos": {
            "n": len(poss),
            "confirm_at_T": sum(1 for _, _, s in poss if s >= t),
            "scores": [{"id": i, "verdict": v, "score": s} for i, v, s in poss],
        },
    }


def verdict(r: dict) -> tuple[bool, list[str]]:
    """Amended ship rule (a)-(c). Clause (d) is measured separately."""
    reasons = []
    ok = True
    if r["demo_fp"]["confirm_at_T"] != 0:
        ok = False
        reasons.append(f"(a) {r['demo_fp']['confirm_at_T']}/18 demo FPs confirm at T")
    elif r["demo_fp"]["margin_at_T"] < FP_MARGIN:
        ok = False
        reasons.append(
            f"(a) FP margin {r['demo_fp']['margin_at_T']:.3f} < {FP_MARGIN} "
            f"(worst FP {r['demo_fp']['worst_score']:.3f} vs T {r['T']:.3f})"
        )
    if r["holdout"]["recall_at_T"] < MIN_HOLDOUT_RECALL:
        ok = False
        reasons.append(
            f"(b) holdout D40 recall {r['holdout']['recall_at_T']:.3f} < {MIN_HOLDOUT_RECALL}"
        )
    if r["holdout"]["false_confirm_at_T"] > MAX_HOLDOUT_FALSE_CONFIRM:
        ok = False
        reasons.append(
            f"(c) holdout false-confirm {r['holdout']['false_confirm_at_T']:.3f} "
            f"> {MAX_HOLDOUT_FALSE_CONFIRM}"
        )
    return ok, reasons


def check_no_collateral(scan_dir: Path, judge: Path) -> dict:
    """Amended ship rule clause (d), MEASURED over the whole demo scan.

    confirm_potholes only looks at Pothole-class detections, so "no other class
    moves" is true by construction -- which is exactly why it is measured rather
    than asserted. Runs every detection in all 693 frames through the real
    function and counts what actually changed.
    """
    _use_judge(judge)
    seen = Counter()
    touched_non_pothole = []
    confirmed = []

    for line in (scan_dir / "detections.jsonl").open(encoding="utf-8"):
        fr = json.loads(line)
        if not fr["detections"]:
            continue
        img = cv2.imread(str(scan_dir / "frames" / fr["file"]))
        if img is None:
            continue
        before = [dict(d) for d in fr["detections"]]
        confirm_potholes(img, fr["detections"])
        for was, now in zip(before, fr["detections"], strict=True):
            seen[was["class_name"]] += 1
            added = set(now) - set(was)
            if was["class_name"] not in POTHOLE_CLASSES and added:
                touched_non_pothole.append(
                    (fr["file"], was["class_name"], sorted(added))
                )
            if now.get("pothole_confirmed"):
                confirmed.append((fr["file"], was["class_name"], now["pothole_score"]))

    return {
        "detections_seen": sum(seen.values()),
        "by_class": dict(seen),
        "non_pothole_touched": len(touched_non_pothole),
        "examples": touched_non_pothole[:5],
        "confirmed": confirmed,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", type=Path, action="append", dest="judges", required=True)
    ap.add_argument("--scan", type=Path, default=DEFAULT_SCAN)
    ap.add_argument("--crops", type=Path, default=DEFAULT_CROPS)
    ap.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    ap.add_argument("--limit", type=int, default=400, help="max crops per split arm")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument(
        "--clause-d",
        action="store_true",
        help="measure collateral over the whole scan (first judge only)",
    )
    args = ap.parse_args()

    results = []
    for j in args.judges:
        print(f"\n=== {j.name} ===")
        r = grade(j, args.scan, args.crops, args.raw, args.limit)
        ok, reasons = verdict(r)
        r["ship"] = ok
        r["fail_reasons"] = reasons
        results.append(r)
        print(
            f"  T={r['T']:.3f}  (val false-confirm {r['val']['false_confirm_at_T']:.3f}"
            f" on n={r['val']['n_neg']})"
        )
        print(
            f"  demo FPs   : {r['demo_fp']['confirm_at_T']}/{r['demo_fp']['n']} confirm"
            f" | worst {r['demo_fp']['worst_score']:.3f}"
            f" | zero-FP threshold {r['demo_fp']['zero_fp_threshold']:.3f}"
            f" | margin {r['demo_fp']['margin_at_T']:+.3f}"
        )
        print(
            f"  holdout D40: recall {r['holdout']['recall_at_T']:.3f}"
            f" on n={r['holdout']['n_pos']}"
            f" | false-confirm {r['holdout']['false_confirm_at_T']:.3f}"
            f" on n={r['holdout']['n_neg']}"
        )
        print(
            f"  nominated 7: {r['nominated_pos']['confirm_at_T']}/{r['nominated_pos']['n']}"
            " confirm (ORIGINAL rule; hand review says none of the 7 is a pothole)"
        )
        z = r["zero_fp_frontier"]
        print(
            f"  zero-FP    : at {z['threshold']:.3f} -> holdout recall "
            f"{z['holdout_recall']:.3f} | nominated {z['nominated_confirm']}/7"
        )
        print(f"  SHIP: {'YES' if ok else 'NO'}")
        for reason in reasons:
            print(f"    - {reason}")

    print("\n--- frontier table ---")
    print(
        "| judge | T | demo FP@T | worst FP | holdout recall@T | holdout FC@T | "
        "nominated@T | zero-FP thr | holdout recall@zeroFP | ship |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in results:
        z = r["zero_fp_frontier"]
        print(
            f"| {Path(r['judge']).stem} | {r['T']:.3f} "
            f"| {r['demo_fp']['confirm_at_T']}/{r['demo_fp']['n']} "
            f"| {r['demo_fp']['worst_score']:.3f} "
            f"| {r['holdout']['recall_at_T']:.3f} "
            f"| {r['holdout']['false_confirm_at_T']:.3f} "
            f"| {r['nominated_pos']['confirm_at_T']}/{r['nominated_pos']['n']} "
            f"| {z['threshold']:.3f} "
            f"| {z['holdout_recall']:.3f} "
            f"| {'YES' if r['ship'] else 'NO'} |"
        )

    if args.clause_d:
        print("\n--- clause (d): collateral over the full demo scan ---")
        c = check_no_collateral(args.scan, args.judges[0])
        print(f"  detections seen : {c['detections_seen']}")
        print(f"  by class        : {c['by_class']}")
        print(f"  non-pothole detections modified: {c['non_pothole_touched']}")
        for ex in c["examples"]:
            print(f"    {ex}")
        print(f"  potholes confirmed: {len(c['confirmed'])}")
        for f, cls, sc in c["confirmed"][:20]:
            print(f"    {f} {cls} score={sc}")

    if args.json:
        args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
