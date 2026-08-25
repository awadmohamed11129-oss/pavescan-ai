"""The FROZEN pothole-judge acceptance set: what the judge is graded against.

This table is the whole reason the result can be believed, so it is written
BEFORE any model exists and never edited afterwards. Same role as
train_manhole_judge.REAL_POSITIVES and eval_manhole_judge.REVIEWED_NON_DAMAGE:
one table, imported by the trainer and the evaluator, never duplicated.

Two halves:

- ACCEPTANCE_FP -- the 18 Pothole-class detections on the bundled demo scan.
  Every CRITICAL the recruiter-facing Report prints today. None is a pothole.
  T6 examined all 18 crops; this session re-cut and re-viewed them.
  NOTE, corrected here: T6's write-up calls these "transverse cracks and sealed
  seams". Nine of them are boxed verbatim in the manhole judge's own
  hand-labelled cover table (train_manhole_judge.REAL_POSITIVES), so the set is
  really covers AND cracks/seams. Both are negatives for a pothole judge, so no
  arithmetic moves -- but the inherited wording was wrong and is not repeated.

- ACCEPTANCE_POS -- the 7 crops nominated as real potholes by the campaign plan:
  2 from the built-in samples, 5 from the Pothole-class detections in
  reports/eval_old_vs_new_20260817_010353.

TWO DEFECTS IN THE NOMINATED POSITIVES, both measured this session, both
recorded rather than quietly repaired:

1. DUPLICATE. data/raw/user_phase_a/img_street_pothole.png and
   data/demo/samples/01_street_pothole.jpg are the same photograph (1600x1200,
   both detect one Pothole at conf 0.220, boxes agree to 0.2 px). 7 nominated
   crops, 6 unique physical objects.

2. COLLISION -- the same detection is nominated as BOTH a positive and a
   negative. data/demo/samples/02_dashcam_pothole_manhole.jpg is byte-identical
   to the demo scan's frames/f00172.jpg (sha256 da56a917fbaa40b9..., 694,815
   bytes, mean abs pixel diff 0.0), and its single Pothole box
   [616.3, 1022.8, 761.9, 1077.4] is ACCEPTANCE_FP entry ("f00172.jpg", 616,
   1023). The scan records it at conf 0.248 because the manhole judge already
   flagged it as a cover and halved 0.4958. T6's table listed that 0.248 as a
   "real pothole" without noticing it is the flagged cover.

Neither defect is resolved by adjusting the ship rule -- the pre-registered rule
is graded exactly as written, over all 7 nominated crops. What this module adds
is a hand verdict per crop, frozen before any score existed, so the same
frontier can also be read over only the crops that are actually potholes. Both
numbers get reported. Neither is ever substituted for the other.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.detection.shadow_filter import crop_for_judge

# The scan, the eval images and data/raw are all git-ignored, so they exist only
# in the main checkout. This worktree reads them; it never writes there.
MAIN_ROOT = Path(r"C:\Garage\civil-drone\pavescan-ai")
DATASETS_ROOT = Path(r"C:\Garage\civil-drone\datasets")
DEFAULT_SCAN = MAIN_ROOT / "data" / "scans" / "scan_20260815-072223_404a"


# ---------------------------------------------------------------------------
# Negatives: the 18 Pothole detections on the demo scan
# ---------------------------------------------------------------------------
# Keyed (frame file, round(x1), round(y1)) -- the same key shape
# train_manhole_judge._key builds, so the two label tables can be cross-checked
# directly. Values: (detector confidence as stored in the scan, note).
#
# The raw scan holds 19 Pothole detections; f00465 is dropped by video dedup
# (it merges with f00466, one physical object) and so never reaches the Report.
# These 18 are what data/demo/demo_scan/results.json carries and what the
# Report prints as CRITICAL.
#
# "cover" notes are not this session's opinion: those keys appear verbatim in
# train_manhole_judge.REAL_POSITIVES, the 2026-08-20 hand-label pass.
ACCEPTANCE_FP = {
    ("f00172.jpg", 616, 1023): (0.248, "manhole (REAL_POSITIVES; manhole_suspect)"),
    ("f00352.jpg", 1764, 1067): (0.177, "shadow_suspect in scan"),
    ("f00357.jpg", 700, 1132): (0.295, "highest-confidence FP"),
    ("f00401.jpg", 997, 882): (0.235, "grate (REAL_POSITIVES)"),
    ("f00426.jpg", 204, 961): (0.131, "shadow_suspect in scan"),
    ("f00435.jpg", 541, 839): (0.146, "grate-far (REAL_POSITIVES; manhole_suspect)"),
    ("f00446.jpg", 1056, 856): (0.106, "grate (REAL_POSITIVES; manhole_suspect)"),
    ("f00447.jpg", 1097, 950): (0.151, "grate (REAL_POSITIVES; manhole_suspect)"),
    ("f00461.jpg", 699, 861): (0.152, ""),
    ("f00462.jpg", 322, 999): (0.247, "manhole-rusty (REAL_POSITIVES)"),
    ("f00466.jpg", 1530, 1039): (
        0.064,
        "cover-hatched (REAL_POSITIVES; manhole_suspect)",
    ),
    ("f00479.jpg", 1344, 880): (0.262, "grate-far (REAL_POSITIVES)"),
    ("f00489.jpg", 1375, 872): (0.196, ""),
    ("f00490.jpg", 1520, 993): (0.234, ""),
    ("f00506.jpg", 1284, 933): (0.203, "plate (REAL_POSITIVES)"),
    ("f00541.jpg", 1287, 992): (0.186, ""),
    ("f00544.jpg", 1048, 965): (0.209, ""),
    ("f00555.jpg", 1859, 833): (0.201, ""),
}

# ---------------------------------------------------------------------------
# Positives: the 7 nominated real potholes
# ---------------------------------------------------------------------------
# bbox and det_conf are measured, not copied: models/pavescan_rdd2022_v2.pt at
# conf 0.15 / imgsz 1280, the same settings as the eval report's level 1. All
# five eval confidences reproduce it (0.153 / 0.486 / 0.162 / 0.214 / 0.220).
#
# "verdict" is the frozen hand label from viewing every crop, written before any
# pothole judge existed. "duplicate_of" and "same_as_fp" record the two defects
# described in the module docstring.
ACCEPTANCE_POS = [
    {
        "id": "sample_01_street",
        "source": "repo:data/demo/samples/01_street_pothole.jpg",
        "bbox": [357.6, 463.5, 524.1, 578.8],
        "det_conf": 0.2205,
        "verdict": "not-pothole",
        "duplicate_of": None,
        "same_as_fp": None,
        "note": (
            "box is on block/alligator cracking with the surface intact -- "
            "aggregate texture runs continuously across it. This photo DOES "
            "contain a real pothole (open cavity, broken edges, bottom-centre "
            "of frame) but the detector did not box it as Pothole; the box and "
            "the pothole are different objects"
        ),
    },
    {
        "id": "sample_02_dashcam",
        "source": "repo:data/demo/samples/02_dashcam_pothole_manhole.jpg",
        "bbox": [616.3, 1022.8, 761.9, 1077.4],
        "det_conf": 0.4958,
        "verdict": "not-pothole",
        "duplicate_of": None,
        "same_as_fp": ("f00172.jpg", 616, 1023),
        "note": (
            "utility cover at a grazing angle: smooth ellipse flush with fresh "
            "asphalt, dark rim arc, no cavity. Corroborated independently -- "
            "train_manhole_judge.REAL_POSITIVES labels this exact key 'manhole' "
            "(2026-08-20 pass) and the shipped manhole judge scores it 0.832, "
            "above its 0.80 flag threshold. The file name says so too"
        ),
    },
    {
        "id": "eval_img_street",
        "source": "main:data/raw/user_phase_a/img_street_pothole.png",
        "bbox": [357.7, 463.5, 524.3, 578.9],
        "det_conf": 0.2202,
        "verdict": "not-pothole",
        "duplicate_of": "sample_01_street",
        "same_as_fp": None,
        "note": "same photograph and same box as sample_01_street",
    },
    {
        "id": "eval_1675",
        "source": "datasets:crack-seg/images/test/1675.rf.e3aa3f8d28d0247ef0284dd46dacc29f.jpg",
        "bbox": [137.8, 305.4, 171.0, 416.0],
        "det_conf": 0.1527,
        "verdict": "not-pothole",
        "duplicate_of": None,
        "same_as_fp": None,
        "note": "longitudinal crack; box is 33x111 px, aspect 0.30 -- a sliver",
    },
    {
        "id": "eval_3063",
        "source": "datasets:crack-seg/images/test/3063.rf.8e65e867e7dac42c2cbfcc6107ea6a5c.jpg",
        "bbox": [20.1, 79.1, 49.8, 102.8],
        "det_conf": 0.4865,
        "verdict": "not-pothole",
        "duplicate_of": None,
        "same_as_fp": None,
        "note": (
            "closed-loop hairline crack about 30x24 px on light concrete; the "
            "loop interior is the same brightness as the surround, so there is "
            "no cavity -- an incipient spall outline, not a hole"
        ),
    },
    {
        "id": "eval_3137",
        "source": "datasets:crack-seg/images/test/3137.rf.a83bb9c7dcb0b1dab1a5bf818c423185.jpg",
        "bbox": [153.8, 174.8, 278.4, 237.4],
        "det_conf": 0.1619,
        "verdict": "not-pothole",
        "duplicate_of": None,
        "same_as_fp": None,
        "note": "box straddles a transverse crack running the width of the frame",
    },
    {
        "id": "eval_3872",
        "source": "datasets:crack-seg/images/test/3872.rf.0e39fa77d324ee70da6d5e31e943678c.jpg",
        "bbox": [0.1, 261.9, 113.2, 336.9],
        "det_conf": 0.2141,
        "verdict": "not-pothole",
        "duplicate_of": None,
        "same_as_fp": None,
        "note": "branching crack on a sandy/soiled surface; frame-edge clipped",
    },
]

# THE FROZEN REVIEW RESULT, written 2026-08-24 before any pothole judge existed:
# ZERO of the 7 nominated crops is a pothole. Contact sheets and the four zoomed
# views are in archive/screenshots/pothole-2026-08-24/.
#
# The consequence is structural, not a matter of model quality: the
# pre-registered ship rule asks for ">=5 of 7 real potholes confirmed at zero
# false positives", and a CORRECT pothole judge confirms 0 of these 7. The gate
# cannot be passed by any honest model, so it is graded as written and recorded
# as FAIL -- the reason being the acceptance set, not a training ceiling.
#
# Because that leaves no valid recall measurement at all, RDD_HOLDOUT_MODULUS
# below defines a supplementary one on real labelled potholes. It is reported
# ALONGSIDE the pre-registered result and never in place of it.

# ---------------------------------------------------------------------------
# Supplementary positive axis: held-out RDD2022 D40
# ---------------------------------------------------------------------------
# Three-way split, by a hash of the crop filename: deterministic, needs no state
# file, and cannot drift between the trainer and the evaluator. Defined here, in
# the same commit as the hand labels and before any training run, for the same
# reason they are.
#
#   remainder 0 -> "holdout"    reporting only: recall and false-confirm rate
#   remainder 1 -> "val"        picks the operating threshold T
#   remainder 2-4 -> "train"
#
# The validation split exists because the amended ship rule (2026-08-24, see the
# ledger) requires T to be chosen WITHOUT touching the acceptance crops. Keeping
# selection and reporting on different fifths is what stops T from being fitted
# to the number it is later graded on.
RDD_SPLIT_MODULUS = 5
RDD_HOLDOUT_REMAINDER = 0
RDD_VAL_REMAINDER = 1


def rdd_split(crop_name: str) -> str:
    """ "train" | "val" | "holdout" for one RDD2022 crop filename."""
    import hashlib

    digest = hashlib.sha1(crop_name.encode("utf-8")).hexdigest()
    rem = int(digest[:8], 16) % RDD_SPLIT_MODULUS
    if rem == RDD_HOLDOUT_REMAINDER:
        return "holdout"
    if rem == RDD_VAL_REMAINDER:
        return "val"
    return "train"


def is_rdd_holdout(crop_name: str) -> bool:
    """True when this RDD2022 crop is reserved for reporting."""
    return rdd_split(crop_name) == "holdout"


def resolve_source(source: str) -> Path:
    """Turn a "root:relative" source string into a path.

    Three roots because the acceptance images live in three places: the repo
    (built-in samples, tracked), the main checkout (git-ignored data/raw and
    data/scans), and the shared datasets folder (crack-seg).
    """
    root, rel = source.split(":", 1)
    if root == "repo":
        return project_root / rel
    if root == "main":
        return MAIN_ROOT / rel
    if root == "datasets":
        return DATASETS_ROOT / rel
    raise ValueError(f"unknown source root {root!r}")


def acceptance_source_images(scan_dir: Path | None = None) -> list[Path]:
    """Every image the acceptance set is cut from -- the leakage-check input."""
    scan_dir = scan_dir or DEFAULT_SCAN
    frames = scan_dir / "frames"
    paths = [frames / key[0] for key in ACCEPTANCE_FP]
    paths += [resolve_source(p["source"]) for p in ACCEPTANCE_POS]
    return paths


def confirmed_positives() -> list[dict]:
    """The nominated positives that survive both defects and the hand review.

    Reported ALONGSIDE the literal 7, never instead of it: the pre-registered
    ship rule is graded over all 7 nominated crops exactly as written.
    """
    seen_dupes = set()
    out = []
    for p in ACCEPTANCE_POS:
        if p["verdict"] != "pothole":
            continue
        if p["duplicate_of"] is not None:
            continue
        if p["id"] in seen_dupes:
            continue
        seen_dupes.add(p["id"])
        out.append(p)
    return out


# ---------------------------------------------------------------------------
# Crop dumping, for the hand review that produces the verdicts
# ---------------------------------------------------------------------------
def _context_view(img, bbox, scale=4, pad_frac=1.2):
    """Zoomed view of one detection with its box drawn -- for eyes, not the CNN."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (round(float(v)) for v in bbox)
    bw, bh = x2 - x1, y2 - y1
    px, py = int(bw * pad_frac), int(bh * pad_frac)
    cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
    cx2, cy2 = min(w, x2 + px), min(h, y2 + py)
    view = img[cy1:cy2, cx1:cx2].copy()
    if view.size == 0:
        return None
    cv2.rectangle(view, (x1 - cx1, y1 - cy1), (x2 - cx1, y2 - cy1), (0, 0, 255), 2)
    return cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def _sheet(tiles, cols, cell=340):
    """Contact sheet: one labelled cell per crop, so all of them get viewed."""
    import numpy as np

    rows = (len(tiles) + cols - 1) // cols
    sheet = np.full((rows * (cell + 26), cols * cell, 3), 30, np.uint8)
    for i, (label, tile) in enumerate(tiles):
        r, c = divmod(i, cols)
        y0, x0 = r * (cell + 26), c * cell
        if tile is not None:
            th, tw = tile.shape[:2]
            s = min(cell / tw, cell / th)
            t = cv2.resize(tile, (max(1, int(tw * s)), max(1, int(th * s))))
            sheet[y0 + 26 : y0 + 26 + t.shape[0], x0 : x0 + t.shape[1]] = t
        cv2.putText(
            sheet,
            label,
            (x0 + 4, y0 + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return sheet


def dump_crops(scan_dir: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = scan_dir / "frames"

    fp_tiles, pos_tiles = [], []
    for (fname, x1, y1), (conf, note) in sorted(ACCEPTANCE_FP.items()):
        img = cv2.imread(str(frames / fname))
        if img is None:
            print(f"[dump] MISSING frame {fname}")
            continue
        bbox = _scan_bbox(scan_dir, fname, x1, y1)
        fp_tiles.append(
            (f"{fname[1:6]} c={conf} {note[:22]}", _context_view(img, bbox))
        )
        crop = crop_for_judge(img, bbox)
        if crop is not None:
            cv2.imwrite(
                str(out_dir / f"fp_{fname.replace('.jpg', '')}_{x1}_{y1}.png"), crop
            )

    for p in ACCEPTANCE_POS:
        src = resolve_source(p["source"])
        img = cv2.imread(str(src))
        if img is None:
            print(f"[dump] MISSING {src}")
            continue
        pos_tiles.append(
            (f"{p['id']} c={p['det_conf']}", _context_view(img, p["bbox"]))
        )
        crop = crop_for_judge(img, p["bbox"])
        if crop is not None:
            cv2.imwrite(str(out_dir / f"pos_{p['id']}.png"), crop)

    cv2.imwrite(str(out_dir / "SHEET_negatives_18.png"), _sheet(fp_tiles, 5))
    cv2.imwrite(str(out_dir / "SHEET_positives_7.png"), _sheet(pos_tiles, 4))
    print(
        f"[dump] {len(fp_tiles)} negative tiles, {len(pos_tiles)} positive tiles -> {out_dir}"
    )


def _scan_bbox(scan_dir: Path, fname: str, x1: int, y1: int):
    """Full-precision bbox for a keyed detection, read from the scan."""
    for line in (scan_dir / "detections.jsonl").open(encoding="utf-8"):
        fr = json.loads(line)
        if fr["file"] != fname:
            continue
        for det in fr["detections"]:
            b = det["bbox"]
            if round(float(b[0])) == x1 and round(float(b[1])) == y1:
                return b
    raise KeyError(f"{fname} {x1},{y1} not found in the scan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", type=Path, default=DEFAULT_SCAN)
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(r"C:\Garage\civil-drone\archive\screenshots\pothole-2026-08-24"),
    )
    ap.add_argument("--dump-crops", action="store_true")
    args = ap.parse_args()

    print(f"acceptance negatives (demo-scan FPs): {len(ACCEPTANCE_FP)}")
    print(f"acceptance positives (nominated):     {len(ACCEPTANCE_POS)}")
    print(
        f"  of which duplicates: {sum(1 for p in ACCEPTANCE_POS if p['duplicate_of'])}"
    )
    print(
        f"  of which also in ACCEPTANCE_FP: {sum(1 for p in ACCEPTANCE_POS if p['same_as_fp'])}"
    )
    print(f"  hand-confirmed potholes: {len(confirmed_positives())}")
    if args.dump_crops:
        dump_crops(args.scan, args.out)


if __name__ == "__main__":
    main()
