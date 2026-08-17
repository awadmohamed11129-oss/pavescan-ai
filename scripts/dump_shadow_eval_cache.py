"""One-time cache: run the V3 ensemble over the shadow-filter calibration sets
and store every detection (image path, bbox, class, conf) as JSON so signal
iterations can re-score in seconds without re-running inference.

Usage:
  python scripts/dump_shadow_eval_cache.py --out CACHE.json \
      --images DIR [DIR ...]
"""

import argparse
import json
import sys
from pathlib import Path

import cv2

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.detection.model import load_ensemble_models, run_ensemble_inference

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    paths = []
    for d in args.images:
        d = Path(d)
        paths.extend(sorted(p for p in d.iterdir() if p.suffix.lower() in IMAGE_EXTS))
    if args.limit:
        paths = paths[: args.limit]

    models, _ = load_ensemble_models("v3")
    records = []
    for i, p in enumerate(paths):
        image = cv2.imread(str(p))
        if image is None:
            continue
        res = run_ensemble_inference(
            models, image, confidence=0.15, imgsz=1280, flag_shadows=False
        )
        for d in res["detections"]:
            records.append(
                {
                    "image": str(p),
                    "class": d["class_name"],
                    "conf": round(float(d["confidence"]), 4),
                    "bbox": [round(float(v), 1) for v in d["bbox"]],
                }
            )
        if (i + 1) % 20 == 0:
            print(f"...{i + 1}/{len(paths)} images, {len(records)} dets", flush=True)

    args.out.write_text(json.dumps({"detections": records}, indent=0))
    print(f"DONE {len(paths)} images, {len(records)} detections -> {args.out}")


if __name__ == "__main__":
    main()
