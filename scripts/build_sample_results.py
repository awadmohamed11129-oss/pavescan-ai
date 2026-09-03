"""Pre-run the detector on the four bundled sample photos.

Why this exists: "Try it yourself" used to mean a cold visitor pressed a chip
and then watched a CPU-only YOLO ensemble for the better part of a minute. The
round-8 council was unanimous that a spinner is a worse first impression than
the dashboard being replaced -- so the samples ship already detected, the page
reveals the result instantly, and live inference is reserved for a photo the
visitor actually brought.

Writes, per sample, into ``data/demo/samples/detected/``:

  <stem>.jpg   the annotated render, downscaled -- this is committed, so it is
               sized to the repository budget rather than to the source photo
  <stem>.json  the detections, plus the settings they were produced with

Run from the repository root:

    uv run python scripts/build_sample_results.py

Re-run it whenever the weights or the Balanced preset change; the JSON records
which model versions produced the boxes so a stale render is visible rather
than silent.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.demo.samples import SAMPLES_DIR, list_samples
from src.detection.model import (
    classify_all_detections,
    load_ensemble_models,
    run_ensemble_inference,
)
from src.detection.presets import DEFAULT_PRESET, DETECTION_PRESETS

OUT_DIR = SAMPLES_DIR / "detected"

# The render is committed, so it is sized for git rather than for the source
# photo. The cap is on the LONGEST side, not the width: 01_street_pothole is a
# 1200x1600 portrait phone photo, so a width cap left it untouched at 729 KB --
# most of what the whole redesign is allowed to add to the repository.
_RENDER_LONG_EDGE_PX = 1200
_RENDER_QUALITY = 78


def _downscale(image):
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= _RENDER_LONG_EDGE_PX:
        return image
    scale = _RENDER_LONG_EDGE_PX / longest
    return cv2.resize(
        image,
        (max(1, int(width * scale)), max(1, int(height * scale))),
        interpolation=cv2.INTER_AREA,
    )


def main() -> int:
    samples = list_samples()
    if not samples:
        print("no samples bundled — nothing to do", file=sys.stderr)
        return 1

    values = DETECTION_PRESETS[DEFAULT_PRESET]["values"]
    # load_ensemble_models returns (models, paths); run_ensemble_inference
    # wants both -- model_paths is what records which weight file produced
    # each box.
    models, model_paths = load_ensemble_models(values["ensemble_version"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for entry in samples:
        path = Path(entry["path"])
        image = cv2.imread(str(path))
        if image is None:
            print(f"unreadable: {path}", file=sys.stderr)
            return 1

        result = run_ensemble_inference(
            models,
            image,
            confidence=values["confidence"],
            imgsz=values["imgsz"],
            augment=values["use_tta"],
            use_sahi=values["use_sahi"],
            sahi_slice_size=values["sahi_slice_size"],
            model_paths=model_paths,
            road_gating=True,
            flag_shadows=values["flag_shadows"],
            flag_manholes=values["flag_manholes"],
            flag_potholes=values["flag_potholes"],
        )
        detections = classify_all_detections(result["detections"], image.shape)
        # The polygon mask is a numpy array and is not JSON. The video
        # pipeline drops it the same way -- every detection in the bundled
        # scan's results.json carries "mask": null -- because the shape has
        # already been burned into the annotated render, and the severity
        # scores derived from it are stored as plain numbers.
        for detection in detections:
            detection["mask"] = None

        stem = path.stem
        render = _downscale(result["annotated_image"])
        cv2.imwrite(
            str(OUT_DIR / f"{stem}.jpg"),
            render,
            [cv2.IMWRITE_JPEG_QUALITY, _RENDER_QUALITY],
        )
        (OUT_DIR / f"{stem}.json").write_text(
            json.dumps(
                {
                    "sample": path.name,
                    "preset": DEFAULT_PRESET,
                    "settings": values,
                    # The pixel space the boxes below are measured in: the
                    # source photo, NOT the downscaled render sitting beside
                    # this file. The two differ by more than 2x on the dashcam
                    # samples (2560x1440 against 1200x675), so a consumer that
                    # draws these boxes on the render without scaling puts them
                    # off the edge. That is exactly the bug the round-10 merge
                    # found in the demo scan, where it was not latent: the
                    # four-stage strip drew zero boxes on all twenty frames.
                    # Same key, same meaning, same fix -- see
                    # src.detection.taxonomy.scale_detections.
                    "detection_frame_size": [
                        int(image.shape[1]),
                        int(image.shape[0]),
                    ],
                    "n_detections": len(detections),
                    "detections": detections,
                },
                indent=1,
                default=float,
            ),
            encoding="utf-8",
        )
        size_kb = (OUT_DIR / f"{stem}.jpg").stat().st_size / 1024
        print(f"{path.name}: {len(detections)} detections, render {size_kb:.0f} KB")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
