"""Cut one crop per detection and record a `detector` row for each.

This is step one of the label pipeline: turn a scan's detections into things a
person or a model can actually look at, with an id that survives the crops
being deleted and re-cut.

Three rules, all of them learned the hard way:

* **Native pixels, never invented ones.** A crop is a window onto the frame at
  the frame's own resolution. It is only ever the same size or smaller than the
  region it came from. An upscaled crop looks like evidence and is not.
* **The bbox's pixel space is not assumed.** Round 10 shipped a page that drew
  nothing because a 2560 px box was read against a 1200 px frame. The space is
  read from the results file's `detection_frame_size` when it is recorded, and
  the crop is cut after `scale_detections` puts the box in the image's space.
* **A window has a floor.** Most detections here are 60-100 px across on a
  2560 px frame, and ±20 % of that is a postage stamp with no road in it --
  nobody can tell a cover from a patch through a 90 px hole. The window widens
  to at least `--min-window` px, which adds real surrounding pixels rather than
  enlarging the ones it has.

Crops are NOT committed. They are frames the repository does not publish, and
`data/labels/crops/` is git-ignored: the row is the label, the crop is a view,
and anyone with the scan can re-cut byte-identical crops from the ids.

Usage
-----
    python scripts/labeler/cut_crops.py \\
        --results data/demo/demo_scan/results.json \\
        --frames  data/scans/scan_20260815-072223_404a/frames \\
        --scan-id scan_20260815-072223_404a
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.detection.taxonomy import scale_detections
from src.labels import (
    LABELS_DIR,
    OWN_FOOTAGE,
    LabelError,
    append_many,
    label_id,
)

DEFAULT_CROPS_DIR = LABELS_DIR / "crops"
DEFAULT_CONTEXT = 0.2
DEFAULT_MIN_WINDOW = 128
JPEG_QUALITY = 92

# What the ensemble's class name means in the store's vocabulary. The detector
# has no word for "cover" -- it flags one with `manhole_suspect` while still
# calling the thing a crack or a pothole -- so that flag is read first.
_CLASS_MAP = {
    "Pothole": "pothole",
    "D40": "pothole",
    "Alligator_Crack": "crack",
    "Longitudinal_Crack": "crack",
    "Transverse_Crack": "crack",
    "crack": "crack",
    "D00": "crack",
    "D10": "crack",
    "D20": "crack",
}


def detector_class(detection: dict) -> str:
    """The class the ensemble effectively emitted, in the store's vocabulary.

    A `manhole_suspect` is the detector saying "cover" in the only way it can.
    A `shadow_suspect` is NOT: the detector still asserts damage there and only
    marks the suspicion, so the row keeps the damage class and the suspicion
    goes in `notes`. That disagreement is exactly what the review sheet is for.
    """
    if detection.get("manhole_suspect"):
        return "cover"
    return _CLASS_MAP.get(str(detection.get("class_name", "")), "other")


def crop_window(
    bbox, width: int, height: int, *, context: float, min_window: int
) -> tuple[int, int, int, int]:
    """The rectangle to cut: box + context, floored, clamped inside the frame."""
    x1, y1, x2, y2 = (float(v) for v in bbox)
    pad_x = (x2 - x1) * context
    pad_y = (y2 - y1) * context
    left, top = x1 - pad_x, y1 - pad_y
    right, bottom = x2 + pad_x, y2 + pad_y

    # Widen, about the box's centre, until the window carries enough road to
    # judge -- or until it is the whole frame, whichever comes first.
    centre_x, centre_y = (x1 + x2) / 2, (y1 + y2) / 2
    want_w = min(max(right - left, float(min_window)), float(width))
    want_h = min(max(bottom - top, float(min_window)), float(height))
    left, top = centre_x - want_w / 2, centre_y - want_h / 2
    left = min(max(left, 0.0), width - want_w)
    top = min(max(top, 0.0), height - want_h)
    return int(left), int(top), int(left + want_w), int(top + want_h)


def cut(
    image,
    bbox,
    *,
    context: float = DEFAULT_CONTEXT,
    min_window: int = DEFAULT_MIN_WINDOW,
):
    """The crop itself, or None when the box is degenerate."""
    height, width = image.shape[:2]
    left, top, right, bottom = crop_window(
        bbox, width, height, context=context, min_window=min_window
    )
    if right - left < 8 or bottom - top < 8:
        return None
    crop = image[top:bottom, left:right]
    return crop if crop.size else None


def _detections_of(payload: dict) -> list[tuple[str, list[dict]]]:
    """`[(frame file, detections)]` for either results shape.

    A scan's results.json carries deduped `defects`, each naming the frame it
    was photographed on; a bundled sample carries `detections` against its own
    single image. The deduped list is the right one for a scan: 385 defects,
    not the ~1,000 raw sightings of them.
    """
    if payload.get("defects"):
        by_frame: dict[str, list[dict]] = {}
        for defect in payload["defects"]:
            by_frame.setdefault(str(defect.get("best_frame") or ""), []).append(defect)
        return [(frame, dets) for frame, dets in by_frame.items() if frame]
    if payload.get("sample"):
        return [(str(payload["sample"]), list(payload.get("detections") or []))]
    raise SystemExit("results file has neither 'defects' nor 'sample'")


def cut_scan(
    results_path: Path,
    frames_dir: Path,
    scan_id: str,
    *,
    crops_dir: Path = DEFAULT_CROPS_DIR,
    licence: str = OWN_FOOTAGE,
    context: float = DEFAULT_CONTEXT,
    min_window: int = DEFAULT_MIN_WINDOW,
    store: Path | None = None,
    dry_run: bool = False,
) -> dict:
    """Cut every detection in `results_path` and return what happened."""
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    recorded_space = payload.get("detection_frame_size")
    recorded_space = tuple(recorded_space) if recorded_space else None

    out_dir = crops_dir / scan_id
    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    missing: list[str] = []
    upscaled = 0

    for frame, detections in sorted(_detections_of(payload)):
        image_path = frames_dir / frame
        if not image_path.exists():
            missing.append(frame)
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            missing.append(frame)
            continue
        height, width = image.shape[:2]
        scaled = scale_detections(detections, recorded_space, (width, height))

        for index, (raw, det) in enumerate(zip(detections, scaled, strict=True)):
            crop = cut(image, det["bbox"], context=context, min_window=min_window)
            if crop is None:
                continue
            identifier = label_id(scan_id, frame, index)
            relative = f"crops/{scan_id}/{identifier}.jpg"
            if not dry_run:
                cv2.imwrite(
                    str(out_dir / f"{identifier}.jpg"),
                    crop,
                    [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
                )
            # `cut` slices; it never resizes, so a crop cannot be larger than
            # the frame it came from. Counted anyway, because the day someone
            # adds a resize here is the day that stops being true silently.
            if crop.shape[0] > height or crop.shape[1] > width:
                upscaled += 1

            notes = []
            if raw.get("shadow_suspect"):
                notes.append("detector flagged possible shadow")
            if raw.get("manhole_suspect"):
                notes.append("detector flagged possible cover")

            rows.append(
                {
                    "id": identifier,
                    "image": relative,
                    "scan_id": scan_id,
                    "frame": frame,
                    "bbox": [round(float(v), 4) for v in det["bbox"]],
                    "frame_size": [width, height],
                    "class": detector_class(raw),
                    "source": "detector",
                    "licence": licence,
                    "detector_class": str(raw.get("class_name", "")),
                    "detector_confidence": round(float(raw.get("confidence", 0.0)), 4),
                    "notes": "; ".join(notes) or None,
                }
            )

    written = 0
    if not dry_run:
        try:
            written = append_many(rows, store=store)
        except LabelError as exc:
            raise SystemExit(f"store refused a row: {exc}") from exc

    return {
        "n_detections": len(rows),
        "n_rows_appended": written,
        "n_frames_missing": len(missing),
        "missing": missing[:5],
        "n_upscaled": upscaled,
        "bbox_space": list(recorded_space) if recorded_space else "the frame's own",
        "crops_dir": str(out_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument("--scan-id", required=True)
    parser.add_argument("--crops-dir", type=Path, default=DEFAULT_CROPS_DIR)
    parser.add_argument("--licence", default=OWN_FOOTAGE)
    parser.add_argument("--context", type=float, default=DEFAULT_CONTEXT)
    parser.add_argument("--min-window", type=int, default=DEFAULT_MIN_WINDOW)
    parser.add_argument("--store", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    summary = cut_scan(
        args.results,
        args.frames,
        args.scan_id,
        crops_dir=args.crops_dir,
        licence=args.licence,
        context=args.context,
        min_window=args.min_window,
        store=args.store,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
