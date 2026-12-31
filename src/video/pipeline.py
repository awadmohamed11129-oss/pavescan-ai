"""Headless detection over an ingested scan.

Reads manifest.json, runs the ensemble per frame (road gating + per-clip hood
mask), appends one JSON line per frame to detections.jsonl (crash-resumable:
done frames are skipped on rerun, a torn tail line is repaired), then dedups
sightings into unique defects and writes results.json.
"""

from __future__ import annotations

import json
import os
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

from src.detection.hood_calibration import estimate_hood_mask, sample_clip_frames
from src.detection.model import load_ensemble_models, run_ensemble_inference
from src.video import scan_store
from src.video.dedup import DEFAULT_MERGE_RADIUS_M, dedup_detections

SCHEMA_VERSION = 1
# Inference params mirror the app's shipped defaults (app/pages/2_Detection.py).
CONFIDENCE = 0.15
IMGSZ = 1280
JPEG_QUALITY = 85


# The close-up crack model sometimes boxes a whole lane or a painted edge as one
# "crack". On the demo drive all 25 of these above 4.3% of the frame were junk,
# about 20 of them the same bus-lane edge counted again and again. Only this
# model's generic class is cut: big boxes from the dashcam-trained model did
# hold real cracks. Video scans only; in a close-up photo a crack fills the frame.
MAX_GENERIC_CRACK_FRAC = 0.043


def drop_frame_sized_cracks(records: list[dict], frame_area: float) -> list[dict]:
    """Copy of records without generic "crack" boxes too big to be one crack."""

    def keep(det: dict) -> bool:
        x1, y1, x2, y2 = det["bbox"]
        too_big = (x2 - x1) * (y2 - y1) > MAX_GENERIC_CRACK_FRAC * frame_area
        return not (det["class_name"] == "crack" and too_big)

    return [
        {**r, "detections": [d for d in r["detections"] if keep(d)]} for r in records
    ]


def _json_safe(obj):
    """Recursively make an inference output JSON-serializable.

    Drops ndarray values (the per-detection mask — area_pixels already
    summarizes it), converts numpy scalars, rounds floats to 4 decimals.
    """
    if isinstance(obj, dict):
        return {
            k: _json_safe(v) for k, v in obj.items() if not isinstance(v, np.ndarray)
        }
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return round(float(obj), 4)
    return obj


def _road_summary(info: dict | None) -> dict | None:
    """Serializable summary of run_ensemble_inference's road_gating info
    (its "removed" list holds full detection dicts with masks)."""
    if not info:
        return None
    return {
        "applied": bool(info.get("applied", False)),
        "coverage": round(float(info.get("coverage", 0.0)), 4),
        "kept": int(info.get("kept", 0)),
        "removed_count": len(info.get("removed", [])),
    }


def _read_jsonl_repair(path: Path) -> list[dict]:
    """Parse detections.jsonl; a torn tail (kill mid-write) is dropped and the
    file rewritten so the next append never lands on a garbage line."""
    if not path.exists():
        return []
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    records = []
    for ln in lines:
        try:
            records.append(json.loads(ln))
        except json.JSONDecodeError:
            break
    if len(records) < len(lines):
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
        os.replace(tmp, path)
    return records


def _hood_masks(scan_dir: Path, manifest: dict) -> dict[int, np.ndarray | None]:
    """Per-clip hood mask (auto-calibrated from the clip itself), saved to
    masks/ for visual debug. None = fail-open, same as the app."""
    masks_dir = scan_dir / "masks"
    masks_dir.mkdir(exist_ok=True)
    masks: dict[int, np.ndarray | None] = {}
    for clip in manifest["clips"]:
        i = clip["order"]
        frames = sample_clip_frames(str(scan_dir / "clips" / clip["name"]))
        mask = estimate_hood_mask(frames) if frames else None
        masks[i] = mask
        if mask is not None:
            cv2.imwrite(str(masks_dir / f"clip{i:02d}_hood.png"), mask)
        print(
            f"hood mask clip{i:02d}: {'ok' if mask is not None else 'none (fail-open)'}"
        )
    return masks


def run_scan(
    scan_dir: Path | str, merge_radius_m: float = DEFAULT_MERGE_RADIUS_M
) -> dict:
    """Detect + dedup an ingested scan. Resumable: rerun after a crash and it
    continues from the first unprocessed frame."""
    scan_dir = Path(scan_dir)
    manifest = scan_store.read_manifest(scan_dir)
    if manifest is None:
        raise FileNotFoundError(f"no manifest.json in {scan_dir}")
    frames = manifest["frames"]
    total = len(frames)
    records: list[dict] = []
    try:
        records = _read_jsonl_repair(scan_dir / "detections.jsonl")
        done = {r["file"] for r in records}
        scan_store.write_progress(
            scan_dir, "detecting", len(records), total, "loading models"
        )
        masks = _hood_masks(scan_dir, manifest)
        models, model_paths = load_ensemble_models(
            version=manifest["settings"].get("model_version", "auto")
        )
        annotated_dir = scan_dir / "annotated"
        annotated_dir.mkdir(exist_ok=True)
        frames_dir = scan_dir / "frames"
        t0 = time.time()
        n_new = 0
        with open(
            scan_dir / "detections.jsonl", "a", encoding="utf-8", buffering=1
        ) as out:
            for entry in frames:
                if entry["file"] in done:
                    continue
                image = cv2.imread(str(frames_dir / entry["file"]))
                if image is None:
                    raise RuntimeError(f"unreadable frame: {entry['file']}")
                result = run_ensemble_inference(
                    models,
                    image,
                    confidence=CONFIDENCE,
                    imgsz=IMGSZ,
                    model_paths=model_paths,
                    fusion_method="iou_dedup",
                    road_gating=True,
                    hood_mask=masks.get(entry["clip"]),
                    flag_shadows=True,
                )
                # annotated first, JSONL second: a record's presence implies
                # its annotated file exists
                if result["detections"]:
                    cv2.imwrite(
                        str(annotated_dir / entry["file"]),
                        result["annotated_image"],
                        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
                    )
                record = {
                    "file": entry["file"],
                    "lat": entry["lat"],
                    "lon": entry["lon"],
                    "detections": [_json_safe(d) for d in result["detections"]],
                    "road_gating": _road_summary(result.get("road_gating")),
                    "inference_time_ms": round(float(result["inference_time_ms"]), 1),
                }
                out.write(json.dumps(record) + "\n")
                records.append(record)
                n_new += 1
                scan_store.write_progress(
                    scan_dir, "detecting", len(records), total, entry["file"]
                )
                print(
                    f"[{len(records)}/{total}] {entry['file']}: "
                    f"{len(record['detections'])} dets, "
                    f"{record['inference_time_ms']:.0f} ms"
                )

        by_file = {r["file"]: r for r in records}
        ordered = [by_file[f["file"]] for f in frames if f["file"] in by_file]
        if ordered:
            h, w = cv2.imread(str(frames_dir / ordered[0]["file"])).shape[:2]
            ordered = drop_frame_sized_cracks(ordered, w * h)
        defects = dedup_detections(ordered, merge_radius_m=merge_radius_m)
        results = {
            "schema_version": SCHEMA_VERSION,
            "settings": {
                **manifest["settings"],
                "confidence": CONFIDENCE,
                "imgsz": IMGSZ,
                "merge_radius_m": merge_radius_m,
            },
            "frames": ordered,
            "defects": defects,
        }
        scan_store.write_json_atomic(scan_dir / "results.json", results)
        scan_store.write_progress(
            scan_dir, "done", len(ordered), total, f"{len(defects)} defects"
        )
        elapsed = time.time() - t0
        raw = sum(len(r["detections"]) for r in ordered)
        print(
            f"{scan_dir.name}: {n_new} frames processed in {elapsed / 60:.1f} min"
            + (f" ({elapsed / n_new:.2f} s/frame)" if n_new else "")
            + f", {raw} raw detections -> {len(defects)} defects"
        )
        return results
    except BaseException:
        scan_store.write_progress(
            scan_dir, "error", len(records), total, error=traceback.format_exc()
        )
        raise
