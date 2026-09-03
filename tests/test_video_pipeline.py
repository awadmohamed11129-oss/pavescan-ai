"""Tests for src/video/pipeline.py (run_scan) and the detect|run CLI wiring.

Model calls are monkeypatched — real-model coverage lives in
test_video_detect_real.py and the manual 7-clip gate run.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import video_scan

from src.video import pipeline, scan_store

BASE_LAT = 43.8058
BASE_LON = -79.2182


def _make_scan(tmp_path, n_frames=4):
    """Scan dir with real tiny JPEGs + a manifest in the ingest schema (2 clips)."""
    scan_dir = tmp_path / "scan_20260815-072223_test"
    frames_dir = scan_dir / "frames"
    frames_dir.mkdir(parents=True)
    frames = []
    for i in range(n_frames):
        name = f"f{i:05d}.jpg"
        cv2.imwrite(str(frames_dir / name), np.full((8, 8, 3), 128, np.uint8))
        frames.append(
            {
                "file": name,
                "clip": 0 if i < n_frames / 2 else 1,
                "media_t": 0.6 + i,
                "lat": BASE_LAT + i * 1e-4,  # ~11 m apart -> no cross-frame merging
                "lon": BASE_LON,
                "speed_kmh": 30.0,
                "cum_dist_m": 5.0 * (i + 1),
                "lon_source": "osd",
            }
        )
    scan_store.write_manifest(
        scan_dir,
        {
            "scan_id": scan_dir.name,
            "created_at": "2026-08-18 12:00:00",
            "settings": {
                "frame_spacing_m": 5.0,
                "jpeg_quality": 85,
                "gps_source": "ligo+osd",
                "model_version": "auto",
            },
            "clips": [
                {
                    "name": "CH1-20260815-072223.TS",
                    "order": 0,
                    "n_gps_records": 60,
                    "contiguous_with_prev": False,
                },
                {
                    "name": "CH1-20260815-072323.TS",
                    "order": 1,
                    "n_gps_records": 60,
                    "contiguous_with_prev": True,
                },
            ],
            "frames": frames,
        },
    )
    return scan_dir


def _fake_result(n_dets):
    dets = [
        {
            "class_name": "D40",
            "confidence": np.float32(0.5 + 0.1 * k),
            "confidence_calibrated": np.float32(0.4),
            "bbox": [np.float64(1.23456789), 2.0, 33.0, 44.0],
            "mask": np.ones((4, 4), np.uint8),
            "area_pixels": np.int64(16),
            "severity": "medium",
            "safety_priority": "urgent",
            # `_json_safe` recurses into nested dicts, and this fixture is what
            # proves it. It used to ride on the per-detection
            # `deterioration_risk` dict, which B-Phase 7 deleted as an unsourced
            # forecast; the recursion still needs covering, so the nesting is
            # now explicit rather than borrowed from a field that happened to
            # exist.
            "nested": {"label": "low", "score": np.float32(0.125)},
        }
        for k in range(n_dets)
    ]
    return {
        "annotated_image": np.zeros((8, 8, 3), np.uint8),
        "annotated_clusters": np.zeros((8, 8, 3), np.uint8),
        "detections": dets,
        "clusters": [],
        "per_model_counts": {"fake": n_dets},
        "inference_time_ms": 111.1,
        "road_gating": {
            "applied": True,
            "coverage": 0.5678923,
            "kept": n_dets,
            "removed": [{"class_name": "D00", "mask": np.ones((2, 2))}],
        },
    }


@pytest.fixture()
def patched(monkeypatch):
    """Patch model + hood seams; returns the record of inference/hood calls."""
    state = {"infer": [], "hood_calls": 0, "dets_for": (lambda file: 1)}

    def fake_infer(models, image, **kw):
        file = state["current_file"][0]
        state["infer"].append({"file": file, **kw})
        return _fake_result(state["dets_for"](file))

    def fake_hood(frames):
        state["hood_calls"] += 1
        # clip 0 gets a mask, clip 1 fails open
        return np.full((8, 8), 255, np.uint8) if state["hood_calls"] == 1 else None

    monkeypatch.setattr(
        pipeline,
        "load_ensemble_models",
        lambda version="auto": ({"fake": object()}, {"fake": "p"}),
    )
    monkeypatch.setattr(pipeline, "run_ensemble_inference", fake_infer)
    monkeypatch.setattr(
        pipeline,
        "sample_clip_frames",
        lambda path, n_frames=25: [np.zeros((8, 8, 3), np.uint8)] * 6,
    )
    monkeypatch.setattr(pipeline, "estimate_hood_mask", fake_hood)
    # pipeline must expose the current frame file to fake_infer via call order;
    # we track it by wrapping cv2.imread inside run_scan's loop is overkill —
    # instead the pipeline processes manifest order, so we replay it here.
    state["current_file"] = ["?"]
    real_imread = cv2.imread

    def tracking_imread(path, *a, **kw):
        state["current_file"][0] = Path(path).name
        return real_imread(path, *a, **kw)

    monkeypatch.setattr(pipeline.cv2, "imread", tracking_imread)
    return state


def _records(scan_dir):
    lines = (scan_dir / "detections.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(ln) for ln in lines if ln.strip()]


def test_run_scan_end_to_end(tmp_path, patched):
    scan_dir = _make_scan(tmp_path)
    results = pipeline.run_scan(scan_dir)

    recs = _records(scan_dir)
    assert [r["file"] for r in recs] == [f"f{i:05d}.jpg" for i in range(4)]
    rec = recs[0]
    assert rec["lat"] == BASE_LAT and rec["lon"] == BASE_LON
    assert rec["road_gating"] == {
        "applied": True,
        "coverage": 0.5679,
        "kept": 1,
        "removed_count": 1,
    }
    assert rec["inference_time_ms"] == 111.1

    res_path = scan_dir / "results.json"
    assert res_path.exists()
    on_disk = json.loads(res_path.read_text(encoding="utf-8"))
    assert on_disk["schema_version"] == 1
    s = on_disk["settings"]
    assert (s["confidence"], s["imgsz"], s["model_version"], s["merge_radius_m"]) == (
        0.15,
        1280,
        "auto",
        2.5,
    )
    assert len(on_disk["frames"]) == 4
    raw = sum(len(f["detections"]) for f in on_disk["frames"])
    assert 0 < len(on_disk["defects"]) <= raw
    assert results["defects"] == on_disk["defects"]

    assert scan_store.read_progress(scan_dir)["status"] == "done"

    # hood: once per clip; mask saved only for the clip that produced one
    assert patched["hood_calls"] == 2
    assert (scan_dir / "masks" / "clip00_hood.png").exists()
    assert not (scan_dir / "masks" / "clip01_hood.png").exists()
    hoods = [c["hood_mask"] is not None for c in patched["infer"]]
    assert hoods == [True, True, False, False]
    # inference params mirror the app defaults
    kw = patched["infer"][0]
    assert (
        kw["confidence"],
        kw["imgsz"],
        kw["fusion_method"],
        kw["road_gating"],
        kw["flag_shadows"],
    ) == (0.15, 1280, "iou_dedup", True, True)


def test_serialization_strips_numpy_and_rounds(tmp_path, patched):
    scan_dir = _make_scan(tmp_path, n_frames=1)
    pipeline.run_scan(scan_dir)
    det = _records(scan_dir)[0]["detections"][0]
    assert "mask" not in det
    assert det["bbox"][0] == 1.2346
    assert det["confidence"] == 0.5
    assert isinstance(det["area_pixels"], int)
    assert det["nested"]["score"] == 0.125, "nested numpy scalars are not coerced"


def test_annotated_saved_only_for_frames_with_detections(tmp_path, patched):
    scan_dir = _make_scan(tmp_path)
    patched["dets_for"] = lambda file: 1 if file in ("f00000.jpg", "f00002.jpg") else 0
    pipeline.run_scan(scan_dir)
    annotated = sorted(p.name for p in (scan_dir / "annotated").iterdir())
    assert annotated == ["f00000.jpg", "f00002.jpg"]


def test_resume_skips_done_frames(tmp_path, patched):
    scan_dir = _make_scan(tmp_path)
    boom = {"armed": True}
    orig_dets_for = patched["dets_for"]

    def exploding(file):
        if boom["armed"] and file == "f00002.jpg":
            raise RuntimeError("gpu fell over")
        return orig_dets_for(file)

    patched["dets_for"] = exploding
    with pytest.raises(RuntimeError):
        pipeline.run_scan(scan_dir)
    progress = scan_store.read_progress(scan_dir)
    assert progress["status"] == "error"
    assert "gpu fell over" in progress["error"]
    assert len(_records(scan_dir)) == 2

    boom["armed"] = False
    patched["infer"].clear()
    pipeline.run_scan(scan_dir)
    assert [c["file"] for c in patched["infer"]] == ["f00002.jpg", "f00003.jpg"]
    on_disk = json.loads((scan_dir / "results.json").read_text(encoding="utf-8"))
    assert [f["file"] for f in on_disk["frames"]] == [f"f{i:05d}.jpg" for i in range(4)]
    assert scan_store.read_progress(scan_dir)["status"] == "done"


def test_garbage_jsonl_tail_is_repaired_and_frame_redone(tmp_path, patched):
    scan_dir = _make_scan(tmp_path)
    good = {
        "file": "f00000.jpg",
        "lat": BASE_LAT,
        "lon": BASE_LON,
        "detections": [],
        "road_gating": None,
        "inference_time_ms": 1.0,
    }
    (scan_dir / "detections.jsonl").write_text(
        json.dumps(good) + "\n" + '{"file": "f00001', encoding="utf-8"
    )
    pipeline.run_scan(scan_dir)
    assert [c["file"] for c in patched["infer"]] == [
        "f00001.jpg",
        "f00002.jpg",
        "f00003.jpg",
    ]
    recs = _records(scan_dir)  # every line must parse now
    assert [r["file"] for r in recs] == [f"f{i:05d}.jpg" for i in range(4)]


def test_cli_resolve_detect_and_run(tmp_path, monkeypatch):
    scan_dir = _make_scan(tmp_path)

    # raw path and id-under-scans-root both resolve
    assert video_scan._resolve_scan(str(scan_dir)) == scan_dir
    assert video_scan._resolve_scan(scan_dir.name, scans_root=tmp_path) == scan_dir
    with pytest.raises(SystemExit):
        video_scan._resolve_scan("scan_nope", scans_root=tmp_path)

    calls = []
    monkeypatch.setattr(
        pipeline,
        "run_scan",
        lambda sd, merge_radius_m=2.5: calls.append((Path(sd), merge_radius_m)),
    )
    video_scan.main(["detect", str(scan_dir), "--merge-radius", "3.5"])
    assert calls == [(scan_dir, 3.5)]

    calls.clear()
    ingest_calls = []

    ingested_dir = scan_dir

    def fake_ingest(clips, spacing_m=5.0, scans_root=None, scan_dir=None):
        ingest_calls.append((list(clips), spacing_m))
        return ingested_dir

    monkeypatch.setattr(video_scan, "ingest", fake_ingest)
    video_scan.main(["run", "a.TS", "b.TS", "--spacing", "4"])
    assert ingest_calls == [(["a.TS", "b.TS"], 4.0)]
    assert calls == [(scan_dir, 2.5)]
