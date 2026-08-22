"""Tests for src/demo/samples.py and the assets scripts/build_demo_assets.py ships.

These guard the two no-setup entry points: the bundled sample photos and the
precomputed demo scan. Most of the risk is asset drift — a manifest naming a
file that isn't there, a truncated JPEG, or the asset builder's top-N ordering
falling out of step with the defect viewer's.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.demo.samples import (
    DEMO_SCAN_DIR,
    SAMPLES_DIR,
    STALE_KEYS,
    demo_scan_available,
    list_samples,
    load_demo_scan,
    load_sample_as_upload,
    reset_for_new_images,
)

# Same ordering the Scans defect viewer uses (app/pages/5_Scans.py:226-231).
PRIORITY_ORDER = {"critical": 0, "urgent": 1, "monitor": 2, "routine": 3}
SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}


def _results() -> dict:
    return json.loads((DEMO_SCAN_DIR / "results.json").read_text(encoding="utf-8"))


def test_manifest_names_files_that_exist():
    manifest = json.loads((SAMPLES_DIR / "manifest.json").read_text(encoding="utf-8"))
    entries = manifest["samples"]
    assert entries, "manifest lists no samples"
    for entry in entries:
        assert (SAMPLES_DIR / entry["file"]).exists(), entry["file"]
        assert entry["label"] and entry["hint"]

    listed = list_samples()
    assert len(listed) == len(entries)
    assert all(s["path"].is_absolute() for s in listed)


def test_sample_upload_is_re_readable():
    # 2_Detection.py reads every file twice per run: hood calibration at :341,
    # then the detection loop at :428. A one-shot stream would silently detect
    # nothing on the second pass.
    for sample in list_samples():
        upload = load_sample_as_upload(sample["path"])
        assert upload.name == sample["path"].name
        first = upload.read()
        upload.seek(0)
        second = upload.read()
        assert first, f"{sample['file']} read empty"
        assert first == second, f"{sample['file']} differs on re-read"


def test_sample_bytes_decode_to_an_image():
    for sample in list_samples():
        upload = load_sample_as_upload(sample["path"])
        buf = np.frombuffer(upload.read(), dtype=np.uint8)
        upload.seek(0)
        image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        assert image is not None, f"{sample['file']} did not decode"
        assert image.shape[0] > 400 and image.shape[1] > 400


def test_reset_clears_every_stale_key():
    for key in STALE_KEYS:
        st.session_state[key] = "stale"
    st.session_state["priority_overrides"] = {"x::1": "critical"}

    reset_for_new_images()

    for key in STALE_KEYS:
        assert key not in st.session_state, key
    # Set to {}, not popped: 2_Detection.py:792 reads it without a default.
    assert st.session_state["priority_overrides"] == {}


def test_demo_scan_results_are_usable():
    assert demo_scan_available()
    results = _results()
    assert results["defects"], "no defects in the bundled scan"
    assert results["frames"], "no frames in the bundled scan"
    assert all("best_frame" in d for d in results["defects"])
    assert all({"file", "lat", "lon"} <= set(f) for f in results["frames"])


def test_top_defects_all_have_a_bundled_thumbnail():
    # Guards the asset builder drifting from the viewer's ordering: the first
    # cards a visitor sees must have images.
    results = _results()
    ordered = sorted(
        results["defects"],
        key=lambda d: (
            PRIORITY_ORDER.get(d.get("safety_priority", "routine"), 9),
            SEVERITY_ORDER.get(d.get("severity", "low"), 9),
            -d.get("confidence", 0.0),
        ),
    )
    for defect in ordered[:20]:
        frame = DEMO_SCAN_DIR / "annotated" / defect["best_frame"]
        assert frame.exists(), f"missing thumbnail for {defect['best_frame']}"


def test_unbundled_frame_degrades_instead_of_raising():
    # Only a subset of frames ships. The viewer falls back annotated -> frames
    # -> no image (5_Scans.py:249-252); nothing may raise on the missing ones.
    results = _results()
    bundled = {p.name for p in (DEMO_SCAN_DIR / "annotated").iterdir()}
    unbundled = [d for d in results["defects"] if d.get("best_frame") not in bundled]
    assert unbundled, "expected some defects without a bundled frame"
    for defect in unbundled[:5]:
        img = DEMO_SCAN_DIR / "annotated" / defect["best_frame"]
        if not img.exists():
            img = DEMO_SCAN_DIR / "frames" / defect["best_frame"]
        assert not img.exists()  # nothing to show, and that is fine


def test_load_demo_scan_populates_session_state():
    st.session_state["uploaded_files"] = ["stale"]
    load_demo_scan()

    results = _results()
    assert "uploaded_files" not in st.session_state
    assert len(st.session_state["detection_results"]) == len(results["frames"])
    assert len(st.session_state["scan_defects"]) == len(results["defects"])
    assert len(st.session_state["scan_coords"]) == len(results["frames"])
    assert st.session_state["active_scan"] == str(DEMO_SCAN_DIR)
    assert st.session_state["scan_page"] == 1

    # A scan and a photo batch must never coexist: leftover scan_defects make
    # the Report count the drive's defects instead of the photo's.
    reset_for_new_images()
    assert "scan_defects" not in st.session_state
    assert "scan_coords" not in st.session_state
    assert "detection_results" not in st.session_state
