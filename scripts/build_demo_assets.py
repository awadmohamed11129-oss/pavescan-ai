"""Build the bundled demo assets under data/demo/.

Two things get generated, both from artifacts that already exist locally:

  data/demo/samples/     four real road photos the app can load with one click
  data/demo/demo_scan/   a finished dashcam scan (results + matching raw and
                         annotated frames the defect viewer shows first)

Everything here is reproducible, so the tracked binaries under data/demo/ are
never mystery files. The script is idempotent: re-running it rewrites identical
bytes.

Run from repo root:
    .venv/Scripts/python.exe scripts/build_demo_assets.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# The inputs (data/scans/, data/raw/) are git-ignored and exist only in the
# main checkout, so a worktree has to be pointed at them. Read-only either
# way: this script never writes outside data/demo/.
SOURCE_DATA = Path(os.environ.get("PAVESCAN_SOURCE_DATA", REPO_ROOT / "data"))

SOURCE_SCAN = SOURCE_DATA / "scans" / "scan_20260815-072223_fix1"
HERO_SOURCE = SOURCE_DATA / "raw" / "user_phase_a" / "img_street_pothole.png"

DEMO_DIR = REPO_ROOT / "data" / "demo"
SAMPLES_DIR = DEMO_DIR / "samples"
DEMO_SCAN_DIR = DEMO_DIR / "demo_scan"

# How many frames, taken in the viewer's default defect ordering, get bundled.
# Counted in frames because two defects can share one.
# The viewer degrades gracefully past this point (5_Scans.py:249) — a defect
# whose frame is missing renders as a card without an image.
TOP_N_DEFECTS = 20

# Annotated frames are 2560x1440 originals; shrink them so the repo stays sane.
# The viewer renders these as cards ~400 px wide in a 3-column grid, so 1200 px
# is still 3x the display size. Measured: ~120 KB/frame (1600/q80 gave 226 KB).
ANNOTATED_WIDTH = 1200
ANNOTATED_QUALITY = 78

# Dashcam samples ship as-is (full frames, no cropping) — Mohamad's call.
SAMPLES = [
    {
        "file": "01_street_pothole.jpg",
        "source": "hero",
        "label": "Pothole — street level",
        "hint": "Phone photo of an open pothole with alligator cracking around it.",
    },
    {
        "file": "02_dashcam_pothole_manhole.jpg",
        "source": "f00172.jpg",
        "label": "Pothole + manhole cover",
        "hint": (
            "Shows the manhole judge: the cover is flagged '(possible manhole)' "
            "and left out of the PCI, the real damage is not."
        ),
    },
    {
        "file": "03_dashcam_crack_grate.jpg",
        "source": "f00447.jpg",
        "label": "Cracking + drainage grate",
        "hint": "Transverse cracking beside a grate the judge recognises as street furniture.",
    },
    {
        "file": "04_dashcam_clean_road.jpg",
        "source": "f00230.jpg",
        "label": "Clean road (control)",
        "hint": "Sound pavement. Honest negative control — the model should stay quiet here.",
    },
]


def _require(path: Path, what: str) -> None:
    if not path.exists():
        raise SystemExit(
            f"ERROR: missing {what}: {path}\n"
            "This script rebuilds data/demo/ from local artifacts. Without the "
            "source it cannot run — the already-built assets under data/demo/ "
            "are tracked in git and still work."
        )


def _write_bytes_if_changed(path: Path, payload: bytes) -> str:
    """Write only when content differs, so mtimes stay put on a no-op rerun."""
    if path.exists() and path.read_bytes() == payload:
        return "unchanged"
    path.write_bytes(payload)
    return "written"


def _encode_jpeg(image, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise SystemExit("ERROR: JPEG encode failed")
    return buf.tobytes()


def _demo_frame_payload(image) -> bytes:
    """Size one frame for the demo while preserving the dashcam aspect ratio."""
    height, width = image.shape[:2]
    if width > ANNOTATED_WIDTH:
        scale = ANNOTATED_WIDTH / width
        image = cv2.resize(
            image,
            (ANNOTATED_WIDTH, round(height * scale)),
            interpolation=cv2.INTER_AREA,
        )
    return _encode_jpeg(image, ANNOTATED_QUALITY)


def build_samples() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    frames_dir = SOURCE_SCAN / "frames"

    for spec in SAMPLES:
        target = SAMPLES_DIR / spec["file"]
        if spec["source"] == "hero":
            _require(HERO_SOURCE, "hero pothole photo")
            image = cv2.imread(str(HERO_SOURCE))
            if image is None:
                raise SystemExit(f"ERROR: could not decode {HERO_SOURCE}")
            payload = _encode_jpeg(image, 88)
        else:
            src = frames_dir / spec["source"]
            _require(src, f"scan frame {spec['source']}")
            payload = src.read_bytes()  # as-is, no re-encode
        state = _write_bytes_if_changed(target, payload)
        print(f"  samples/{spec['file']:<32} {len(payload) / 1024:7.0f} KB  {state}")

    manifest = {
        "samples": [
            {"file": s["file"], "label": s["label"], "hint": s["hint"]} for s in SAMPLES
        ]
    }
    payload = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    state = _write_bytes_if_changed(SAMPLES_DIR / "manifest.json", payload)
    print(f"  samples/manifest.json{'':<20} {len(payload) / 1024:7.0f} KB  {state}")


def top_defect_frames(results: dict, n: int = TOP_N_DEFECTS) -> list[str]:
    from src.detection.taxonomy import defect_sort_key

    ordered = sorted(results["defects"], key=defect_sort_key)
    frames: list[str] = []
    for defect in ordered:
        best = defect.get("best_frame", "")
        if best and best not in frames:
            frames.append(best)
        if len(frames) == n:
            break
    return frames


def _dump_scan_json(payload: dict) -> bytes:
    """Serialise exactly as the scanner wrote it: indent=1, ASCII, CRLF, no EOF newline.

    Verified byte-identical on a round-trip of the untouched source, which is
    what makes the diff on the rebuilt file provably nothing but the
    re-derivation below.
    """
    return json.dumps(payload, indent=1).replace("\n", "\r\n").encode("utf-8")


def rederive_pothole_priorities(results: dict) -> int:
    """Re-run the current safety-priority rule over pothole-class detections only.

    The scan stores derived fields, so a scan taken before a rule change keeps
    the old verdict forever — rebuilding the demo used to byte-copy it. Only
    pothole-class detections are touched, which is what bounds the blast
    radius: every other defect keeps the bytes the scanner wrote.

    ``cluster_risk`` is not stored per detection, and it provably cannot matter
    here: Pothole and D40 are in STRUCTURAL_FAILURE_TYPES, so a high-severity
    one returns at Rule 2 before Rule 3 (the only cluster_risk rule) is
    reached. ``severity_score`` and ``area_ratio`` are unused by the function.
    """
    from src.detection.model import classify_safety_priority
    from src.detection.taxonomy import POTHOLE_CLASSES

    buckets = [results.get("defects", [])]
    buckets += [f.get("detections", []) for f in results.get("frames", [])]

    changed = 0
    for bucket in buckets:
        for det in bucket:
            if det.get("class_name") not in POTHOLE_CLASSES:
                continue
            priority, action = classify_safety_priority(
                det["class_name"],
                det.get("severity", "low"),
                det.get("severity_score", 0.0),
                0.0,
                False,
                pothole_confirmed=det.get("pothole_confirmed") is True,
                manhole_suspect=bool(det.get("manhole_suspect")),
            )
            if det.get("safety_priority") != priority:
                changed += 1
            det["safety_priority"] = priority
            det["recommended_action"] = action
            # The inspector-override layer restores from these.
            det["original_safety_priority"] = priority
            det["original_recommended_action"] = action
    return changed


def _annotated_full_res(name: str, results: dict):
    """The annotated frame at full resolution, re-drawn only if it holds a pothole.

    Priority drives box colour and the ``[CRITICAL]`` label baked into the
    pixels, so a re-derived pothole leaves a stale annotated frame behind.
    Frames without one are read from the scan as before, byte-for-byte.
    """
    from src.detection.taxonomy import POTHOLE_CLASSES

    frame = next((f for f in results.get("frames", []) if f.get("file") == name), None)
    dets = (frame or {}).get("detections", [])
    if not any(d.get("class_name") in POTHOLE_CLASSES for d in dets):
        src = SOURCE_SCAN / "annotated" / name
        _require(src, f"annotated frame {name}")
        return cv2.imread(str(src)), False

    from src.detection.model import _draw_detections

    raw = SOURCE_SCAN / "frames" / name
    _require(raw, f"source frame {name}")
    image = cv2.imread(str(raw))
    if image is None:
        raise SystemExit(f"ERROR: could not decode {raw}")
    return _draw_detections(image, dets), True


def _source_frame_size(results: dict) -> tuple[int, int]:
    """(width, height) of the frames the detector actually ran on."""
    for frame in results["frames"]:
        src = SOURCE_SCAN / "frames" / frame["file"]
        if src.exists():
            image = cv2.imread(str(src))
            if image is not None:
                return image.shape[1], image.shape[0]
    raise SystemExit("ERROR: no readable source frame to size the detection space")


def build_demo_scan() -> None:
    DEMO_SCAN_DIR.mkdir(parents=True, exist_ok=True)
    annotated_out = DEMO_SCAN_DIR / "annotated"
    annotated_out.mkdir(exist_ok=True)
    frames_out = DEMO_SCAN_DIR / "frames"
    frames_out.mkdir(exist_ok=True)

    src_results = SOURCE_SCAN / "results.json"
    _require(src_results, "scan results.json")
    results = json.loads(src_results.read_text(encoding="utf-8"))

    # The scan froze its safety-priority verdicts at scan time, so the demo has
    # to re-derive them or it ships the old rule forever. Potholes only.
    changed = rederive_pothole_priorities(results)

    # The demo's frames are re-encoded to ANNOTATED_WIDTH below; its bounding
    # boxes are not, and cannot be -- area_pixels and width_pixels feed severity
    # and the PCI, so rescaling the geometry here would move the canonical
    # figures. Record the space the boxes WERE measured in instead, and let
    # every reader scale onto whatever frame it is drawing. Without this key a
    # 2560-wide box was drawn on a 1200-wide frame and landed off the canvas.
    results["detection_frame_size"] = list(_source_frame_size(results))

    payload = _dump_scan_json(results)
    state = _write_bytes_if_changed(DEMO_SCAN_DIR / "results.json", payload)
    print(
        f"  demo_scan/results.json{'':<19} {len(payload) / 1024:7.0f} KB  {state}"
        f"  ({changed} pothole priorities re-derived)"
    )

    src_manifest = SOURCE_SCAN / "manifest.json"
    _require(src_manifest, "scan manifest.json")
    state = _write_bytes_if_changed(
        DEMO_SCAN_DIR / "manifest.json", src_manifest.read_bytes()
    )
    print(
        f"  demo_scan/manifest.json{'':<18} "
        f"{src_manifest.stat().st_size / 1024:7.0f} KB  {state}"
    )

    # Ordering is computed from the re-derived results, so the bundled
    # thumbnails are the cards a visitor actually sees first.
    wanted = top_defect_frames(results)

    total_kb = 0.0
    redrawn = 0
    for name in wanted:
        image, was_redrawn = _annotated_full_res(name, results)
        if image is None:
            raise SystemExit(f"ERROR: could not decode annotated frame {name}")
        redrawn += int(was_redrawn)
        payload = _demo_frame_payload(image)
        _write_bytes_if_changed(annotated_out / name, payload)
        total_kb += len(payload) / 1024

    # Drop thumbnails from a previous run that the current top-N no longer wants.
    for stale in annotated_out.iterdir():
        if stale.name not in wanted:
            stale.unlink()
            print(f"  removed stale annotated/{stale.name}")

    print(
        f"  demo_scan/annotated/            {total_kb:7.0f} KB  "
        f"{len(wanted)} frames for the top {TOP_N_DEFECTS} defects"
        f" ({redrawn} re-drawn for the new pothole labels)"
    )

    raw_kb = 0.0
    for name in wanted:
        src = SOURCE_SCAN / "frames" / name
        _require(src, f"source frame {name}")
        image = cv2.imread(str(src))
        if image is None:
            raise SystemExit(f"ERROR: could not decode source frame {name}")
        payload = _demo_frame_payload(image)
        _write_bytes_if_changed(frames_out / name, payload)
        raw_kb += len(payload) / 1024

    for stale in frames_out.iterdir():
        if stale.name not in wanted:
            stale.unlink()
            print(f"  removed stale frames/{stale.name}")

    print(
        f"  demo_scan/frames/               {raw_kb:7.0f} KB  "
        f"{len(wanted)} raw frames matching annotated thumbnails"
    )


def main() -> None:
    _require(SOURCE_SCAN, "source scan directory")
    print(f"Building demo assets from {SOURCE_SCAN.name}")
    build_samples()
    build_demo_scan()
    total = sum(p.stat().st_size for p in DEMO_DIR.rglob("*") if p.is_file())
    print(f"Done. data/demo/ is {total / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()
