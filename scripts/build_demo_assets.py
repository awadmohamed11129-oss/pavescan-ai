"""Build the bundled demo assets under data/demo/.

Two things get generated, both from artifacts that already exist locally:

  data/demo/samples/     four real road photos the app can load with one click
  data/demo/demo_scan/   a finished dashcam scan (results + the annotated frames
                         the Scans defect viewer shows first)

Everything here is reproducible, so the tracked binaries under data/demo/ are
never mystery files. The script is idempotent: re-running it rewrites identical
bytes.

Run from repo root:
    .venv/Scripts/python.exe scripts/build_demo_assets.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

SOURCE_SCAN = REPO_ROOT / "data" / "scans" / "scan_20260815-072223_404a"
HERO_SOURCE = REPO_ROOT / "data" / "raw" / "user_phase_a" / "img_street_pothole.png"

DEMO_DIR = REPO_ROOT / "data" / "demo"
SAMPLES_DIR = DEMO_DIR / "samples"
DEMO_SCAN_DIR = DEMO_DIR / "demo_scan"

# How many defects of the viewer's default ordering get a bundled thumbnail.
# The viewer degrades gracefully past this point (5_Scans.py:249) — a defect
# whose frame is missing renders as a card without an image.
TOP_N_DEFECTS = 20

# Annotated frames are 2560x1440 originals; shrink them so the repo stays sane.
# The viewer renders these as cards ~400 px wide in a 3-column grid, so 1200 px
# is still 3x the display size. Measured: ~120 KB/frame (1600/q80 gave 226 KB).
ANNOTATED_WIDTH = 1200
ANNOTATED_QUALITY = 78

# Same ordering the Scans defect viewer uses (app/pages/5_Scans.py:226-231), so
# the bundled frames are exactly the cards a visitor sees first.
PRIORITY_ORDER = {"critical": 0, "urgent": 1, "monitor": 2, "routine": 3}
SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}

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
    ordered = sorted(
        results["defects"],
        key=lambda d: (
            PRIORITY_ORDER.get(d.get("safety_priority", "routine"), 9),
            SEVERITY_ORDER.get(d.get("severity", "low"), 9),
            -d.get("confidence", 0.0),
        ),
    )
    frames: list[str] = []
    for defect in ordered[:n]:
        best = defect.get("best_frame", "")
        if best and best not in frames:
            frames.append(best)
    return frames


def build_demo_scan() -> None:
    DEMO_SCAN_DIR.mkdir(parents=True, exist_ok=True)
    annotated_out = DEMO_SCAN_DIR / "annotated"
    annotated_out.mkdir(exist_ok=True)

    for name in ("results.json", "manifest.json"):
        src = SOURCE_SCAN / name
        _require(src, f"scan {name}")
        state = _write_bytes_if_changed(DEMO_SCAN_DIR / name, src.read_bytes())
        print(f"  demo_scan/{name:<31} {src.stat().st_size / 1024:7.0f} KB  {state}")

    results = json.loads((SOURCE_SCAN / "results.json").read_text(encoding="utf-8"))
    wanted = top_defect_frames(results)

    total_kb = 0.0
    for name in wanted:
        src = SOURCE_SCAN / "annotated" / name
        _require(src, f"annotated frame {name}")
        image = cv2.imread(str(src))
        if image is None:
            raise SystemExit(f"ERROR: could not decode {src}")
        h, w = image.shape[:2]
        if w > ANNOTATED_WIDTH:
            scale = ANNOTATED_WIDTH / w
            image = cv2.resize(
                image, (ANNOTATED_WIDTH, round(h * scale)), interpolation=cv2.INTER_AREA
            )
        payload = _encode_jpeg(image, ANNOTATED_QUALITY)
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
