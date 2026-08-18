"""UI-side scan jobs: stream uploads into a scan dir, launch the headless
worker (scripts/video_scan.py) with job.log capture, and rehydrate a finished
scan's results.json into the session shapes the app pages consume.

Deliberately torch-free — the Scans page imports this on every rerun.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from shutil import copyfileobj

from src.video import scan_store

REPO_ROOT = Path(__file__).resolve().parents[2]
_WORKER = REPO_ROOT / "scripts" / "video_scan.py"
_COPY_CHUNK = 8 * 1024 * 1024


def _safe_name(upload_name: str) -> str:
    """Basename only, whatever separators the browser/OS sent."""
    return upload_name.replace("\\", "/").rsplit("/", 1)[-1]


def save_uploads(files, scans_root=None) -> Path:
    """Stream uploaded clip buffers into a fresh scan dir's clips/.

    Chunked copy — clip bytes never sit whole in memory or session state.
    """
    named = [(_safe_name(f.name), f) for f in files]
    first = min(name for name, _ in named)
    scan_dir = scan_store.new_scan_dir(first, scans_root)
    clips_dir = scan_dir / "clips"
    clips_dir.mkdir()
    for name, f in named:
        with open(clips_dir / name, "wb") as out:
            copyfileobj(f, out, _COPY_CHUNK)
    return scan_dir


def worker_cmd(
    scan_dir: Path, spacing_m: float = 5.0, merge_radius_m: float = 2.5, python=None
) -> list[str]:
    """Argv for the worker. Fresh scan -> full run (in-place ingest + detect);
    a scan that already has a manifest retries with detect, which is
    resumable and skips already-processed frames."""
    py = python or sys.executable
    scan_dir = Path(scan_dir)
    # -u: unbuffered stdout so job.log stays live (stdout is a file, which
    # would otherwise block-buffer the per-frame lines)
    if (scan_dir / "manifest.json").exists():
        return [
            py,
            "-u",
            str(_WORKER),
            "detect",
            str(scan_dir),
            "--merge-radius",
            str(merge_radius_m),
        ]
    clips = sorted(str(p) for p in (scan_dir / "clips").iterdir())
    return [
        py,
        "-u",
        str(_WORKER),
        "run",
        *clips,
        "--scan-dir",
        str(scan_dir),
        "--spacing",
        str(spacing_m),
        "--merge-radius",
        str(merge_radius_m),
    ]


def launch(
    scan_dir: Path, spacing_m: float = 5.0, merge_radius_m: float = 2.5, python=None
) -> int:
    """Popen the worker detached, stdout+stderr appended to job.log."""
    scan_dir = Path(scan_dir)
    cmd = worker_cmd(
        scan_dir, spacing_m=spacing_m, merge_radius_m=merge_radius_m, python=python
    )
    # written before Popen so the library shows the scan immediately; the
    # worker overwrites it on its first step
    scan_store.write_progress(scan_dir, "queued", 0, 0, "worker starting")
    kwargs = {}
    if sys.platform == "win32":
        # own process group + no console window: Ctrl+C to Streamlit must not
        # kill a scan in flight
        kwargs["creationflags"] = (
            subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        )
    else:
        kwargs["start_new_session"] = True
    with open(scan_dir / "job.log", "ab") as log:
        proc = subprocess.Popen(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            cwd=str(REPO_ROOT),
            **kwargs,
        )
    return proc.pid


def rehydrate(results: dict) -> tuple[list[dict], dict]:
    """results.json -> (detection_results, coords).

    detection_results matches the photo path's session shape
    ({filename, result:{detections, ...}}); coords maps frame file ->
    (lat, lon) for the Map/Report integration (scan_coords).
    """
    detection_results = []
    coords = {}
    for f in results["frames"]:
        detection_results.append(
            {
                "filename": f["file"],
                "result": {
                    "detections": f["detections"],
                    "inference_time_ms": f.get("inference_time_ms", 0.0),
                    "road_gating": f.get("road_gating"),
                },
            }
        )
        coords[f["file"]] = (f["lat"], f["lon"])
    return detection_results, coords
