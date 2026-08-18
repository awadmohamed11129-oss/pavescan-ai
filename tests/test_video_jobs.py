"""Tests for src/video/jobs.py (UI-side scan launching) and the in-place
(--scan-dir) ingest mode that lets the UI stream uploads straight into the
scan dir instead of double-copying ~600 MB of clips."""

import io
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import video_scan

from src.video import jobs, scan_store


class _Upload(io.BytesIO):
    """Duck-type of streamlit's UploadedFile: a readable buffer with .name."""

    def __init__(self, name, data):
        super().__init__(data)
        self.name = name


# --- save_uploads ---


def test_save_uploads_streams_clips_into_new_scan_dir(tmp_path):
    files = [
        _Upload("CH1-20260815-072323.TS", b"clip-two" * 100),
        _Upload("CH1-20260815-072223.TS", b"clip-one" * 100),
    ]
    scan_dir = jobs.save_uploads(files, scans_root=tmp_path)
    # scan id from the chronologically first clip, not upload order
    assert scan_dir.name.startswith("scan_20260815-072223_")
    clips = sorted(p.name for p in (scan_dir / "clips").iterdir())
    assert clips == ["CH1-20260815-072223.TS", "CH1-20260815-072323.TS"]
    assert (scan_dir / "clips" / "CH1-20260815-072223.TS").read_bytes() == (
        b"clip-one" * 100
    )


def test_save_uploads_sanitizes_path_tricks(tmp_path):
    files = [_Upload("..\\..\\evil\\CH1-20260815-072223.TS", b"x")]
    scan_dir = jobs.save_uploads(files, scans_root=tmp_path)
    assert [p.name for p in (scan_dir / "clips").iterdir()] == [
        "CH1-20260815-072223.TS"
    ]


# --- worker_cmd ---


def _scan_with_clips(tmp_path, n=2):
    scan_dir = scan_store.new_scan_dir("CH1-20260815-072223.TS", scans_root=tmp_path)
    clips_dir = scan_dir / "clips"
    clips_dir.mkdir()
    for i in range(n):
        (clips_dir / f"CH1-20260815-0722{i}3.TS").write_bytes(b"x")
    return scan_dir


def test_worker_cmd_fresh_scan_runs_ingest_plus_detect(tmp_path):
    scan_dir = _scan_with_clips(tmp_path)
    cmd = jobs.worker_cmd(scan_dir, spacing_m=4.0, merge_radius_m=3.0)
    assert cmd[0] == sys.executable
    # -u: unbuffered stdout, so job.log stays live and survives a hard kill
    assert cmd[1] == "-u"
    assert cmd[2].endswith("video_scan.py")
    assert cmd[3] == "run"
    clip_args = [a for a in cmd if a.endswith(".TS")]
    assert clip_args == [
        str(scan_dir / "clips" / "CH1-20260815-072203.TS"),
        str(scan_dir / "clips" / "CH1-20260815-072213.TS"),
    ]
    assert cmd[cmd.index("--scan-dir") + 1] == str(scan_dir)
    assert cmd[cmd.index("--spacing") + 1] == "4.0"
    assert cmd[cmd.index("--merge-radius") + 1] == "3.0"


def test_worker_cmd_ingested_scan_retries_with_detect(tmp_path):
    scan_dir = _scan_with_clips(tmp_path)
    scan_store.write_manifest(scan_dir, {"scan_id": scan_dir.name, "frames": []})
    cmd = jobs.worker_cmd(scan_dir, merge_radius_m=2.5)
    assert cmd[3] == "detect"
    assert cmd[4] == str(scan_dir)
    assert "--scan-dir" not in cmd and "--spacing" not in cmd


# --- launch ---


def test_launch_popens_worker_with_job_log(tmp_path, monkeypatch):
    scan_dir = _scan_with_clips(tmp_path)
    (scan_dir / "job.log").write_text("old attempt\n", encoding="utf-8")
    captured = {}

    class FakeProc:
        pid = 4242

    def fake_popen(cmd, **kw):
        captured["cmd"] = cmd
        captured["kw"] = kw
        kw["stdout"].write(b"worker says hi\n")
        return FakeProc()

    monkeypatch.setattr(jobs.subprocess, "Popen", fake_popen)
    pid = jobs.launch(scan_dir)

    assert pid == 4242
    assert captured["cmd"][3] == "run"
    assert captured["kw"]["stderr"] == subprocess.STDOUT
    assert captured["kw"]["cwd"] == str(jobs.REPO_ROOT)
    # queued progress written so the library shows the scan immediately
    assert scan_store.read_progress(scan_dir)["status"] == "queued"
    # stdout goes to job.log, appended (prior attempts kept)
    log = (scan_dir / "job.log").read_text(encoding="utf-8")
    assert "old attempt" in log and "worker says hi" in log


# --- rehydrate ---


def test_rehydrate_maps_results_to_session_shapes():
    results = {
        "schema_version": 1,
        "settings": {"confidence": 0.15},
        "frames": [
            {
                "file": "f00000.jpg",
                "lat": 43.8,
                "lon": -79.2,
                "detections": [{"class_name": "D40", "confidence": 0.9}],
                "road_gating": {"applied": True},
                "inference_time_ms": 120.0,
            },
            {
                "file": "f00001.jpg",
                "lat": 43.9,
                "lon": -79.3,
                "detections": [],
                "road_gating": None,
                "inference_time_ms": 110.0,
            },
        ],
        "defects": [{"class_name": "D40", "n_sightings": 2}],
    }
    detection_results, coords = jobs.rehydrate(results)
    assert [r["filename"] for r in detection_results] == ["f00000.jpg", "f00001.jpg"]
    r0 = detection_results[0]["result"]
    assert r0["detections"][0]["class_name"] == "D40"
    assert r0["inference_time_ms"] == 120.0
    assert coords == {"f00000.jpg": (43.8, -79.2), "f00001.jpg": (43.9, -79.3)}


# --- in-place ingest (--scan-dir) ---


def test_ingest_in_place_skips_copy_and_writes_manifest(tmp_path, monkeypatch):
    scan_dir = _scan_with_clips(tmp_path)
    clips = sorted((scan_dir / "clips").iterdir())

    monkeypatch.setattr(video_scan, "build_track", lambda clip, osd_dir: [])
    monkeypatch.setattr(
        video_scan, "plan_frames", lambda tracks, spacing, contiguous: []
    )
    copies = []
    monkeypatch.setattr(video_scan.shutil, "copy2", lambda s, d: copies.append((s, d)))

    out = video_scan.ingest(clips, spacing_m=5.0, scan_dir=scan_dir)
    assert out == scan_dir
    assert copies == []  # already in place — nothing recopied
    m = scan_store.read_manifest(scan_dir)
    assert [c["name"] for c in m["clips"]] == [c.name for c in clips]
    assert scan_store.read_progress(scan_dir)["status"] == "ingested"


def test_cli_run_passes_scan_dir_through(tmp_path, monkeypatch):
    from src.video import pipeline

    calls = {}

    def fake_ingest(clips, spacing_m=5.0, scans_root=None, scan_dir=None):
        calls["ingest"] = (list(map(str, clips)), spacing_m, scan_dir)
        return tmp_path

    monkeypatch.setattr(video_scan, "ingest", fake_ingest)
    monkeypatch.setattr(
        pipeline,
        "run_scan",
        lambda sd, merge_radius_m=2.5: calls.__setitem__(
            "detect", (Path(sd), merge_radius_m)
        ),
    )
    video_scan.main(["run", "a.TS", "b.TS", "--scan-dir", str(tmp_path)])
    assert calls["ingest"] == (["a.TS", "b.TS"], 5.0, str(tmp_path))
    assert calls["detect"] == (tmp_path, 2.5)
