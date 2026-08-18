"""Tests for the on-disk scan store."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.video.scan_store import (
    STALE_AFTER_S,
    derive_status,
    list_scans,
    new_scan_dir,
    pid_alive,
    read_manifest,
    read_progress,
    write_json_atomic,
    write_manifest,
    write_progress,
)


def test_new_scan_dir_naming(tmp_path):
    d = new_scan_dir("CH1-20260815-072223.TS", scans_root=tmp_path)
    assert d.parent == tmp_path
    assert d.name.startswith("scan_20260815-072223_")
    assert d.is_dir()
    # unique suffix on collision
    d2 = new_scan_dir("CH1-20260815-072223.TS", scans_root=tmp_path)
    assert d2 != d


def test_manifest_roundtrip(tmp_path):
    d = new_scan_dir("CH1-20260815-072223.TS", scans_root=tmp_path)
    m = {"scan_id": d.name, "frames": [{"file": "f00000.jpg", "lat": 43.8}]}
    write_manifest(d, m)
    assert read_manifest(d) == m
    # atomic write leaves no temp droppings
    assert [p.name for p in d.glob("*.json*")] == ["manifest.json"]


def test_write_json_atomic_overwrites(tmp_path):
    p = tmp_path / "x.json"
    write_json_atomic(p, {"a": 1})
    write_json_atomic(p, {"a": 2})
    assert json.loads(p.read_text())["a"] == 2


def test_write_json_atomic_retries_past_a_concurrent_reader(tmp_path):
    """Windows: a reader holding the destination open (the UI polling
    progress.json) makes os.replace fail with PermissionError; the writer
    must retry instead of crashing the scan (killed a real 693-frame run
    at frame 471 on 2026-08-18)."""
    import threading

    p = tmp_path / "progress.json"
    write_json_atomic(p, {"a": 1})
    with open(p, encoding="utf-8") as fh:
        timer = threading.Timer(0.3, fh.close)
        timer.start()
        try:
            write_json_atomic(p, {"a": 2})
        finally:
            timer.join()
    assert json.loads(p.read_text())["a"] == 2


def test_progress_roundtrip(tmp_path):
    d = new_scan_dir("CH1-20260815-072223.TS", scans_root=tmp_path)
    write_progress(d, status="ingesting", done=3, total=10, message="clip 1/2")
    pr = read_progress(d)
    assert pr["status"] == "ingesting"
    assert pr["done"] == 3 and pr["total"] == 10
    assert pr["updated_at"] > 0


def test_list_scans_newest_first(tmp_path):
    a = new_scan_dir("CH1-20260815-072223.TS", scans_root=tmp_path)
    b = new_scan_dir("CH1-20260816-011614.TS", scans_root=tmp_path)
    write_progress(a, status="done", done=5, total=5)
    rows = list_scans(scans_root=tmp_path)
    assert [r["scan_id"] for r in rows] == [b.name, a.name]
    assert rows[1]["status"] == "done"
    assert rows[0]["status"] == "new"


def test_list_scans_empty_root(tmp_path):
    assert list_scans(scans_root=tmp_path / "nope") == []


def test_list_scans_carries_full_progress(tmp_path):
    d = new_scan_dir("CH1-20260815-072223.TS", scans_root=tmp_path)
    write_progress(d, status="detecting", done=3, total=10, message="f00003.jpg")
    row = list_scans(scans_root=tmp_path)[0]
    pr = row["progress"]
    assert pr["status"] == "detecting" and pr["message"] == "f00003.jpg"
    assert pr["pid"] == os.getpid() and pr["updated_at"] > 0


def test_pid_alive():
    assert pid_alive(os.getpid()) is True
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    assert pid_alive(proc.pid) is False


def _pr(status, age_s=0.0, pid=None, **extra):
    return {
        "status": status,
        "done": 1,
        "total": 4,
        "message": "",
        "error": None,
        "pid": os.getpid() if pid is None else pid,
        "updated_at": time.time() - age_s,
        **extra,
    }


def test_derive_status_terminal_and_missing():
    assert derive_status(None) == "new"
    assert derive_status(_pr("done")) == "done"
    assert derive_status(_pr("error")) == "error"


def test_derive_status_fresh_heartbeat_is_running():
    for status in ("queued", "ingesting", "ingested", "detecting"):
        assert derive_status(_pr(status, age_s=1.0)) == "running"


def test_derive_status_stale_heartbeat_checks_pid():
    age = STALE_AFTER_S + 5
    # writer process still alive (slow step, e.g. a long clip decode) -> running
    assert derive_status(_pr("detecting", age_s=age)) == "running"
    # writer dead -> stalled
    assert derive_status(_pr("ingesting", age_s=age, pid=-1)) == "stalled"


def test_derive_status_queued_stalls_on_time_alone():
    # "queued" is written by the launcher (its pid = the UI, which stays
    # alive) so a worker that never started must stall on age, not pid.
    assert derive_status(_pr("queued", age_s=60)) == "running"
    assert derive_status(_pr("queued", age_s=200)) == "stalled"
