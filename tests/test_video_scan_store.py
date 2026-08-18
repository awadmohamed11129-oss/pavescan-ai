"""Tests for the on-disk scan store."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.video.scan_store import (
    list_scans,
    new_scan_dir,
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
