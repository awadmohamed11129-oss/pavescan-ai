"""Drop a recording in, get a page out; and cracks matched to what was felt."""

import json
import os
import time

import cv2
import numpy as np
import pytest
from test_phone import _write, _zip

from scripts import drive_inbox
from src.video.fusion import tag_findings

FRAMES = [
    {"file": f"f{n:05d}.jpg", "media_t": float(n), "cum_dist_m": n * 10.0}
    for n in range(30)
]


def _defect(name, frame, **extra):
    return {"class_name": name, "best_frame": f"f{frame:05d}.jpg", **extra}


def _event(kind, video_s):
    return {"kind": kind, "video_s": video_s}


def test_bump_backs_the_finding_the_wheels_reached():
    # the bump is at 108 m, so the pothole photographed at 100 m fits best
    defects = [_defect("Pothole", 9), _defect("Pothole", 10), _defect("Pothole", 20)]
    tagged = tag_findings(defects, FRAMES, [_event("bump", 10.8)])
    assert [d.get("motion") for d in tagged] == [None, "felt", None]
    assert "motion" not in defects[1]  # inputs are left alone


def test_long_cracks_and_covers_are_never_felt():
    defects = [
        _defect("Longitudinal_Crack", 10),
        _defect("Pothole", 10, manhole_suspect=True),
    ]
    tagged = tag_findings(defects, FRAMES, [_event("bump", 10.8)])
    assert all("motion" not in d for d in tagged)


def test_swerve_marks_a_pothole_but_not_a_crack():
    defects = [_defect("Transverse_Crack", 10), _defect("Pothole", 10)]
    tagged = tag_findings(defects, FRAMES, [_event("swerve", 10.2)])
    assert [d.get("motion") for d in tagged] == [None, "avoided"]


def test_events_outside_the_video_are_ignored():
    tagged = tag_findings([_defect("Pothole", 29)], FRAMES, [_event("bump", 60.0)])
    assert "motion" not in tagged[0]


def _fake_detect(scan, **_):
    """Stand-in for the slow models: one pothole just before the first bump."""
    scan = drive_inbox.Path(scan)
    frames = json.loads((scan / "manifest.json").read_text())["frames"]
    hit = min(frames, key=lambda f: abs(f["media_t"] - 17.4))
    (scan / "annotated").mkdir()
    cv2.imwrite(str(scan / "annotated" / hit["file"]), np.zeros((9, 16, 3), np.uint8))
    d = _defect("Pothole", 0, confidence=0.5, safety_priority="urgent")
    d.update(best_frame=hit["file"], lat=hit["lat"], lon=hit["lon"])
    (scan / "results.json").write_text(json.dumps({"defects": [d]}))


@pytest.fixture
def inbox(tmp_path, monkeypatch):
    monkeypatch.setattr(drive_inbox.video_scan, "detect", _fake_detect)
    box = tmp_path / "inbox"
    box.mkdir()
    _zip(tmp_path).rename(box / "drive.zip")
    return box


def _age(path, seconds=120):
    then = time.time() - seconds
    os.utime(path, (then, then))


def test_a_dropped_recording_becomes_a_page_once(inbox, tmp_path):
    out = tmp_path / "out"
    assert drive_inbox.run_once(inbox, out) == 0  # may still be uploading
    _age(inbox / "drive.zip")
    assert drive_inbox.run_once(inbox, out) == 1
    page = (out / "drive" / "index.html").read_text(encoding="utf-8")
    assert "Seen and felt" in page
    assert (out / "drive" / "map.html").exists()
    assert not (out / "drive" / "recording").exists()
    assert (inbox / "drive.zip").exists()  # his original is never touched
    assert drive_inbox.run_once(inbox, out) == 0  # not done twice


def test_a_bad_recording_explains_itself_and_does_not_block(inbox, tmp_path):
    folder = _write(tmp_path / "novideo")
    bad = drive_inbox.Path(
        drive_inbox.shutil.make_archive(str(inbox / "bad"), "zip", folder)
    )
    _age(bad, 300)  # older, so it goes first
    _age(inbox / "drive.zip")
    out = tmp_path / "out"
    assert drive_inbox.run_once(inbox, out) == 1
    problem = (out / "bad" / "problem.txt").read_text(encoding="utf-8")
    assert problem.startswith("no video in this recording")
    assert drive_inbox.run_once(inbox, out) == 0  # no endless retries
