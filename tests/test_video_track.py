"""Tests for merging OSD longitude into the LIGO GPS track."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.video.gps import GpsFix, build_track, merge_osd_longitude

SAMPLES = Path(__file__).resolve().parents[2] / "dashcam-samples"
CLIP = SAMPLES / "CH1-20260815-072223.TS"


def fixes(n=5, lat=43.8058):
    return [
        GpsFix(t=float(i), lat=lat, lon=None, speed_kmh=30.0, clock="07:00:00")
        for i in range(n)
    ]


def reading(lat=43.8058, lon=-79.2182, ok=True):
    return {
        "ok": ok,
        "lat": lat,
        "lon": lon,
        "clock": "07:00:00",
        "date": "2026-08-15",
        "speed": None,
        "raw_text": "",
    }


def test_all_strips_ok():
    track = fixes()
    merge_osd_longitude(track, {i: reading(lon=-79.2182 - i * 1e-5) for i in range(5)})
    assert [f.lon_source for f in track] == ["osd"] * 5
    assert track[2].lon == pytest.approx(-79.21822, abs=1e-9)


def test_missing_middle_interpolated():
    track = fixes()
    readings = {i: reading(lon=-79.0 - i * 0.001) for i in (0, 1, 3, 4)}
    merge_osd_longitude(track, readings)
    assert track[2].lon == pytest.approx(-79.002, abs=1e-9)
    assert track[2].lon_source == "interp"
    assert track[0].lon_source == "osd"


def test_missing_edges_take_nearest():
    track = fixes()
    merge_osd_longitude(track, {2: reading(lon=-79.5)})
    assert track[0].lon == pytest.approx(-79.5)
    assert track[4].lon == pytest.approx(-79.5)
    assert track[0].lon_source == "interp"


def test_lat_mismatch_rejected():
    track = fixes(lat=43.8058)
    # OSD lat disagrees by > 0.001 deg -> strip untrusted, falls to interp/none
    merge_osd_longitude(track, {i: reading(lat=43.9, lon=-79.5) for i in range(5)})
    assert all(f.lon is None for f in track)
    assert all(f.lon_source == "none" for f in track)


def test_no_readings_leaves_none():
    track = fixes()
    merge_osd_longitude(track, {})
    assert all(f.lon is None and f.lon_source == "none" for f in track)


def test_lon_spike_demoted_to_interp():
    # a single wrong OCR digit can jump longitude by ~0.1 deg; the spike
    # must lose to its neighbors and fall back to interpolation
    track = fixes()
    readings = {i: reading(lon=-79.2182) for i in range(5)}
    readings[2] = reading(lon=-79.3182)
    merge_osd_longitude(track, readings)
    assert track[2].lon == pytest.approx(-79.2182, abs=1e-6)
    assert track[2].lon_source == "interp"
    assert [track[i].lon_source for i in (0, 1, 3, 4)] == ["osd"] * 4


@pytest.mark.skipif(not CLIP.exists(), reason="sample clip not on this machine")
def test_build_track_real_clip(tmp_path):
    track = build_track(CLIP, tmp_path / "osd")
    assert len(track) >= 55
    assert all(f.lon is not None for f in track)
    assert all(-79.5 < f.lon < -79.0 for f in track)
    osd_rate = sum(f.lon_source == "osd" for f in track) / len(track)
    assert osd_rate >= 0.90
