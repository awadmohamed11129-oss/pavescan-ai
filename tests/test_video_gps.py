"""Tests for LIGO GPS track extraction from DELLFY M95 .TS clips."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.video.gps import GpsFix, extract_ligo_track, parse_record_text

SAMPLES = Path(__file__).resolve().parents[2] / "dashcam-samples"
CLIP = SAMPLES / "CH1-20260815-072223.TS"


# --- record text parsing (pure) -------------------------------------------


def test_parse_record_stationary():
    txt = (
        "2026/8/15 25:16:12 7:4345.960938 H:0.000000 0 km/h x:-0.02 y:0.01 z:0.98 M:168"
    )
    fix = parse_record_text(txt, index=3)
    assert fix is not None
    assert fix.t == 3.0
    # NMEA ddmm.mmmm -> decimal degrees
    assert fix.lat == pytest.approx(43 + 45.960938 / 60, abs=1e-6)
    # firmware zeroes longitude -> None
    assert fix.lon is None
    assert fix.speed_kmh == 0.0
    # 25:16:12 unrolls to 01:16:12
    assert fix.clock == "01:16:12"


def test_parse_record_speed_is_knots():
    txt = "2026/8/15 12:00:05 7:4345.960938 H:0.000000 10.0 km/h x:0 y:0 z:1 M:10"
    fix = parse_record_text(txt, index=0)
    # device labels km/h but stores knots
    assert fix.speed_kmh == pytest.approx(18.52, abs=0.01)


def test_parse_record_garbage_returns_none():
    assert parse_record_text("not a gps record", index=0) is None


# --- full clip extraction (integration, needs ffmpeg + sample clip) -------


@pytest.mark.skipif(not CLIP.exists(), reason="sample clip not on this machine")
def test_extract_ligo_track_real_clip():
    fixes = extract_ligo_track(CLIP)
    # ~60 s clip at 1 Hz
    assert 55 <= len(fixes) <= 65
    assert all(isinstance(f, GpsFix) for f in fixes)
    # Toronto latitude, firmware-zeroed longitude
    assert all(43.0 < f.lat < 44.5 for f in fixes)
    assert all(f.lon is None for f in fixes)
    assert all(f.speed_kmh >= 0.0 for f in fixes)
    # t is the 1 Hz record index
    assert [f.t for f in fixes[:3]] == [0.0, 1.0, 2.0]
