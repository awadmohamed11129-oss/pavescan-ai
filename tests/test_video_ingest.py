"""End-to-end ingest test: 2 contiguous clips -> frames + manifest."""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import itertools

from src.video.scan_store import read_manifest, read_progress

SAMPLES = Path(__file__).resolve().parents[2] / "dashcam-samples"
CLIPS = [SAMPLES / "CH1-20260815-072223.TS", SAMPLES / "CH1-20260815-072323.TS"]

pytestmark = pytest.mark.skipif(
    not all(c.exists() for c in CLIPS), reason="sample clips not on this machine"
)


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


@pytest.fixture(scope="module")
def scan_dir(tmp_path_factory):
    from video_scan import ingest

    root = tmp_path_factory.mktemp("scans")
    return ingest(CLIPS, spacing_m=5.0, scans_root=root)


def test_manifest_and_frames_exist(scan_dir):
    m = read_manifest(scan_dir)
    assert m is not None
    assert m["settings"]["frame_spacing_m"] == 5.0
    assert len(m["frames"]) > 100  # ~2 min of moving 40 km/h footage at 5 m
    for fr in m["frames"]:
        assert (scan_dir / "frames" / fr["file"]).exists()


def test_second_clip_contiguous(scan_dir):
    m = read_manifest(scan_dir)
    assert [c["order"] for c in m["clips"]] == [0, 1]
    assert m["clips"][0]["contiguous_with_prev"] is False
    assert m["clips"][1]["contiguous_with_prev"] is True


def test_frame_spacing_is_5m(scan_dir):
    frames = read_manifest(scan_dir)["frames"]
    gaps = [
        haversine_m(a["lat"], a["lon"], b["lat"], b["lon"])
        for a, b in itertools.pairwise(frames)
    ]
    ok = [g for g in gaps if 4.0 <= g <= 6.0]
    # 1 Hz speed quantization + GPS jitter: >=80% of gaps within +/-1 m
    assert len(ok) / len(gaps) >= 0.80, f"only {len(ok)}/{len(gaps)} gaps in range"


def test_longitude_mostly_from_osd(scan_dir):
    frames = read_manifest(scan_dir)["frames"]
    rate = sum(f["lon_source"] == "osd" for f in frames) / len(frames)
    assert rate >= 0.90
    assert all(f["lon"] is not None for f in frames)


def test_progress_marked_ingested(scan_dir):
    assert read_progress(scan_dir)["status"] == "ingested"
