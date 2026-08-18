"""Integration tests for ffmpeg frame/OSD-strip extraction (need a sample clip)."""

import sys
from pathlib import Path

import cv2
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.video.sampling import extract_frames, extract_osd_strips

SAMPLES = Path(__file__).resolve().parents[2] / "dashcam-samples"
CLIP = SAMPLES / "CH1-20260815-072223.TS"

pytestmark = pytest.mark.skipif(
    not CLIP.exists(), reason="sample clip not on this machine"
)


def test_extract_frames_at_times(tmp_path):
    paths = extract_frames(CLIP, [10.0, 30.0, 50.0], tmp_path, quality=85)
    assert len(paths) == 3
    assert [p.name for p in paths] == ["f00000.jpg", "f00001.jpg", "f00002.jpg"]
    for p in paths:
        img = cv2.imread(str(p))
        assert img is not None
        assert img.shape == (1440, 2560, 3)


def test_extract_osd_strips(tmp_path):
    n = extract_osd_strips(CLIP, tmp_path)
    assert 55 <= n <= 65
    strips = sorted(tmp_path.glob("*.jpg"))
    assert len(strips) == n
    img = cv2.imread(str(strips[0]))
    assert img is not None
    assert img.shape == (70, 1400, 3)
