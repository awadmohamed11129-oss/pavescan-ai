"""Tests for hood auto-calibration (persistent-edge hood line detection)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detection.hood_calibration import (
    MIN_FRAMES,
    estimate_hood_mask,
    hood_mask_for_batch,
)

H, W = 360, 640
RNG = np.random.default_rng(7)


def hood_band(height, width):
    """Hood texture with strong constant horizontal structure (contour bands)."""
    rows = np.arange(height)[:, None]
    band = np.where((rows // 4) % 2 == 0, 40, 200).astype(np.uint8)
    return np.repeat(band, width, axis=1)


def driving_frames(n=10, hood_top=0.7):
    """Synthetic clip: moving scenery above a fixed, textured hood band."""
    hood_y = int(H * hood_top)
    hood = hood_band(H - hood_y, W)
    frames = []
    for _ in range(n):
        scenery = RNG.integers(0, 255, (hood_y, W), dtype=np.uint8)
        frame = np.vstack([scenery, hood])
        frames.append(np.stack([frame] * 3, axis=-1))
    return frames


def test_hood_detected_on_driving_frames():
    frames = driving_frames()
    mask = estimate_hood_mask(frames)
    assert mask is not None
    hood_y = int(H * 0.7)
    # Hood interior must be masked, scenery well above the line must not be.
    assert mask[hood_y + 20 :, :].mean() > 200
    assert mask[: hood_y - 30, :].mean() < 10


def test_too_few_frames_yields_none():
    frames = driving_frames(n=MIN_FRAMES - 1)
    assert estimate_hood_mask(frames) is None


def test_parked_static_scene_yields_none():
    """Fully static scene: persistent edges everywhere → untrustworthy."""
    still = RNG.integers(0, 255, (H, W), dtype=np.uint8)
    frames = [np.stack([still] * 3, axis=-1).copy() for _ in range(10)]
    assert estimate_hood_mask(frames) is None


def test_all_moving_scene_yields_none():
    frames = [
        np.stack([RNG.integers(0, 255, (H, W), dtype=np.uint8)] * 3, axis=-1)
        for _ in range(10)
    ]
    assert estimate_hood_mask(frames) is None


def test_static_sky_without_hood_yields_none():
    """A static smooth top region (sky) with moving bottom must not become a hood."""
    sky = np.full((int(H * 0.3), W), 200, dtype=np.uint8)
    frames = []
    for _ in range(10):
        ground = RNG.integers(0, 255, (H - sky.shape[0], W), dtype=np.uint8)
        frame = np.vstack([sky, ground])
        frames.append(np.stack([frame] * 3, axis=-1))
    assert estimate_hood_mask(frames) is None


def test_hood_height_capped():
    """Even a huge static bottom region can't exceed the sanity cap."""
    frames = driving_frames(hood_top=0.4)  # 60% of frame is "hood"
    mask = estimate_hood_mask(frames)
    if mask is not None:
        covered_rows = (mask > 0).any(axis=1).sum()
        # Cap 45% + 2% reflection margin, at analysis resolution granularity.
        assert covered_rows <= int(0.49 * H)


def test_batch_mixed_resolutions_yields_none():
    frames = driving_frames(n=6)
    small = np.zeros((H // 2, W // 2, 3), dtype=np.uint8)
    assert hood_mask_for_batch(frames[:5] + [small]) is None


def test_batch_of_driving_frames_works():
    frames = driving_frames(n=8)
    assert hood_mask_for_batch(frames) is not None
