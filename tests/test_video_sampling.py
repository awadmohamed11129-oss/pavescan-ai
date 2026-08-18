"""Tests for distance-based frame sampling from 1 Hz GPS speed."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import itertools

from src.video.gps import GpsFix
from src.video.sampling import plan_frames


def track(speeds_kmh, lat0=43.7660, dlat=0.00001, lon=None):
    """1 Hz track with the given per-second speeds."""
    return [
        GpsFix(
            t=float(i),
            lat=lat0 + i * dlat,
            lon=lon,
            speed_kmh=s,
            clock=f"01:00:{i % 60:02d}",
        )
        for i, s in enumerate(speeds_kmh)
    ]


def test_constant_speed_spacing():
    # 36 km/h = 10 m/s for 60 s -> 600 m -> thresholds every 5 m -> ~119 frames
    plans = plan_frames([track([36.0] * 60)], spacing_m=5.0)
    assert 115 <= len(plans) <= 121
    # first crossing of 5 m happens ~0.5 s in
    assert plans[0].media_t == pytest.approx(0.5, abs=0.1)
    # media_t snapped to the 25 fps grid
    for p in plans:
        assert (p.media_t / 0.04) == pytest.approx(round(p.media_t / 0.04), abs=1e-6)
    # consecutive planned frames are ~5 m apart
    gaps = [b.cum_dist_m - a.cum_dist_m for a, b in itertools.pairwise(plans)]
    assert all(4.0 <= g <= 6.0 for g in gaps)


def test_stopped_car_yields_no_frames():
    assert plan_frames([track([0.0] * 60)], spacing_m=5.0) == []


def test_no_frames_during_mid_drive_stop():
    speeds = [36.0] * 10 + [0.0] * 20 + [36.0] * 10
    plans = plan_frames([track(speeds)], spacing_m=5.0)
    assert plans, "moving segments must produce frames"
    # no frame lands inside the stopped window (allow 1 s edge tolerance)
    assert not [p for p in plans if 11.0 < p.media_t < 29.0]


def test_latitude_interpolated_lon_none_passthrough():
    plans = plan_frames([track([36.0] * 60)], spacing_m=5.0)
    p = plans[10]
    # lat interpolates between the 1 Hz fixes around media_t
    lo = 43.7660 + int(p.media_t) * 0.00001
    hi = 43.7660 + (int(p.media_t) + 1) * 0.00001
    assert lo <= p.lat <= hi
    assert p.lon is None


def test_contiguous_clips_continue_distance_grid():
    one = plan_frames([track([36.0] * 60)], spacing_m=5.0)
    two = plan_frames([track([36.0] * 60), track([36.0] * 60)], spacing_m=5.0)
    # second clip continues the integral: ~double the frames, clip_index advances
    assert len(two) == pytest.approx(2 * len(one), abs=3)
    assert {p.clip_index for p in two} == {0, 1}
    # cumulative distance keeps rising across the boundary
    dists = [p.cum_dist_m for p in two]
    assert dists == sorted(dists)
    boundary_gaps = [b.cum_dist_m - a.cum_dist_m for a, b in itertools.pairwise(two)]
    assert all(g <= 6.0 for g in boundary_gaps)


def test_empty_track_skipped():
    plans = plan_frames([[], track([36.0] * 60)], spacing_m=5.0)
    assert plans
    assert {p.clip_index for p in plans} == {1}
