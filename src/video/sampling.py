"""Distance-based frame planning: 1 Hz GPS speed -> frame timestamps every N meters.

The industry samples road video by distance, not time (vialytics: 4 m,
RoadBotics: 3 m stretches) — time-based sampling over-samples at red lights
and under-samples at speed. Speed is integrated on the decode frame grid;
a frame is planned each time cumulative distance crosses a spacing multiple,
so a stopped car plans no frames at all.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

from src.video.gps import GpsFix

DEFAULT_SPACING_M = 5.0
CLIP_FPS = 25.0
# Burned-in GPS/clock text strip location on the 2560x1440 frame.
OSD_CROP = "1400:70:0:1370"
# Fixes are 1 Hz but clips run ~60.2 s; carry the last known speed this long.
TRACK_TAIL_S = 1.0


@dataclass
class FramePlan:
    clip_index: int
    media_t: float  # seconds into the clip, on the 1/fps grid
    cum_dist_m: float  # distance from scan start
    lat: float
    lon: float | None
    speed_kmh: float


def _at(track: list[GpsFix], t: float) -> GpsFix:
    """Piecewise-linear interpolation between the 1 Hz fixes at media time t."""
    i0 = min(int(t), len(track) - 1)
    a = track[i0]
    if i0 + 1 >= len(track):
        return a
    b = track[i0 + 1]
    frac = (t - a.t) / (b.t - a.t)
    frac = min(max(frac, 0.0), 1.0)
    lon = None
    if a.lon is not None and b.lon is not None:
        lon = a.lon + frac * (b.lon - a.lon)
    return GpsFix(
        t=t,
        lat=a.lat + frac * (b.lat - a.lat),
        lon=lon,
        speed_kmh=a.speed_kmh + frac * (b.speed_kmh - a.speed_kmh),
        clock=a.clock,
    )


def plan_frames(
    tracks: list[list[GpsFix]],
    spacing_m: float = DEFAULT_SPACING_M,
    fps: float = CLIP_FPS,
    contiguous: list[bool] | None = None,
) -> list[FramePlan]:
    """Plan one frame per `spacing_m` meters of travel across a clip sequence.

    tracks: one GPS track per clip, in drive order. contiguous[i] says clip i
    directly follows clip i-1 (default: all contiguous); a gap restarts the
    spacing grid but the cumulative distance keeps rising.
    """
    plans: list[FramePlan] = []
    cum = 0.0
    next_thresh = spacing_m
    dt = 1.0 / fps
    for clip_index, track in enumerate(tracks):
        if not track:
            continue
        if contiguous is not None and not contiguous[clip_index]:
            next_thresh = cum + spacing_m
        n_steps = int((track[-1].t + TRACK_TAIL_S) * fps)
        for n in range(1, n_steps + 1):
            t = n * dt
            mid = _at(track, t - dt / 2)
            cum += (mid.speed_kmh / 3.6) * dt
            if cum >= next_thresh:
                fix = _at(track, t)
                plans.append(
                    FramePlan(
                        clip_index=clip_index,
                        media_t=round(t, 6),
                        cum_dist_m=cum,
                        lat=fix.lat,
                        lon=fix.lon,
                        speed_kmh=fix.speed_kmh,
                    )
                )
                next_thresh += spacing_m
    return plans


def extract_frames(
    clip: Path | str,
    media_times: list[float],
    out_dir: Path | str,
    quality: int = 85,
    fps: float = CLIP_FPS,
    start_index: int = 0,
) -> list[Path]:
    """Extract full-res JPEG frames at the given media times via one
    sequential decode pass (no seeking — HEVC .TS seek is unreliable, and
    ffmpeg's select-expression parser can't take hundreds of terms).
    Returns paths named f{start_index:05d}.jpg onward, in media_times order;
    an entry is None when the stream ended before its time (GPS tracks can
    outlast the decodable video by ~1 s, and corrupt clips end early), so
    misses are always a suffix and the numbering stays contiguous."""
    import cv2

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted: dict[int, list[int]] = {}
    for i, t in enumerate(media_times):
        wanted.setdefault(round(t * fps), []).append(i)
    cap = cv2.VideoCapture(str(clip))
    if not cap.isOpened():
        raise RuntimeError(f"{clip}: cannot open for decoding")
    paths: list[Path | None] = [None] * len(media_times)
    try:
        n = 0
        remaining = len(wanted)
        while remaining:
            ok, frame = cap.read()
            if not ok:
                break
            if n in wanted:
                for i in wanted[n]:
                    dst = out_dir / f"f{start_index + i:05d}.jpg"
                    cv2.imwrite(str(dst), frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
                    paths[i] = dst
                remaining -= 1
            n += 1
    finally:
        cap.release()
    return paths


def extract_osd_strips(clip: Path | str, out_dir: Path | str) -> int:
    """Extract the 1 Hz burned-in OSD text strip; file NNN.jpg = media second NNN."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(clip),
            "-vf",
            f"fps=1,crop={OSD_CROP}",
            "-q:v",
            "2",
            "-start_number",
            "0",
            str(out_dir / "%03d.jpg"),
        ],
        capture_output=True,
        check=True,
    )
    return len(list(out_dir.glob("[0-9][0-9][0-9].jpg")))
