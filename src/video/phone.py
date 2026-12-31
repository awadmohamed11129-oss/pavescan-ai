"""Read an iPhone drive recorded with the Sensor Logger app.

One recording holds the windshield video, the phone's motion sensors and GPS,
all stamped on the same clock. This module turns it into:

- a GPS track on the video's own timeline, so the normal scan can use it
- bumps: what the wheels actually hit
- swerves: what the driver steered around. A bump sensor never feels a
  pothole the driver avoids, but a quick there-and-back turn gives it away.
- a roughness number per stretch of road (NOT IRI; it depends on this car,
  this mount and the speed)

Format reference: github.com/tszheichoi/awesome-sensor-logger (UNITS.md,
VIDEO.md). Everything vertical is measured along gravity, so the phone can sit
at any tilt, and flipping the sign of every axis changes nothing.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

from src.video.gps import GpsFix

RATE_HZ = 100.0
# Wheel hits live here; below is hills and braking, above is mount buzz.
BUMP_BAND_HZ = (1.0, 20.0)
# Tuned 2026-12-31 on the odd-numbered half of RoadSens-4M (94 real windshield
# drives from this same app, bumps marked by hand) and checked on the other half.
# Drivers slow right down for bumps, so a high speed limit hides the real ones.
BUMP_MIN_KMH = 5.0
BUMP_SIGMAS = 5.0  # how far above this drive's own normal shake
BUMP_FLOOR = 1.5  # m/s2; on glass-smooth road the sigma line gets silly
BUMP_GAP_S = 0.5  # front and rear wheels over one hole = one bump
SWERVE_MIN_KMH = 20.0
SWERVE_RATE = 0.08  # rad/s, about 5 degrees per second each way
SWERVE_PAIR_S = 2.5  # out and back within this
SWERVE_NET_RAD = 0.10  # more heading change than this is a corner
SWERVE_GAP_S = 3.0
_NEEDED = ("Accelerometer.csv", "Gravity.csv", "Gyroscope.csv", "Location.csv")


@dataclass
class PhoneRecording:
    t: np.ndarray  # epoch seconds, even RATE_HZ grid
    vertical: np.ndarray  # m/s2 along gravity, band-passed
    turn_rate: np.ndarray  # rad/s around gravity, smoothed
    speed_kmh: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    video: Path | None
    video_start: float | None  # epoch seconds of the first video frame


def _open(path: Path, work_dir: Path | None) -> Path:
    """Folder holding the CSVs. Zips are unpacked into work_dir first."""
    root = path
    if path.suffix.lower() == ".zip":
        root = (work_dir or path.with_suffix("")).resolve()
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if not (root / name).resolve().is_relative_to(root):
                    raise ValueError(f"unsafe path in zip: {name}")
            root.mkdir(parents=True, exist_ok=True)
            z.extractall(root)
    hits = sorted(root.glob("Location.csv")) + sorted(root.glob("*/Location.csv"))
    folder = hits[0].parent if hits else root
    missing = [n for n in _NEEDED if not (folder / n).exists()]
    if missing:
        raise FileNotFoundError(
            f"{path.name} is missing {', '.join(missing)}. "
            "Turn those sensors on in Sensor Logger and record again."
        )
    return folder


def _xyz(csv: Path, t: np.ndarray) -> np.ndarray:
    df = pd.read_csv(csv).dropna(subset=["time", "x", "y", "z"]).sort_values("time")
    src = df["time"].to_numpy(float) / 1e9
    return np.column_stack([np.interp(t, src, df[a].to_numpy(float)) for a in "xyz"])


def load_recording(
    path: Path | str, work_dir: Path | str | None = None
) -> PhoneRecording:
    folder = _open(Path(path), Path(work_dir) if work_dir else None)
    span = pd.read_csv(folder / "Accelerometer.csv")["time"].to_numpy(float) / 1e9
    if len(span) < 2 or span.max() - span.min() < 5:
        raise ValueError("recording is too short (under 5 seconds)")
    t = np.arange(span.min(), span.max(), 1 / RATE_HZ)

    loc = pd.read_csv(folder / "Location.csv").sort_values("time")
    if "horizontalAccuracy" in loc:
        loc = loc[loc["horizontalAccuracy"].between(0, 50)]
    good_speed = loc[loc["speed"] >= 0]
    if len(loc) < 2 or len(good_speed) < 2:
        raise ValueError("no usable GPS in this recording")
    loc_t = loc["time"].to_numpy(float) / 1e9

    gravity = _xyz(folder / "Gravity.csv", t)
    norm = np.linalg.norm(gravity, axis=1, keepdims=True)
    if norm.min() < 1.0:
        raise ValueError("Gravity.csv has empty readings")
    down = gravity / norm
    raw_vertical = np.sum(_xyz(folder / "Accelerometer.csv", t) * down, axis=1)
    raw_turn = np.sum(_xyz(folder / "Gyroscope.csv", t) * down, axis=1)
    band = butter(3, BUMP_BAND_HZ, "bandpass", fs=RATE_HZ, output="sos")
    smooth = butter(2, 2.0, "lowpass", fs=RATE_HZ, output="sos")

    videos = sorted(folder.glob("Camera/*.mp4"), key=lambda p: p.stat().st_size)
    video = videos[-1] if videos else None
    return PhoneRecording(
        t=t,
        vertical=sosfiltfilt(band, raw_vertical),
        turn_rate=sosfiltfilt(smooth, raw_turn),
        speed_kmh=3.6
        * np.interp(t, good_speed["time"].to_numpy(float) / 1e9, good_speed["speed"]),
        lat=np.interp(t, loc_t, loc["latitude"]),
        lon=np.interp(t, loc_t, loc["longitude"]),
        video=video,
        # the filename IS the epoch time of the first frame, in milliseconds
        video_start=int(video.stem) / 1000 if video else None,
    )


def build_phone_track(rec: PhoneRecording) -> list[GpsFix]:
    """One fix per second of VIDEO time, as sampling.plan_frames expects."""
    start = rec.video_start if rec.video_start is not None else rec.t[0]
    seconds = np.arange(0, int(rec.t[-1] - start) + 1)
    at = start + seconds
    lat, lon, speed = (
        np.interp(at, rec.t, v) for v in (rec.lat, rec.lon, rec.speed_kmh)
    )
    return [
        GpsFix(
            t=float(s),
            lat=float(lat[i]),
            lon=float(lon[i]),
            speed_kmh=float(speed[i]),
            clock="",
            lon_source="phone",
        )
        for i, s in enumerate(seconds)
    ]


def _event(rec: PhoneRecording, i: int, kind: str, strength: float) -> dict:
    return {
        "kind": kind,
        "epoch_s": round(float(rec.t[i]), 3),
        "video_s": (
            round(float(rec.t[i] - rec.video_start), 2)
            if rec.video_start is not None
            else None
        ),
        "lat": round(float(rec.lat[i]), 6),
        "lon": round(float(rec.lon[i]), 6),
        "speed_kmh": round(float(rec.speed_kmh[i]), 1),
        "strength": round(float(strength), 2),
    }


def detect_bumps(rec: PhoneRecording) -> list[dict]:
    """Jolts that stand out from this drive's own normal shaking (m/s2)."""
    moving = rec.speed_kmh >= BUMP_MIN_KMH
    if not moving.any():
        return []
    shake = np.where(moving, np.abs(rec.vertical), 0.0)
    sigma = 1.4826 * np.median(shake[moving])
    peaks, _ = find_peaks(
        shake,
        height=max(BUMP_FLOOR, BUMP_SIGMAS * sigma),
        distance=int(BUMP_GAP_S * RATE_HZ),
    )
    return [_event(rec, i, "bump", shake[i]) for i in peaks]


def detect_swerves(rec: PhoneRecording) -> list[dict]:
    """Quick turn one way then back, ending on the same heading (rad/s).

    A fast lane change looks the same, so treat these as places to look at,
    not as confirmed potholes.
    """
    rate = rec.turn_rate
    peaks, _ = find_peaks(np.abs(rate), height=SWERVE_RATE, distance=int(0.3 * RATE_HZ))
    pad = int(1.0 * RATE_HZ)
    events, last = [], -np.inf
    for a, b in pairwise(peaks):
        if rate[a] * rate[b] >= 0 or (b - a) / RATE_HZ > SWERVE_PAIR_S:
            continue
        if min(rec.speed_kmh[a], rec.speed_kmh[b]) < SWERVE_MIN_KMH:
            continue
        # Net heading over the whole manoeuvre: out-and-back cancels, a
        # corner does not. Two seconds of tail lets a third lobe finish.
        window = rate[max(0, a - pad) : b + 2 * pad]
        if abs(window.sum()) / RATE_HZ > SWERVE_NET_RAD:
            continue
        if rec.t[a] - last < SWERVE_GAP_S:
            continue
        events.append(_event(rec, a, "swerve", max(abs(rate[a]), abs(rate[b]))))
        last = rec.t[b]
    return events


def roughness_by_distance(rec: PhoneRecording, step_m: float = 100.0) -> list[dict]:
    """RMS vertical shake per step_m of road, skipping crawling traffic."""
    dist = np.cumsum(rec.speed_kmh / 3.6) / RATE_HZ
    moving = rec.speed_kmh >= BUMP_MIN_KMH
    bucket = (dist // step_m).astype(int)
    rows = []
    for k in range(bucket[-1] + 1):
        inside = np.flatnonzero((bucket == k) & moving)
        if len(inside) < RATE_HZ:  # under a second of moving data says nothing
            continue
        mid = inside[len(inside) // 2]
        rows.append(
            {
                "from_m": round(k * step_m),
                "lat": round(float(rec.lat[mid]), 6),
                "lon": round(float(rec.lon[mid]), 6),
                "speed_kmh": round(float(rec.speed_kmh[inside].mean()), 1),
                "roughness": round(
                    float(np.sqrt(np.mean(rec.vertical[inside] ** 2))), 3
                ),
            }
        )
    return rows
