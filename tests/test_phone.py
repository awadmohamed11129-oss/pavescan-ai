"""iPhone recordings: planted bumps and swerves must come back, nothing else."""

import zipfile

import cv2
import numpy as np
import pandas as pd
import pytest

from scripts import phone_bumps, video_scan
from src.video import scan_store
from src.video.phone import (
    build_phone_track,
    detect_bumps,
    detect_swerves,
    load_recording,
    roughness_by_distance,
)

T0 = 1_790_000_000.0
BUMPS = (20.0, 41.0, 70.0)
SWERVES = (30.0, 85.0)
CORNER = 55.0
FLAT = np.eye(3)


def _tilt():
    a, b = np.radians(25), np.radians(-12)
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    return rx @ ry


def _pulse(t, at, width):
    return np.exp(-0.5 * ((t - at) / width) ** 2)


def _write(folder, *, rot=FLAT, sign=1.0, video=False):
    """120 s at 50 km/h: 3 bumps, 2 swerves, one 90 degree corner, one stop."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    t = np.arange(0, 120, 0.01)
    speed = np.interp(t, [0, 92, 95, 105, 108, 120], [13.9, 13.9, 0, 0, 13.9, 13.9])
    up = rng.normal(0, 0.35, len(t)) * (speed > 1)
    for at in BUMPS:
        up += 9 * _pulse(t, at, 0.02) - 6 * _pulse(t, at + 0.08, 0.03)
    up += 12 * _pulse(t, 100.0, 0.02)  # door slam while stopped: not a road bump
    yaw = rng.normal(0, 0.01, len(t))
    for at in SWERVES:
        yaw += 0.2 * _pulse(t, at, 0.3) - 0.2 * _pulse(t, at + 1.2, 0.3)
    yaw += (np.pi / 2) * _pulse(t, CORNER, 1.0) / (np.sqrt(2 * np.pi) * 1.0)
    zero = np.zeros_like(t)
    sideways = rng.normal(0, 0.5, len(t))

    def save(name, vec, times=t):
        v = sign * (vec @ rot.T)
        pd.DataFrame(
            {
                "time": ((T0 + times) * 1e9).astype("int64"),
                "seconds_elapsed": times,
                "z": v[:, 2],
                "y": v[:, 1],
                "x": v[:, 0],
            }
        ).to_csv(folder / name, index=False)

    save("Accelerometer.csv", np.column_stack([sideways, zero, up]))
    save("Gravity.csv", np.column_stack([zero, zero, zero - 9.80665]))
    save("Gyroscope.csv", np.column_stack([zero, zero, yaw]))
    s = np.arange(0, 120, 1.0)
    dist = np.interp(s, t, np.cumsum(speed) * 0.01)
    v = np.interp(s, t, speed)
    v[3] = -1  # the app writes a negative speed when it has none
    pd.DataFrame(
        {
            "time": ((T0 + s) * 1e9).astype("int64"),
            "seconds_elapsed": s,
            "longitude": -79.2 + 0 * s,
            "latitude": 43.8 + dist / 111_320,
            "speed": v,
            "horizontalAccuracy": 5.0,
        }
    ).to_csv(folder / "Location.csv", index=False)
    if video:
        (folder / "Camera").mkdir(exist_ok=True)
        # video starts 2 s after the sensors
        name = folder / "Camera" / f"{int((T0 + 2) * 1000)}.mp4"
        out = cv2.VideoWriter(str(name), cv2.VideoWriter.fourcc(*"mp4v"), 10, (160, 90))
        for n in range(300):
            out.write(np.full((90, 160, 3), n % 250, np.uint8))
        out.release()
    return folder


def _times(events):
    return [e["epoch_s"] - T0 for e in events]


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["ios", "flipped"])
@pytest.mark.parametrize("rot", [FLAT, _tilt()], ids=["flat", "tilted"])
def test_finds_exactly_the_planted_events(tmp_path, rot, sign):
    rec = load_recording(_write(tmp_path / "r", rot=rot, sign=sign))
    assert _times(detect_bumps(rec)) == pytest.approx(BUMPS, abs=0.15)
    # the corner at 55 s and the stop must not show up
    assert _times(detect_swerves(rec)) == pytest.approx(SWERVES, abs=0.4)


def test_track_runs_on_video_time(tmp_path):
    rec = load_recording(_write(tmp_path / "r", video=True))
    track = build_phone_track(rec)
    assert [f.t for f in track[:3]] == [0.0, 1.0, 2.0]
    # 2 s of driving at 13.9 m/s happened before the first frame
    assert (track[0].lat - 43.8) * 111_320 == pytest.approx(27.8, abs=1.0)
    assert track[1].speed_kmh == pytest.approx(50, abs=0.5)  # the -1 was ignored
    assert detect_bumps(rec)[0]["video_s"] == pytest.approx(18.0, abs=0.15)


def test_roughness_skips_the_stop(tmp_path):
    rows = roughness_by_distance(load_recording(_write(tmp_path / "r")))
    assert len(rows) == pytest.approx(15, abs=1)
    assert all(r["speed_kmh"] >= 15 for r in rows)
    bumpy = {int(13.9 * b // 100) * 100 for b in BUMPS}
    worst = {r["from_m"] for r in sorted(rows, key=lambda r: -r["roughness"])[:3]}
    assert worst == bumpy


def test_missing_sensor_is_named(tmp_path):
    folder = _write(tmp_path / "r")
    (folder / "Gyroscope.csv").unlink()
    with pytest.raises(FileNotFoundError, match="Gyroscope.csv"):
        load_recording(folder)


def test_zip_cannot_write_outside_its_folder(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("../evil.txt", "x")
    with pytest.raises(ValueError, match="unsafe path"):
        load_recording(bad, tmp_path / "out")
    assert not (tmp_path / "evil.txt").exists()


def _zip(tmp_path):
    folder = _write(tmp_path / "drive", video=True)
    path = tmp_path / "drive.zip"
    with zipfile.ZipFile(path, "w") as z:
        for f in folder.rglob("*"):
            if f.is_file():
                z.write(f, f"drive/{f.relative_to(folder).as_posix()}")
    return path


def test_report_page_from_a_zip(tmp_path):
    out = tmp_path / "report"
    assert phone_bumps.main([str(_zip(tmp_path)), "--out", str(out)]) == 0
    events = pd.read_csv(out / "events.csv")
    assert list(events["kind"]).count("bump") == 3
    # the still is the road one second before the hit: 17 s in = frame 170
    still = cv2.imread(str(out / events["still"][0]))
    assert still.mean() == pytest.approx(170, abs=4)
    assert "3 bumps, 2 swerves" in (out / "index.html").read_text(encoding="utf-8")


def test_phone_recording_becomes_a_normal_scan(tmp_path):
    scan = video_scan.ingest_phone(_zip(tmp_path), scans_root=tmp_path / "scans")
    manifest = scan_store.read_manifest(scan)
    assert manifest["settings"]["gps_source"] == "phone"
    # 30 s of video at 13.9 m/s, one frame every 5 m
    assert len(manifest["frames"]) == pytest.approx(83, abs=3)
    # each picture must be the one taken at its own GPS time (10 fps source)
    for f in manifest["frames"][::20]:
        shade = cv2.imread(str(scan / "frames" / f["file"])).mean()
        assert shade == pytest.approx((f["media_t"] * 10) % 250, abs=5)
