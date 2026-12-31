"""PaveScan video scan pipeline — headless CLI (also what the UI launches).

Usage:
  python scripts/video_scan.py ingest <clip.TS ...> [--spacing 5.0] [--scans-root DIR] [--scan-dir DIR]
  python scripts/video_scan.py detect <scan_id_or_path> [--merge-radius 2.5] [--scans-root DIR]
  python scripts/video_scan.py run <clip.TS ...> [--spacing 5.0] [--merge-radius 2.5] [--scans-root DIR] [--scan-dir DIR]
  python scripts/video_scan.py phone <recording.zip> [--spacing 5.0] [--scans-root DIR]
  python scripts/video_scan.py list [--scans-root DIR]

--scan-dir = ingest in place (clips already inside <DIR>/clips, e.g. streamed
there by the upload UI); without it a new scan dir is created and clips copied.

ingest: clips (sorted by filename timestamp) -> one scan dir with GPS+OSD
tracks, distance-sampled JPEG frames and manifest.json.
detect: ensemble + road gating per frame -> detections.jsonl (resumable),
then GPS dedup -> results.json. run = ingest + detect.
phone: same as run, for an iPhone drive exported from the Sensor Logger app.
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.video import scan_store
from src.video.gps import GpsFix, build_track
from src.video.phone import build_phone_track, load_recording
from src.video.sampling import CLIP_FPS, extract_frames, plan_frames

# Clips are ~60.224 s; filename timestamps this far apart mean one
# continuous recording.
CONTIGUOUS_GAP_S = (55.0, 65.0)


def _lon_source_at(track: list[GpsFix], t: float) -> str:
    """Source of the fix that dominates the frame's interpolated longitude."""
    if not track:
        return "none"
    nearest = min(track, key=lambda f: abs(f.t - t))
    return nearest.lon_source


def ingest(
    clip_paths,
    spacing_m: float = 5.0,
    scans_root=None,
    scan_dir=None,
    phone_track: list[GpsFix] | None = None,
) -> Path:
    clips = sorted((Path(p) for p in clip_paths), key=lambda p: p.name)
    if scan_dir is None:
        scan_dir = scan_store.new_scan_dir(clips[0].name, scans_root)
    else:
        # in-place mode (UI upload / retry): clips already live in the scan dir
        scan_dir = Path(scan_dir)
    clips_dir = scan_dir / "clips"
    clips_dir.mkdir(exist_ok=True)

    tracks: list[list[GpsFix]] = []
    clip_meta = []
    prev_time = None
    for i, src in enumerate(clips):
        scan_store.write_progress(
            scan_dir, "ingesting", i, len(clips), f"GPS + OSD: {src.name}"
        )
        clip = clips_dir / src.name
        if src.resolve() != clip.resolve():
            shutil.copy2(src, clip)
        track = phone_track or build_track(clip, scan_dir / "osd" / f"clip{i:02d}")
        tracks.append(track)
        t = scan_store.clip_start_time(src.name)
        contiguous = (
            prev_time is not None
            and t is not None
            and CONTIGUOUS_GAP_S[0]
            <= (t - prev_time).total_seconds()
            <= CONTIGUOUS_GAP_S[1]
        )
        clip_meta.append(
            {
                "name": src.name,
                "order": i,
                "n_gps_records": len(track),
                "contiguous_with_prev": contiguous,
            }
        )
        prev_time = t

    plans = plan_frames(
        tracks, spacing_m, contiguous=[c["contiguous_with_prev"] for c in clip_meta]
    )
    frames_dir = scan_dir / "frames"
    frame_entries = []
    idx = 0
    for i, clip_info in enumerate(clip_meta):
        clip_plans = [p for p in plans if p.clip_index == i]
        if not clip_plans:
            continue
        scan_store.write_progress(
            scan_dir,
            "ingesting",
            i,
            len(clips),
            f"frames: {clip_info['name']} ({len(clip_plans)})",
        )
        paths = extract_frames(
            clips_dir / clip_info["name"],
            [p.media_t for p in clip_plans],
            frames_dir,
            start_index=idx,
        )
        decoded = [
            (plan, path) for plan, path in zip(clip_plans, paths) if path is not None
        ]
        if len(decoded) < len(clip_plans):
            print(
                f"warning: {clip_info['name']}: dropped "
                f"{len(clip_plans) - len(decoded)} frames beyond decodable stream"
            )
        for plan, path in decoded:
            frame_entries.append(
                {
                    "file": path.name,
                    "clip": i,
                    "media_t": plan.media_t,
                    "lat": plan.lat,
                    "lon": plan.lon,
                    "speed_kmh": round(plan.speed_kmh, 1),
                    "cum_dist_m": round(plan.cum_dist_m, 2),
                    "lon_source": _lon_source_at(tracks[i], plan.media_t),
                }
            )
            idx += 1

    scan_store.write_manifest(
        scan_dir,
        {
            "scan_id": scan_dir.name,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "settings": {
                "frame_spacing_m": spacing_m,
                "jpeg_quality": 85,
                "gps_source": "phone" if phone_track else "ligo+osd",
                "model_version": "auto",
            },
            "clips": clip_meta,
            "frames": frame_entries,
        },
    )
    scan_store.write_progress(
        scan_dir, "ingested", len(clips), len(clips), f"{len(frame_entries)} frames"
    )
    osd_rate = (
        (sum(f["lon_source"] == "osd" for f in frame_entries) / len(frame_entries))
        if frame_entries
        else 0.0
    )
    print(
        f"{scan_dir.name}: {len(clips)} clips -> {len(frame_entries)} frames "
        f"({spacing_m} m spacing), lon from OSD {osd_rate:.0%}"
    )
    return scan_dir


def ingest_phone(recording, spacing_m: float = 5.0, scans_root=None) -> Path:
    """Ingest a Sensor Logger zip or folder (video + GPS from the phone)."""
    with tempfile.TemporaryDirectory() as tmp:
        rec = load_recording(recording, Path(tmp) / "recording")
        if rec.video is None:
            raise FileNotFoundError(
                "no video in this recording. Turn on Camera, Video mode."
            )
        # Phone video has a variable frame rate and extract_frames counts
        # frames, so put it on the steady grid the rest of the scan assumes.
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(rec.video_start))
        clip = Path(tmp) / f"PHONE-{stamp}.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(rec.video), "-an"]
            + ["-vf", f"fps={CLIP_FPS:g}", "-crf", "16", str(clip)],
            check=True,
        )
        return ingest([clip], spacing_m, scans_root, phone_track=build_phone_track(rec))


def _resolve_scan(scan: str, scans_root=None) -> Path:
    """Accept a scan dir path or a scan id under scans_root."""
    p = Path(scan)
    if p.is_dir():
        return p
    root = Path(scans_root) if scans_root else scan_store.DEFAULT_SCANS_ROOT
    candidate = root / scan
    if candidate.is_dir():
        return candidate
    sys.exit(f"scan not found: {scan}")


def detect(scan: str, merge_radius_m: float = 2.5, scans_root=None) -> Path:
    from src.video import pipeline  # lazy: keeps ingest/list free of torch

    scan_dir = _resolve_scan(scan, scans_root)
    pipeline.run_scan(scan_dir, merge_radius_m=merge_radius_m)
    return scan_dir


def cmd_list(scans_root=None) -> None:
    rows = scan_store.list_scans(scans_root)
    if not rows:
        print("no scans")
        return
    for r in rows:
        print(f"{r['scan_id']}  {r['status']}  {r['done']}/{r['total']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ing = sub.add_parser("ingest", help="clips -> frames + manifest")
    ing.add_argument("clips", nargs="+")
    ing.add_argument("--spacing", type=float, default=5.0)
    ing.add_argument("--scans-root", default=None)
    ing.add_argument("--scan-dir", default=None, help="ingest in place here")
    det = sub.add_parser("detect", help="detection + dedup on an ingested scan")
    det.add_argument("scan")
    det.add_argument("--merge-radius", type=float, default=2.5)
    det.add_argument("--scans-root", default=None)
    both = sub.add_parser("run", help="ingest + detect")
    both.add_argument("clips", nargs="+")
    both.add_argument("--spacing", type=float, default=5.0)
    both.add_argument("--merge-radius", type=float, default=2.5)
    both.add_argument("--scans-root", default=None)
    both.add_argument("--scan-dir", default=None, help="ingest in place here")
    pho = sub.add_parser("phone", help="iPhone Sensor Logger zip -> scan")
    pho.add_argument("recording")
    pho.add_argument("--spacing", type=float, default=5.0)
    pho.add_argument("--merge-radius", type=float, default=2.5)
    pho.add_argument("--scans-root", default=None)
    lst = sub.add_parser("list", help="list scans")
    lst.add_argument("--scans-root", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "ingest":
        ingest(
            args.clips,
            spacing_m=args.spacing,
            scans_root=args.scans_root,
            scan_dir=args.scan_dir,
        )
    elif args.cmd == "detect":
        detect(args.scan, merge_radius_m=args.merge_radius, scans_root=args.scans_root)
    elif args.cmd == "run":
        scan_dir = ingest(
            args.clips,
            spacing_m=args.spacing,
            scans_root=args.scans_root,
            scan_dir=args.scan_dir,
        )
        from src.video import pipeline

        pipeline.run_scan(scan_dir, merge_radius_m=args.merge_radius)
    elif args.cmd == "phone":
        scan_dir = ingest_phone(args.recording, args.spacing, args.scans_root)
        detect(str(scan_dir), merge_radius_m=args.merge_radius)
    elif args.cmd == "list":
        cmd_list(args.scans_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
