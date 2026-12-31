"""Drop an iPhone recording in a folder, get a finished road map.

  python scripts/drive_inbox.py --inbox DIR --out DIR          check once
  python scripts/drive_inbox.py --inbox DIR --out DIR --watch  keep checking

Each Sensor Logger zip becomes OUT/<name>/index.html, which stays on this
computer because its pictures show plates and people. With --website the drive is
also prepared for the public page: blurred, its first and last 200 m hidden, and
marked unchecked. The website refuses to build until somebody has looked at the
pictures, and nothing is uploaded from here.
A zip that fails gets OUT/<name>/problem.txt and is retried only when that
file is deleted or the zip changes.
"""

import argparse
import json
import re
import shutil
import sys
import time
import traceback
import zipfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts import publish_drive, video_scan
from src.reporting.drive_page import write_drive_page
from src.video import scan_store
from src.video.fusion import tag_findings
from src.video.phone import detect_bumps, detect_swerves, load_recording

CHECK_EVERY_S = 60
# An upload that is still arriving keeps changing; leave it alone this long.
SETTLE_S = 30


def waiting(inbox: Path, out: Path) -> list[Path]:
    """Finished uploads that have no up-to-date result yet, oldest first."""
    ready = []
    for z in sorted(inbox.glob("*.zip"), key=lambda p: p.stat().st_mtime):
        changed = z.stat().st_mtime
        marks = [out / z.stem / n for n in ("index.html", "problem.txt")]
        if any(m.exists() and m.stat().st_mtime >= changed for m in marks):
            continue
        if time.time() - changed >= SETTLE_S and zipfile.is_zipfile(z):
            ready.append(z)
    return ready


def process(recording: Path, out: Path, website: bool = False) -> Path:
    """One recording -> scan + motion events -> one page."""
    unpacked = out / "recording"
    shutil.rmtree(unpacked, ignore_errors=True)  # leftovers of a failed try
    rec = load_recording(recording, unpacked)
    events = sorted(detect_bumps(rec) + detect_swerves(rec), key=lambda e: e["epoch_s"])
    scan = video_scan.ingest_phone(unpacked, scans_root=out / "scans")
    video_scan.detect(str(scan))
    results = json.loads((scan / "results.json").read_text(encoding="utf-8"))
    manifest = scan_store.read_manifest(scan)
    defects = tag_findings(results["defects"], manifest["frames"], events)
    page = write_drive_page(out, scan, manifest["frames"], defects, events)
    if website:
        day = datetime.fromtimestamp(rec.video_start).astimezone()
        publish_drive.publish(
            scan,
            re.sub(r"[^a-z0-9]+", "-", out.name.lower()).strip("-"),
            f"Drive on {day:%B} {day.day}",
            events=events,
            defects=defects,
        )
    shutil.rmtree(unpacked)  # the zip still has it, and video is big
    return page


def run_once(inbox: Path, out: Path, website: bool = False) -> int:
    done = 0
    for z in waiting(inbox, out):
        target = out / z.stem
        target.mkdir(parents=True, exist_ok=True)
        (target / "problem.txt").unlink(missing_ok=True)
        print(f"{z.name}: working")
        try:
            print(f"{z.name}: ready -> {process(z, target, website)}")
            done += 1
        except Exception as e:  # noqa: BLE001 - one bad upload must not stop the next
            (target / "problem.txt").write_text(
                f"{e}\n\n{traceback.format_exc()}", encoding="utf-8"
            )
            print(f"{z.name}: PROBLEM: {e}")
    return done


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inbox", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--website", action="store_true")
    ap.add_argument("--watch", action="store_true")
    args = ap.parse_args(argv)
    args.inbox.mkdir(parents=True, exist_ok=True)
    while True:
        done = run_once(args.inbox, args.out, args.website)
        if not args.watch:
            if not done:
                print(f"nothing new finished (uploads must be {SETTLE_S} s old)")
            return 0
        time.sleep(CHECK_EVERY_S)


if __name__ == "__main__":
    raise SystemExit(main())
