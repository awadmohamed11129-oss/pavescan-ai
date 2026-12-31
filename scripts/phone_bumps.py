"""List the bumps and swerves in an iPhone drive, with a picture of each.

  python scripts/phone_bumps.py RECORDING.zip --out DIR

Writes events.csv, roughness.csv, a still per event and index.html.
"""

import argparse
import sys
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.video.phone import (
    detect_bumps,
    detect_swerves,
    load_recording,
    roughness_by_distance,
)

# The camera sees the road ahead, so the cause of a jolt is on screen before
# the wheels reach it.
LOOK_BACK_S = 1.0
STYLE = (
    "body{font:17px system-ui;margin:0 auto;max-width:640px;padding:16px;"
    "background:#14171a;color:#f2f2f2}img{width:100%;border-radius:12px}"
    "section{margin:28px 0}a{color:#ffb84d}small{color:#a9b0b7}"
)


def _stills(video: Path, events: list[dict], out: Path) -> None:
    cap = cv2.VideoCapture(str(video))
    for n, e in enumerate(events):
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, e["video_s"] - LOOK_BACK_S) * 1000)
        ok, frame = cap.read()
        if ok:
            e["still"] = f"event{n:03d}.jpg"
            cv2.imwrite(str(out / e["still"]), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    cap.release()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("recording", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    rec = load_recording(args.recording, args.out / "recording")
    bumps, swerves = detect_bumps(rec), detect_swerves(rec)
    events = sorted(bumps + swerves, key=lambda e: e["epoch_s"])
    if rec.video:
        _stills(rec.video, events, args.out)
    pd.DataFrame(events).to_csv(args.out / "events.csv", index=False)
    pd.DataFrame(roughness_by_distance(rec)).to_csv(
        args.out / "roughness.csv", index=False
    )

    cards = []
    for n, e in enumerate(events, 1):
        what = "Bump felt" if e["kind"] == "bump" else "Driver swerved"
        # no picture when the event falls outside the video
        still = e.get("still")
        img = f'<img src="{still}" alt="{what}, road ahead">' if still else ""
        spot = f"https://www.google.com/maps?q={e['lat']},{e['lon']}"
        cards.append(
            f"<section>{img}<h2>{n}. {what}</h2>"
            f'<small>{e["speed_kmh"]:.0f} km/h, <a href="{spot}">map</a></small></section>'
        )
    title = f"{len(bumps)} bumps, {len(swerves)} swerves"
    (args.out / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{title}</title><style>{STYLE}</style><h1>{title}</h1>"
        + "".join(cards)
        + "</html>",
        encoding="utf-8",
    )
    print(f"{title} -> {args.out / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
