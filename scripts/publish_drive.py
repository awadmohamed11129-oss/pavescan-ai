"""Turn a finished scan into a drive the website can show.

  python scripts/publish_drive.py SCAN_DIR --id toronto-demo --title "..." [--trim-m 200]

Writes web/drives/public/drives/<id>/ (drive.json, map.json, photos/) and lists
the drive in web/drives/public/drives/index.json. Nothing is uploaded.

Pictures are blurred and cropped first, then laid out on one sheet to look at.
The drive stays out of the public list until somebody has looked:
``--checked`` says so.

``--trim-m`` hides the first and last metres of the drive, so a recording that
starts at somebody's home does not show where that is.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.mapping.streets import segments_by_street, street_by_frame
from src.publish.basemap import build_basemap, streets_at
from src.publish.photos import crop_box, hide_people_and_plates
from src.publish.spots import find_spots
from src.reporting.counts import defect_counts
from src.reporting.segments import (
    build_chainage,
    network_pci,
    run_of_frame,
    segment_pci,
    split_runs,
)
from src.video import jobs, scan_store

SITE = ROOT / "web" / "drives" / "public" / "drives"
TRIM_M = 200.0
PHOTO_SPOTS = 20
FULL_W, CARD_W = 1500, 720


def _webp(path: Path, image: np.ndarray, width: int, quality: int) -> None:
    height = round(image.shape[0] * width / image.shape[1])
    if width < image.shape[1]:
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), image, [cv2.IMWRITE_WEBP_QUALITY, quality])


def _trimmed(coords: dict, trim_m: float) -> dict:
    """Coords without the first and last ``trim_m`` metres driven."""
    if trim_m <= 0:
        return coords
    at = build_chainage(coords)
    end = max(at.values(), default=0.0)
    return {f: coords[f] for f, m in at.items() if trim_m <= m <= end - trim_m}


def _point(coords: dict, frame: str) -> list[float]:
    lat, lon = coords[frame]
    return [round(lon, 6), round(lat, 6)]


def _route(coords: dict, segments: list[dict]) -> list[dict]:
    """One line per scored segment, so the road can be coloured by condition."""
    at, run = build_chainage(coords), run_of_frame(coords)
    frames = list(at)
    lines = []
    for s in segments:
        own = run[s["top_frame"]] if s.get("top_frame") in run else None
        inside = [f for f in frames if s["start_m"] <= at[f] <= s["end_m"]]
        if own is None and inside:
            own = run[inside[len(inside) // 2]]
        inside = [f for f in inside if run[f] == own]
        if inside:  # reach the next frame, so neighbouring lines join up
            after = frames.index(inside[-1]) + 1
            if after < len(frames) and run[frames[after]] == own:
                inside.append(frames[after])
        if len(inside) > 1:
            lines.append(
                {
                    "score": s["pci"],
                    "rating": s["rating"],
                    "run": own,
                    "line": [_point(coords, f) for f in inside],
                }
            )
    return lines


def _safe_picture(job: tuple[str, str, list[float]]):
    """One blurred, cropped picture and where it was cut from."""
    frame, hood_file, box = job
    image, hood = cv2.imread(frame), cv2.imread(hood_file, 0)
    x1, y1, x2, y2 = crop_box(box, image.shape, hood)
    return hide_people_and_plates(image, hood)[y1:y2, x1:x2], (x1, y1, x2, y2)


def _photos(scan: Path, out: Path, spots: list[dict], manifest: dict, results: dict):
    """Blurred pictures for the first spots, and a sheet to check them on."""
    clip = {f["file"]: f["clip"] for f in manifest["frames"]}
    seen = {f["file"]: f["detections"] for f in results["frames"]}
    shown = spots[:PHOTO_SPOTS]
    jobs_ = [
        (
            str(scan / "frames" / s["frame"]),
            str(scan / "masks" / f"clip{clip[s['frame']]:02d}_hood.png"),
            s["lead"]["bbox"],
        )
        for s in shown
    ]
    with ProcessPoolExecutor(4) as pool:
        pictures = list(pool.map(_safe_picture, jobs_))
    sheet = []
    for i, (spot, (safe, (x1, y1, x2, y2))) in enumerate(
        zip(shown, pictures, strict=True), 1
    ):
        _webp(out / f"{i:02d}.webp", safe, FULL_W, 80)
        _webp(out / f"{i:02d}-card.webp", safe, CARD_W, 68)
        w, h = x2 - x1, y2 - y1
        lead = spot["lead"]["bbox"]
        marks = []
        for d in seen[spot["frame"]]:
            if d.get("manhole_suspect"):
                continue
            a, b, c, e = d["bbox"]
            a, c = np.clip([(a - x1) / w, (c - x1) / w], 0, 1)
            b, e = np.clip([(b - y1) / h, (e - y1) / h], 0, 1)
            if c - a > 0.01 and e - b > 0.01:
                marks.append(
                    {
                        "box": [round(float(v), 4) for v in (a, b, c, e)],
                        "kind": d["class_name"],
                        "lead": bool(np.allclose(d["bbox"], lead, atol=1.0)),
                    }
                )
        spot["photo"] = {"n": i, "w": w, "h": h, "marks": marks}
        sheet.append(safe)
    return sheet


def publish(
    scan: Path,
    drive_id: str,
    title: str,
    *,
    trim_m: float = TRIM_M,
    events: list[dict] | None = None,
    defects: list[dict] | None = None,
    wrong: tuple[str, ...] = (),
    site: Path = SITE,
    checked: bool = False,
) -> Path:
    """events: phone bumps and swerves, None when the drive had no phone data.

    defects: the scan's findings with motion tags, when there are any.
    wrong: pictures a person looked at and saw no damage in; their spots are left
    out, and the page says how many.
    """
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", drive_id):
        raise ValueError("a drive id is lowercase letters, numbers and dashes")
    results = json.loads((scan / "results.json").read_text(encoding="utf-8"))
    manifest = scan_store.read_manifest(scan)
    _, coords = jobs.rehydrate(results)
    coords = _trimmed(coords, trim_m)
    if len(coords) < 2:
        raise ValueError("nothing is left of this drive after hiding its ends")
    counted = [
        d
        for d in defect_counts(defects or results["defects"]).counted
        if d["best_frame"] in coords
    ]
    segments = segment_pci(counted, coords)
    score, rating, _ = network_pci(segments)
    streets = segments_by_street({"defects": counted, "coords": coords})
    name_of = street_by_frame(streets)
    spots = [s for s in find_spots(counted, coords) if s["frame"] not in wrong]

    out = site / drive_id
    shutil.rmtree(out, ignore_errors=True)
    (out / "photos").mkdir(parents=True)
    sheet = _photos(scan, out / "photos", spots, manifest, results)

    place = {f["file"]: f for f in manifest["frames"]}
    felt = []
    for e in events or []:
        near = min(
            coords,
            key=lambda f: (
                (coords[f][0] - e["lat"]) ** 2 + (coords[f][1] - e["lon"]) ** 2
            ),
        )
        # Judge "inside the published part" by time, not by distance: the car
        # can pass its own front door again on the way out.
        inside = [place[f]["media_t"] for f in coords]
        if e["video_s"] is not None and min(inside) <= e["video_s"] <= max(inside):
            felt.append({"kind": e["kind"], "at": _point(coords, near)})

    layers = build_basemap([[coords[f] for f in r] for r in split_runs(coords)])
    for s in spots:
        s["road"], s["near"] = streets_at(
            layers, s["lat"], s["lon"], name_of.get(s["frame"])
        )
    roads: dict[str, dict] = {}
    for s in streets:
        r = roads.setdefault(s.name, {"name": s.name, "length_m": 0.0, "points": 0.0})
        if s.pci is not None:
            r["length_m"] += s.length_m
            r["points"] += s.length_m * s.pci
    drive = {
        "id": drive_id,
        "title": title,
        "length_m": round(sum(float(s["length_m"]) for s in segments)),
        "frames": len(coords),
        "findings": len(counted),
        "removed": len(wrong),
        "condition": {"score": score, "rating": rating},
        "sensors": None
        if events is None
        else {
            "bumps": sum(e["kind"] == "bump" for e in felt),
            "swerves": sum(e["kind"] != "bump" for e in felt),
        },
        "roads": sorted(
            (
                {
                    "name": r["name"],
                    "length_m": round(r["length_m"]),
                    "score": round(r["points"] / r["length_m"]),
                }
                for r in roads.values()
                if r["length_m"]
            ),
            key=lambda r: r["score"],
        ),
        "route": _route(coords, segments),
        "events": felt,
        "spots": [
            {
                "n": i,
                "at": [round(s["lon"], 6), round(s["lat"], 6)],
                "level": s["level"],
                "kinds": dict(s["kinds"].most_common()),
                "main": s["lead"]["class_name"],
                "road": s["road"],
                "near": s["near"],
                "motion": s["motion"],
                "photo": s.get("photo"),
            }
            for i, s in enumerate(spots, 1)
        ],
    }
    compact = {"separators": (",", ":")}
    (out / "drive.json").write_text(json.dumps(drive, **compact), encoding="utf-8")
    (out / "map.json").write_text(json.dumps(layers, **compact), encoding="utf-8")
    _list(site, drive, checked)
    review = scan / "publish-check.jpg"
    _review_sheet(review, sheet)
    print(f"{drive_id}: {len(spots)} spots, score {score}. Look at {review}")
    return out


def _review_sheet(path: Path, pictures: list[np.ndarray]) -> None:
    if not pictures:
        return
    small = [cv2.resize(p, (900, 600)) for p in pictures]
    small += [np.zeros_like(small[0])] * (-len(small) % 3)
    rows = [np.hstack(small[i : i + 3]) for i in range(0, len(small), 3)]
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


def _list(site: Path, drive: dict, checked: bool) -> None:
    index = site / "index.json"
    known = json.loads(index.read_text("utf-8")) if index.exists() else []
    row = {k: drive[k] for k in ("id", "title", "length_m", "condition")}
    row |= {"spots": len(drive["spots"]), "checked": checked}
    known = [d for d in known if d["id"] != drive["id"]] + [row]
    index.write_text(json.dumps(known, indent=1), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scan", type=Path)
    ap.add_argument("--id", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--trim-m", type=float, default=TRIM_M)
    ap.add_argument("--checked", action="store_true", help="I looked at every picture")
    ap.add_argument(
        "--wrong", nargs="*", default=[], help="pictures with no damage in them"
    )
    a = ap.parse_args(argv)
    publish(
        a.scan,
        a.id,
        a.title,
        trim_m=a.trim_m,
        wrong=tuple(a.wrong),
        checked=a.checked,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
