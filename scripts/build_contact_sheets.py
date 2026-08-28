"""Build the blind contact sheets for the Lane V Phase 1 rating test.

Cuts the dashcam scans already on disk into 100 m segments and renders each
segment as three strips of three raw frames. No detection boxes, no scores, no
PCI, no scan name, no chainage -- nothing that could tell a rater what PaveScan
thought of the road they are looking at.

Every rule this script obeys was committed first, in src/validation/blind_rating
(commits 3c08684 and 8df8f45), before this file existed. The script is
deliberately thin: it renders the protocol, it does not decide it.

Two outputs, from the same nine frames, so both raters see the same stimulus:

    data/validation/blind_rating/sheets/      full resolution, for the model rater
    data/validation/blind_rating/web/         compressed, for the phone page

and two json files kept strictly apart:

    sheets_index.json   the sheet IDs alone -- what the rating step is allowed to read
    sheet_key.json      the un-blinding key (scan, segment, PaveScan PCI) -- read
                        only AFTER every rating is recorded and committed

Images are never committed: data/validation/.gitignore already excludes
*.jpg/*.jpeg/*.png.

Run from the worktree root:
    VIRTUAL_ENV=...\\pavescan-ai\\.venv uv run --no-project python \\
        scripts/build_contact_sheets.py
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.detection.hood_calibration import estimate_hood_mask
from src.reporting.pci import exclude_manhole_suspects
from src.reporting.segments import build_chainage, segment_pci
from src.validation.blind_rating import (
    FORBIDDEN_FRAME_SOURCE_DIR,
    FRAME_SOURCE_DIR,
    FRAMES_PER_SHEET_MAX,
    FRAMES_PER_SHEET_MIN,
    FRAMES_PER_STRIP,
    HOOD_FALLBACK_FRACTION,
    MIN_FRAMES_TO_RATE,
    PROTOCOL_SEGMENT_LEN_M,
    RUBRIC_VERSION,
    SHUFFLE_SEED,
    crop_box,
    select_frame_indices,
)

# The three usable scans. scan_20260815-072223_cd0d is a broken run and
# scan_20260815-072223_8213 is a duplicate of _404a; both are excluded by name
# rather than by a filter, so the exclusion is visible and cannot drift.
SCANS = [
    "scan_20260815-072223_404a",
    "scan_20260815-232258_d767",
    "scan_20260816-011614_b5a1",
]

SCANS_DIR = REPO_ROOT / "data" / "scans"
OUT_DIR = REPO_ROOT / "data" / "validation" / "blind_rating"

# Frames sampled per scan for the hood estimate. The detector needs a handful of
# moving frames; more than this buys nothing but time.
HOOD_SAMPLE_FRAMES = 25

WEB_STRIP_WIDTH = 760
WEB_QUALITY = 55
FULL_QUALITY = 90


def hood_fraction(scan_dir: Path) -> tuple[float, bool]:
    """Measure this scan's hood line with the shipped detector.

    Returns (fraction_of_frame_height, measured). The detector is built to fail
    open -- it returns None rather than inventing a mask -- so a failure falls
    back to the most conservative of the three measured scans and says so.
    """
    files = sorted((scan_dir / FRAME_SOURCE_DIR).glob("*.jpg"))
    step = max(1, len(files) // HOOD_SAMPLE_FRAMES)
    picks = files[::step][:HOOD_SAMPLE_FRAMES]
    mask = estimate_hood_mask([cv2.imread(str(p)) for p in picks])
    if mask is None:
        return HOOD_FALLBACK_FRACTION, False
    rows = np.where(mask.any(axis=1))[0]
    return float(rows.min() / mask.shape[0]), True


def segment_frames(scan_dir: Path) -> tuple[dict[int, list[str]], list[dict]]:
    """{segment index: [frame files in route order]} plus the scored segments.

    The bucketing rule is the one src.reporting.segments.segment_pci uses on the
    same chainage, so a frame and the defects on it always land in the same
    segment. That file is Lane B's and is read, never touched.
    """
    results = json.loads((scan_dir / "results.json").read_text(encoding="utf-8"))
    coords = {f["file"]: (f["lat"], f["lon"]) for f in results["frames"]}
    chainage = build_chainage(coords)
    kept = exclude_manhole_suspects(results["defects"])
    segments = segment_pci(kept, coords, PROTOCOL_SEGMENT_LEN_M)

    route_len = max(chainage.values())
    n_segments = max(1, math.ceil(route_len / PROTOCOL_SEGMENT_LEN_M))
    buckets: dict[int, list[str]] = {}
    for file, pos in chainage.items():
        idx = min(int(pos // PROTOCOL_SEGMENT_LEN_M), n_segments - 1)
        buckets.setdefault(idx, []).append(file)
    return buckets, segments


def build_strips(
    scan_dir: Path, frame_files: list[str], hood: float
) -> list[Image.Image]:
    """Render one segment's chosen frames as strips of FRAMES_PER_STRIP."""
    picks = [frame_files[i] for i in select_frame_indices(len(frame_files))]
    cells = []
    for name in picks:
        path = scan_dir / FRAME_SOURCE_DIR / name
        # Belt and braces: the boxed renders live in annotated/ and would hand
        # the rater PaveScan's answer.
        assert FORBIDDEN_FRAME_SOURCE_DIR not in path.parts, path
        assert FRAME_SOURCE_DIR in path.parts, path
        with Image.open(path) as im:
            cells.append(im.crop(crop_box(im.width, im.height, hood)).copy())

    strips = []
    for start in range(0, len(cells), FRAMES_PER_STRIP):
        group = cells[start : start + FRAMES_PER_STRIP]
        w, h = group[0].size
        strip = Image.new("RGB", (w, h * len(group)))
        for i, cell in enumerate(group):
            strip.paste(cell, (0, i * h))
        strips.append(strip)
    return strips


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="count and report segments without writing any image",
    )
    args = ap.parse_args()

    if OUT_DIR.exists() and not args.dry_run:
        print(f"refusing to overwrite {OUT_DIR} -- move it aside first")
        return 1

    rows = []
    print(f"segment length {PROTOCOL_SEGMENT_LEN_M:.0f} m, rubric {RUBRIC_VERSION}\n")
    for scan in SCANS:
        scan_dir = SCANS_DIR / scan
        hood, measured = hood_fraction(scan_dir)
        buckets, segments = segment_frames(scan_dir)
        by_index = {s["index"]: s for s in segments}

        rateable = skipped = 0
        for idx, files in sorted(buckets.items()):
            seg = by_index.get(idx)
            if seg is None or len(files) < MIN_FRAMES_TO_RATE:
                skipped += 1
                continue
            rateable += 1
            rows.append(
                {
                    "scan": scan,
                    "segment_index": idx,
                    "hood_fraction": round(hood, 4),
                    "start_m": seg["start_m"],
                    "end_m": seg["end_m"],
                    "n_frames_in_segment": len(files),
                    "frame_files": [files[i] for i in select_frame_indices(len(files))],
                    "pci": seg["pci"],
                    "pci_exact": seg.get("pci_exact"),
                    "n_defects": seg["n_defects"],
                }
            )
        note = "measured" if measured else "FALLBACK (detector declined)"
        print(
            f"{scan}: hood {hood:.3f} ({note}), "
            f"{len(segments)} segments, {rateable} rateable, "
            f"{skipped} skipped for < {MIN_FRAMES_TO_RATE} frames"
        )

    print(f"\nTOTAL rateable segments: {len(rows)}")
    if args.dry_run:
        return 0

    # Anonymise and shuffle. The sheet ID must carry no information: not the
    # scan, not the position along the route, not the order the scans were read.
    rng = random.Random(SHUFFLE_SEED)
    order = list(range(len(rows)))
    rng.shuffle(order)
    for sheet_no, row_idx in enumerate(order, start=1):
        rows[row_idx]["sheet_id"] = f"sheet_{sheet_no:03d}"

    (OUT_DIR / "sheets").mkdir(parents=True)
    (OUT_DIR / "web").mkdir(parents=True)

    for row in rows:
        scan_dir = SCANS_DIR / row["scan"]
        strips = build_strips(scan_dir, row["frame_files"], row["hood_fraction"])
        n_frames = len(row["frame_files"])
        assert FRAMES_PER_SHEET_MIN <= n_frames <= FRAMES_PER_SHEET_MAX, row
        row["n_frames_used"] = n_frames
        row["strips"] = []
        for i, strip in enumerate(strips, start=1):
            name = f"{row['sheet_id']}_{i}.jpg"
            strip.save(OUT_DIR / "sheets" / name, quality=FULL_QUALITY)
            scale = WEB_STRIP_WIDTH / strip.width
            strip.resize(
                (WEB_STRIP_WIDTH, round(strip.height * scale)), Image.LANCZOS
            ).save(OUT_DIR / "web" / name, quality=WEB_QUALITY)
            row["strips"].append(name)

    written = sorted(p.name for p in (OUT_DIR / "sheets").glob("*.jpg"))
    assert len(written) == sum(len(r["strips"]) for r in rows)

    ordered = sorted(rows, key=lambda r: r["sheet_id"])

    # What the rating step may read: IDs and strip filenames, nothing else.
    (OUT_DIR / "sheets_index.json").write_text(
        json.dumps(
            {
                "rubric_version": RUBRIC_VERSION,
                "n_sheets": len(ordered),
                "sheets": [
                    {"sheet_id": r["sheet_id"], "strips": r["strips"]} for r in ordered
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # The un-blinding key. Not opened until every rating is written and committed.
    (OUT_DIR / "sheet_key.json").write_text(
        json.dumps({"rubric_version": RUBRIC_VERSION, "sheets": ordered}, indent=2),
        encoding="utf-8",
    )

    total_mb = sum(p.stat().st_size for p in (OUT_DIR / "web").glob("*.jpg")) / 1e6
    print(
        f"\nwrote {len(ordered)} sheets, {len(written)} strip images\n"
        f"  full res -> {OUT_DIR / 'sheets'}\n"
        f"  web      -> {OUT_DIR / 'web'} ({total_mb:.1f} MB total)\n"
        f"  index    -> sheets_index.json (IDs only)\n"
        f"  key      -> sheet_key.json (DO NOT READ until ratings are committed)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
