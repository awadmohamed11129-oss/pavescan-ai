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
    DUPLICATE_SCANS,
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
    SOURCE_SCAN,
    crop_box,
    select_frame_indices,
)

SCANS_DIR = REPO_ROOT / "data" / "scans"
OUT_DIR = REPO_ROOT / "data" / "validation" / "blind_rating"

# Frames sampled per scan for the hood estimate. The detector needs a handful of
# moving frames; more than this buys nothing but time.
HOOD_SAMPLE_FRAMES = 25

WEB_STRIP_WIDTH = 760
WEB_QUALITY = 55
FULL_QUALITY = 90


def hood_by_clip(scan_dir: Path, clips: dict[int, list[str]]) -> dict[int, float]:
    """Measure the hood line for each clip separately.

    Per clip, not per scan. The camera was re-mounted twice inside this scan, so
    one figure for the whole scan leaves the hood -- and the burnt-in date, GPS
    and speed bar underneath it -- sitting in the crop for the lower-mounted
    clips. The detector fails open (returns None), and a clip too short to
    estimate falls back to the most conservative measured line.
    """
    hoods = {}
    for clip, files in sorted(clips.items()):
        step = max(1, len(files) // HOOD_SAMPLE_FRAMES)
        picks = files[::step][:HOOD_SAMPLE_FRAMES]
        mask = estimate_hood_mask(
            [cv2.imread(str(scan_dir / FRAME_SOURCE_DIR / p)) for p in picks]
        )
        if mask is None:
            hoods[clip] = HOOD_FALLBACK_FRACTION
        else:
            rows = np.where(mask.any(axis=1))[0]
            hoods[clip] = float(rows.min() / mask.shape[0])
    return hoods


def segment_frames(
    scan_dir: Path,
) -> tuple[dict[int, list[str]], list[dict], dict[str, int]]:
    """{segment index: [frame files in route order]}, the scored segments, and
    {frame file: clip index}.

    The bucketing rule is the one src.reporting.segments.segment_pci uses on the
    same chainage, so a frame and the defects on it always land in the same
    segment. That file is Lane B's and is read, never touched.
    """
    results = json.loads((scan_dir / "results.json").read_text(encoding="utf-8"))
    manifest = json.loads((scan_dir / "manifest.json").read_text(encoding="utf-8"))
    clip_of = {f["file"]: f["clip"] for f in manifest["frames"]}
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
    return buckets, segments, clip_of


def build_strips(
    scan_dir: Path,
    frame_files: list[str],
    hoods: dict[int, float],
    clip_of: dict[str, int],
) -> list[Image.Image]:
    """Render one segment's chosen frames as strips of FRAMES_PER_STRIP.

    Each frame is cropped with ITS OWN clip's hood line, so a segment that spans
    a clip join still comes out hood-free on both sides of the join.
    """
    cells = []
    for name in frame_files:
        path = scan_dir / FRAME_SOURCE_DIR / name
        # Belt and braces: the boxed renders live in annotated/ and would hand
        # the rater PaveScan's answer.
        assert FORBIDDEN_FRAME_SOURCE_DIR not in path.parts, path
        assert FRAME_SOURCE_DIR in path.parts, path
        hood = hoods[clip_of[name]]
        with Image.open(path) as im:
            cells.append(im.crop(crop_box(im.width, im.height, hood)).copy())

    # Cells from different clips have different crop heights. Pad to the tallest
    # rather than stretching, so no frame's pavement is scaled differently from
    # its neighbour's inside one sheet.
    width = max(c.width for c in cells)
    height = max(c.height for c in cells)
    strips = []
    for start in range(0, len(cells), FRAMES_PER_STRIP):
        group = cells[start : start + FRAMES_PER_STRIP]
        strip = Image.new("RGB", (width, height * len(group)), (0, 0, 0))
        for i, cell in enumerate(group):
            strip.paste(cell, (0, i * height))
        strips.append(strip)
    return strips


def write_order(rows: list[dict]) -> list[dict]:
    """The order strips are written to disk: sheet ID, never route position.

    A file's modification time is metadata the shuffle cannot reach. Writing in
    route order stamps the sheets with timestamps that increase along the road,
    so `ls -t` -- or a phone's file browser sorted by date -- reconstructs which
    stretches are next to each other, which is exactly what the shuffled IDs are
    there to prevent. Sheet-ID order is already meaningless by construction.
    """
    return sorted(rows, key=lambda r: r["sheet_id"])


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

    print(f"segment length {PROTOCOL_SEGMENT_LEN_M:.0f} m, rubric {RUBRIC_VERSION}")
    for scan, origin in DUPLICATE_SCANS.items():
        print(f"  excluded {scan}: byte-identical to {origin}")

    scan_dir = SCANS_DIR / SOURCE_SCAN
    buckets, segments, clip_of = segment_frames(scan_dir)
    by_index = {s["index"]: s for s in segments}
    clips: dict[int, list[str]] = {}
    for file, clip in clip_of.items():
        clips.setdefault(clip, []).append(file)
    hoods = hood_by_clip(scan_dir, clips)
    print(f"\n{SOURCE_SCAN}: {len(clips)} clips, hood line per clip:")
    for clip, hood in sorted(hoods.items()):
        print(f"  clip {clip}: {len(clips[clip]):3d} frames, hood {hood:.3f}")

    rows = []
    skipped = 0
    for idx, files in sorted(buckets.items()):
        seg = by_index.get(idx)
        if seg is None or len(files) < MIN_FRAMES_TO_RATE:
            skipped += 1
            continue
        picks = [files[i] for i in select_frame_indices(len(files))]
        seg_clips = sorted({clip_of[f] for f in picks})
        rows.append(
            {
                "scan": SOURCE_SCAN,
                "segment_index": idx,
                "clips": seg_clips,
                "multi_clip": len(seg_clips) > 1,
                "hoods": {str(c): round(hoods[c], 4) for c in seg_clips},
                "start_m": seg["start_m"],
                "end_m": seg["end_m"],
                "n_frames_in_segment": len(files),
                "frame_files": picks,
                "pci": seg["pci"],
                "pci_exact": seg.get("pci_exact"),
                "n_defects": seg["n_defects"],
            }
        )

    multi = sum(1 for r in rows if r["multi_clip"])
    print(
        f"\n{len(segments)} segments, {len(rows)} rateable, "
        f"{skipped} skipped for < {MIN_FRAMES_TO_RATE} frames"
    )
    print(
        f"  PRIMARY set:     {len(rows) - multi} single-clip segments\n"
        f"  SENSITIVITY set: {len(rows)} (adds {multi} that straddle a clip join)"
    )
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

    # Write in sheet-ID order, which the shuffle already made meaningless. The
    # obvious loop -- over `rows`, which are in route order -- gives every strip
    # a file timestamp that increases along the road, so `ls -t` hands back the
    # adjacency the shuffled IDs exist to hide.
    ordered = write_order(rows)
    for row in ordered:
        strips = build_strips(scan_dir, row["frame_files"], hoods, clip_of)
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
