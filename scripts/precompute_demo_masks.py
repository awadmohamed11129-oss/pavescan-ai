"""Ship the demo's road masks instead of segmenting them on every visit.

Everything else about the bundled demo is already pre-computed and committed —
the frames, the annotated frames, the detections, the results. The road mask
behind stage 2 of "How it finds them" was the one thing still being produced
live, and it was expensive out of all proportion to what it is: a binary image
that never changes, recomputed by a 112 MB SegFormer on a page a recruiter
opens once.

Measured cost of leaving it live (2026-09-03, `scripts/bench_memory.py`): the
six-page demo walk peaked at **902 MB**, of which the segmenter's forward pass
was ~420 MB of transient working set and onnxruntime a further ~190 MB
resident. With these masks on disk the same walk never imports onnxruntime.

The masks are written as PNG, which is lossless, so what the app reads back is
bit-for-bit what the segmenter produced. `--verify` re-runs the segmenter and
compares sha256 per frame; it is the gate that keeps this file honest, because
a stale mask here would silently show the wrong road on the page that exists to
explain how the road is found.

    .venv/Scripts/python.exe scripts/precompute_demo_masks.py
    .venv/Scripts/python.exe scripts/precompute_demo_masks.py --verify
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.detection.road_gating import compute_road_mask

DEMO_SCAN = REPO_ROOT / "data" / "demo" / "demo_scan"
FRAMES_DIR = DEMO_SCAN / "frames"
MASKS_DIR = DEMO_SCAN / "road_masks"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--verify",
        action="store_true",
        help="re-segment every frame and compare against the committed mask",
    )
    ap.add_argument("--scan", default=str(DEMO_SCAN))
    args = ap.parse_args()

    scan = Path(args.scan)
    frames_dir, masks_dir = scan / "frames", scan / "road_masks"
    frames = sorted(frames_dir.glob("*.jpg"))
    if not frames:
        print(f"no frames under {frames_dir}", file=sys.stderr)
        return 1

    if not args.verify:
        masks_dir.mkdir(parents=True, exist_ok=True)

    mismatched, written, skipped = [], 0, 0
    for frame in frames:
        image = cv2.imread(str(frame))
        if image is None:
            print(f"  {frame.name}: unreadable, skipped")
            skipped += 1
            continue
        mask = compute_road_mask(image)
        if mask is None:
            # Fail-open is the locked design: no segmenter, no mask, three
            # stages instead of four. Writing an all-zero mask here would turn
            # a missing weight into a black road, which is worse than honest.
            print(f"  {frame.name}: segmenter returned nothing, skipped")
            skipped += 1
            continue

        out = masks_dir / f"{frame.stem}.png"
        if args.verify:
            if not out.exists():
                mismatched.append(f"{frame.name}: no committed mask")
                continue
            have = cv2.imread(str(out), cv2.IMREAD_GRAYSCALE)
            same = (
                have is not None and have.shape == mask.shape and (have == mask).all()
            )
            print(
                f"  {frame.name:<14} live {_sha(mask.tobytes())}  "
                f"disk {_sha(have.tobytes()) if have is not None else '-':<16}  "
                f"{'IDENTICAL' if same else '*** DIFFERS ***'}"
            )
            if not same:
                mismatched.append(frame.name)
        else:
            cv2.imwrite(str(out), mask)
            written += 1
            print(f"  {frame.name:<14} -> {out.name}  {_sha(mask.tobytes())}")

    if args.verify:
        if mismatched:
            print(
                f"\n{len(mismatched)} mask(s) do not match the segmenter: {mismatched}"
            )
            return 1
        print(f"\nall {len(frames) - skipped} committed masks match the live segmenter")
        return 0

    total = sum(p.stat().st_size for p in masks_dir.glob("*.png"))
    print(f"\n{written} mask(s) written to {masks_dir}, {total / 1024:.0f} KiB total")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
