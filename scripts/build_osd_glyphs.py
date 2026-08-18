"""Auto-harvest OSD digit templates + slot geometry from M95 sample clips.

Ground truth is free: the filename timestamp (CH1-YYYYMMDD-HHMMSS) plus a
strip's media second gives the exact expected date/clock digits. Clean
(daytime) strips are segmented into 46 glyph bands; date+clock bands label
the digit cells, and the band positions of the clock/lat/lon digit slots
are recorded as fixed slot geometry (the layout never moves). Grayscale
templates (with their dark outline) are medoid-voted across strips.

Usage: python scripts/build_osd_glyphs.py [clip.TS ...]
       (default: CH1-20260815-072223.TS + CH1-20260815-072323.TS)
"""

import json
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.video import osd
from src.video.osd import GLYPH_DIR, TEXT_TOP, binarize, segment_bands
from src.video.sampling import extract_osd_strips
from src.video.scan_store import clip_start_time

SAMPLES = Path(__file__).resolve().parents[2] / "dashcam-samples"
DEFAULT_CLIPS = [
    SAMPLES / "CH1-20260815-072223.TS",
    SAMPLES / "CH1-20260815-072323.TS",
]
# Band indices in a clean 46-band strip
# "2026-08-15 07:22:23 043.805809N 079.218239E 34km/h".
DATE_DIGIT_BANDS = [0, 1, 2, 3, 5, 6, 8, 9]
CLOCK_DIGIT_BANDS = [10, 11, 13, 14, 16, 17]
LAT_DIGIT_BANDS = [18, 19, 20, 22, 23, 24, 25, 26, 27]
LON_DIGIT_BANDS = [29, 30, 31, 33, 34, 35, 36, 37, 38]
TPL_MARGIN = 2


def harvest_clip(
    clip: Path, cells: dict[str, list], slot_boxes: dict[str, list], y_rows: list
) -> int:
    base = clip_start_time(clip.name)
    used = 0
    with tempfile.TemporaryDirectory() as td:
        extract_osd_strips(clip, td)
        for f in sorted(Path(td).glob("[0-9][0-9][0-9].jpg")):
            strip = cv2.imread(str(f))
            if strip is None:
                continue
            bands = segment_bands(strip)
            # speed is 1-3 digits and sits at the end; fields 0..39 are fixed
            if not 45 <= len(bands) <= 47:
                continue
            when = base + timedelta(seconds=int(f.stem))
            digit_chars = when.strftime("%Y%m%d") + when.strftime("%H%M%S")
            gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
            binary = binarize(strip)
            for band_idx, ch in zip(DATE_DIGIT_BANDS + CLOCK_DIGIT_BANDS, digit_chars):
                x0, x1 = bands[band_idx]
                rows = np.where(binary[:, x0:x1].sum(axis=1) > 0)[0]
                if not len(rows):
                    continue
                y0, y1 = TEXT_TOP + int(rows.min()), TEXT_TOP + int(rows.max()) + 1
                y_rows.append((y0, y1))
                tpl = gray[
                    max(0, y0 - TPL_MARGIN) : y1 + TPL_MARGIN,
                    max(0, x0 - TPL_MARGIN) : x1 + TPL_MARGIN,
                ]
                cells.setdefault(ch, []).append(tpl)
            for name, idxs in (
                ("clock", CLOCK_DIGIT_BANDS),
                ("lat", LAT_DIGIT_BANDS),
                ("lon", LON_DIGIT_BANDS),
            ):
                slot_boxes.setdefault(name, []).append([list(bands[i]) for i in idxs])
            used += 1
    return used


def similarity(a, b) -> float:
    big, small = (a, b) if a.size >= b.size else (b, a)
    big = cv2.copyMakeBorder(
        big,
        2,
        2 + max(0, small.shape[0] - big.shape[0]),
        2,
        2 + max(0, small.shape[1] - big.shape[1]),
        cv2.BORDER_CONSTANT,
        value=0,
    )
    return float(cv2.matchTemplate(big, small, cv2.TM_CCOEFF_NORMED).max())


def medoid(samples: list):
    """The sample most similar to all others — outvotes corrupted cells."""
    picks = samples[:12]
    if len(picks) < 3:
        return picks[0]
    scores = [sum(similarity(a, b) for b in picks if b is not a) for a in picks]
    return picks[scores.index(max(scores))]


def median_boxes(per_strip: list) -> list:
    """Per-slot median (x0, x1) across strips."""
    arr = np.array(per_strip)  # (n_strips, n_slots, 2)
    return np.median(arr, axis=0).astype(int).tolist()


def main() -> int:
    clips = [Path(a) for a in sys.argv[1:]] or DEFAULT_CLIPS
    cells: dict[str, list] = {}
    slot_boxes: dict[str, list] = {}
    y_rows: list = []
    for clip in clips:
        used = harvest_clip(clip, cells, slot_boxes, y_rows)
        print(f"{clip.name}: harvested from {used} strips")
    missing = set("0123456789") - set(cells)
    if missing:
        print(f"ERROR: no cells for {sorted(missing)}; add more clips")
        return 1
    GLYPH_DIR.mkdir(exist_ok=True)
    for old in GLYPH_DIR.glob("*.png"):
        old.unlink()
    for ch, samples in sorted(cells.items()):
        cv2.imwrite(str(GLYPH_DIR / f"{ch}.png"), medoid(samples))
    slots = {name: median_boxes(v) for name, v in slot_boxes.items()}
    slots["text_y"] = [
        int(np.median([y0 for y0, _ in y_rows])),
        int(np.median([y1 for _, y1 in y_rows])),
    ]
    (GLYPH_DIR / "slots.json").write_text(json.dumps(slots))
    print(f"wrote 10 digit templates + slots.json to {GLYPH_DIR}")

    # Self-test: read every strip back with the slot-based reader.
    osd._cache = None
    total = parsed = clock_ok = 0
    for clip in clips:
        base = clip_start_time(clip.name)
        with tempfile.TemporaryDirectory() as td:
            extract_osd_strips(clip, td)
            for f in sorted(Path(td).glob("[0-9][0-9][0-9].jpg")):
                strip = cv2.imread(str(f))
                if strip is None:
                    continue
                total += 1
                r = osd.read_osd_strip(strip)
                if not r["ok"]:
                    continue
                parsed += 1
                expect = (base + timedelta(seconds=int(f.stem))).strftime("%H:%M:%S")
                clock_ok += r["clock"] == expect
    print(f"self-test: parsed {parsed}/{total}, clock exact {clock_ok}/{total}")
    if parsed < 0.9 * total or clock_ok < 0.9 * total:
        print("ERROR: self-test below 90% — glyphs unreliable")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
