"""Read the M95 burned-in OSD text strip via OpenCV template matching.

The strip (crop 1400x70 at y=1370 of the 1440p frame) shows
"YYYY-MM-DD HH:MM:SS DDD.DDDDDDN DDD.DDDDDDE SSkm/h" in a fixed monospace
bitmap font at FIXED pixel positions. This is the only place the camera
exposes real longitude (the LIGOGPSINFO data stream zeroes it).

Reading is slot-based: each digit slot's grayscale window is matched
against the 10 digit templates with TM_CCOEFF_NORMED (contrast-normalized,
so busy backgrounds — grille texture, dusk glare — don't need to be
segmented away). Binarization/segmentation lives here too but is only used
by scripts/build_osd_glyphs.py to harvest templates from clean strips.

Contract: clock/lat/lon must all read confidently or the strip is rejected
(ok=False -> caller interpolates from neighboring seconds).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

GLYPH_DIR = Path(__file__).parent / "osd_glyphs"
# Rows above this belong to a cut-off overlay row that bleeds into the crop.
TEXT_TOP = 20
# Character gaps measure <= ~9 px, word gaps >= ~54 px (harvest-path only).
SPACE_GAP = 20
# Half-width of the search window around a predicted glyph position. The
# font is not strictly monospace ('1' runs a few px narrow), so fields
# drift up to ~6 px between strips; each matched glyph re-anchors the next.
SLOT_SEARCH = 5
FIRST_SLOT_SEARCH = 9
Y_MARGIN = 3
# Minimum per-slot correlation for a digit to count as read.
MATCH_MIN = 0.35
# Firmware labels longitude "E" even in Toronto; the hemisphere letter is
# untrusted and western longitude is assumed.
ASSUME_LON_WEST = True

_cache: dict | None = None


# --- harvest-path helpers (binarize/segment clean strips) ------------------


def binarize(strip_bgr: np.ndarray) -> np.ndarray:
    """Text mask of the strip below the overlay bleed, uint8 0/255.

    The font is white with a dark outline, so text = bright AND near dark.
    Only reliable on clean (daytime, untextured) strips — which is all the
    glyph harvester needs.
    """
    gray = cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2GRAY)[TEXT_TOP:, :]
    bright = gray > 150
    near_dark = (
        cv2.dilate(((gray < 80) * 255).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    )
    return ((bright & near_dark) * 255).astype(np.uint8)


def segment_bands(strip_bgr: np.ndarray) -> list[tuple[int, int]]:
    """Glyph cells as (x0, x1) runs of non-empty columns."""
    on = binarize(strip_bgr).sum(axis=0)
    bands = []
    x = 0
    while x < len(on):
        if on[x] > 0:
            x0 = x
            while x < len(on) and on[x] > 0:
                x += 1
            bands.append((x0, x))
        else:
            x += 1
    return bands


def tight_cell(binary: np.ndarray, x0: int, x1: int) -> np.ndarray:
    """Tight bounding-box crop of one band."""
    cell = binary[:, x0:x1]
    rows = np.where(cell.sum(axis=1) > 0)[0]
    return cell[rows.min() : rows.max() + 1, :]


# --- read path -------------------------------------------------------------


def _load() -> dict:
    """Digit templates (grayscale) + slot geometry, cached."""
    global _cache
    if _cache is None:
        slots = json.loads((GLYPH_DIR / "slots.json").read_text())
        digits = {}
        for d in "0123456789":
            digits[d] = cv2.imread(str(GLYPH_DIR / f"{d}.png"), cv2.IMREAD_GRAYSCALE)
        _cache = {"slots": slots, "digits": digits}
    return _cache


def _match_window(
    gray: np.ndarray, x_lo: int, x_hi: int, y0: int, y1: int, digits: dict
) -> tuple[str, float, int, int]:
    """Best digit in a window: (char, score, glyph_left_x, glyph_width)."""
    win = gray[max(0, y0 - Y_MARGIN) : y1 + Y_MARGIN, max(0, x_lo) : x_hi]
    best = ("?", MATCH_MIN, x_lo, 0)
    if win.std() < 5.0:  # flat window: nothing rendered here
        return best
    for ch, tpl in digits.items():
        if tpl is None or tpl.shape[0] > win.shape[0] or tpl.shape[1] > win.shape[1]:
            continue
        res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
        _, s, _, loc = cv2.minMaxLoc(res)
        if s > best[1]:
            # Template includes a TPL_MARGIN border; convert to glyph coords.
            glyph_left = max(0, x_lo) + loc[0] + 2
            best = (ch, float(s), glyph_left, tpl.shape[1] - 4)
    return best


def _read_field(
    gray: np.ndarray, boxes: list, y0: int, y1: int, digits: dict
) -> str | None:
    """Read a field's digit slots left to right, re-anchoring each slot on
    the previous match so non-monospace drift can't accumulate. boxes are
    the harvested nominal (x0, x1) glyph positions; the gaps between them
    already include fixed separators ('.', ':') between digit slots."""
    out = []
    predicted = None
    for i, (bx0, bx1) in enumerate(boxes):
        if predicted is None:
            x_lo, x_hi = bx0 - FIRST_SLOT_SEARCH, bx1 + FIRST_SLOT_SEARCH
        else:
            x_lo, x_hi = predicted - SLOT_SEARCH, predicted + (bx1 - bx0) + SLOT_SEARCH
        ch, _, glyph_left, glyph_w = _match_window(gray, x_lo, x_hi, y0, y1, digits)
        if ch == "?":
            return None
        out.append(ch)
        if i + 1 < len(boxes):
            gap = boxes[i + 1][0] - bx1
            predicted = glyph_left + glyph_w + gap
    return "".join(out)


def read_osd_strip(strip_bgr: np.ndarray) -> dict:
    """Parse one strip. ok=False (lon=None) when clock/lat/lon don't all read."""
    data = _load()
    slots, digits = data["slots"], data["digits"]
    y0, y1 = slots["text_y"]
    gray = cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2GRAY)
    clock = _read_field(gray, slots["clock"], y0, y1, digits)
    lat = _read_field(gray, slots["lat"], y0, y1, digits)
    lon = _read_field(gray, slots["lon"], y0, y1, digits)
    if clock is None or lat is None or lon is None:
        return {"ok": False, "clock": None, "lat": None, "lon": None}
    lon_deg = int(lon) / 1e6
    if ASSUME_LON_WEST:
        lon_deg = -lon_deg
    return {
        "ok": True,
        "clock": f"{clock[0:2]}:{clock[2:4]}:{clock[4:6]}",
        "lat": int(lat) / 1e6,
        "lon": lon_deg,
    }
