"""Tests for OSD strip reading (burned-in GPS text -> longitude etc.).

Reading is slot-based: glyphs sit at fixed x positions (monospace font,
constant layout), so each slot window is template-matched on grayscale —
no binarization at read time, which survives busy backgrounds (grille
texture, dusk streaks) that defeat segmentation.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.video.osd import GLYPH_DIR, read_osd_strip, segment_bands

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "osd"

needs_glyphs = pytest.mark.skipif(
    not (GLYPH_DIR / "slots.json").exists(),
    reason="glyph templates not built (run scripts/build_osd_glyphs.py)",
)


def strip(name):
    img = cv2.imread(str(FIXTURES / name))
    assert img is not None
    return img


def test_segment_bands_structure():
    # harvest-path segmentation on a clean strip:
    # "2026-08-15 07:22:23 043.805809N 079.218239E 34km/h" = 46 bands
    bands = segment_bands(strip("000.jpg"))
    assert len(bands) == 46


@needs_glyphs
def test_read_clean_strip():
    r = read_osd_strip(strip("000.jpg"))
    assert r["ok"]
    assert r["clock"] == "07:22:23"
    assert r["lat"] == pytest.approx(43.805809, abs=1e-6)
    # OSD hemisphere label is wrong (says E, Toronto is W) -> sign flipped
    assert r["lon"] == pytest.approx(-79.218239, abs=1e-6)


@needs_glyphs
def test_read_strip_with_speed_glare():
    r = read_osd_strip(strip("030.jpg"))
    assert r["ok"]
    assert r["clock"] == "07:22:53"
    assert r["lat"] == pytest.approx(43.802841, abs=1e-6)
    assert r["lon"] == pytest.approx(-79.217491, abs=1e-6)


@needs_glyphs
def test_read_dusk_streak_strip():
    r = read_osd_strip(strip("dusk_streak.jpg"))
    assert r["ok"]
    assert r["clock"] == "23:23:18"
    assert r["lat"] == pytest.approx(43.743298, abs=1e-6)
    assert r["lon"] == pytest.approx(-79.304482, abs=1e-6)


@needs_glyphs
def test_read_grille_texture_strip():
    r = read_osd_strip(strip("grille_texture.jpg"))
    assert r["ok"]
    assert r["clock"] == "01:16:34"
    assert r["lat"] == pytest.approx(43.765999, abs=1e-6)
    assert r["lon"] == pytest.approx(-79.280228, abs=1e-6)


@needs_glyphs
def test_unreadable_strip_not_ok():
    blank = np.zeros((70, 1400, 3), dtype=np.uint8)
    r = read_osd_strip(blank)
    assert not r["ok"]
    assert r["lon"] is None
