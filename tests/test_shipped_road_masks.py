"""The demo's stage 2 must come off disk, and must be the segmenter's own output.

Two separate claims, and both matter:

1. Every bundled demo frame has a committed road mask that fits it. If one goes
   missing the page silently falls back to the live segmenter, the demo path
   pulls in onnxruntime again, and the memory win disappears without any test
   going red.
2. The committed mask is what the segmenter produced, not something hand-made.
   `scripts/precompute_demo_masks.py --verify` is the full proof and needs the
   112 MB ONNX weight; this file checks the shape, the values and the wiring,
   which is what can be checked without it.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.stages import shipped_road_mask

REPO_ROOT = Path(__file__).resolve().parent.parent
FRAMES = sorted((REPO_ROOT / "data" / "demo" / "demo_scan" / "frames").glob("*.jpg"))
MASKS_DIR = REPO_ROOT / "data" / "demo" / "demo_scan" / "road_masks"


def test_the_demo_ships_frames_at_all():
    assert FRAMES, "the bundled demo has no frames; the rest of this file is vacuous"


@pytest.mark.parametrize("frame", FRAMES, ids=lambda p: p.name)
def test_every_demo_frame_has_a_committed_mask_that_fits_it(frame):
    image = cv2.imread(str(frame))
    assert image is not None
    mask = shipped_road_mask(str(frame), image.shape[:2])
    assert mask is not None, f"{frame.name} has no committed road mask"
    assert mask.shape == image.shape[:2]
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)) <= {0, 255}, "a road mask must be binary"


def test_a_scan_without_committed_masks_falls_through_to_the_segmenter(tmp_path):
    scan = tmp_path / "scan" / "frames"
    scan.mkdir(parents=True)
    frame = scan / "f00001.jpg"
    cv2.imwrite(str(frame), np.zeros((32, 32, 3), np.uint8))
    assert shipped_road_mask(str(frame), (32, 32)) is None


def test_a_mask_of_the_wrong_size_is_refused_rather_than_stretched(tmp_path):
    scan = tmp_path / "scan"
    (scan / "frames").mkdir(parents=True)
    (scan / "road_masks").mkdir(parents=True)
    frame = scan / "frames" / "f00001.jpg"
    cv2.imwrite(str(frame), np.zeros((64, 64, 3), np.uint8))
    cv2.imwrite(str(scan / "road_masks" / "f00001.png"), np.zeros((32, 32), np.uint8))
    assert shipped_road_mask(str(frame), (64, 64)) is None


def test_the_masks_are_small_enough_to_belong_in_git():
    total = sum(p.stat().st_size for p in MASKS_DIR.glob("*.png"))
    assert total < 2 * 1024 * 1024, f"road_masks/ is {total / 1024:.0f} KiB"


# --------------------------------------------------------------------------
# The property the committed masks exist to buy
# --------------------------------------------------------------------------


def test_browsing_the_whole_demo_loads_no_ml_runtime():
    """Render all six demo surfaces and assert no ML runtime got imported.

    `tests/test_detection_imports.py` already guards module-scope imports, and
    it passed the whole time the demo path was pulling 830 MB of onnxruntime
    into memory — because that was a CALL, not an import. `render_stages` asked
    the SegFormer for a road mask while the page was being drawn. So the guard
    that matters here is a rendered one, and it has to run in a subprocess:
    by the time pytest reaches this file, other tests have imported torch.
    """
    code = (
        "import sys, json\n"
        "sys.path.insert(0, '.')\n"
        "import streamlit as st\n"
        "st.page_link = lambda *a, **k: None\n"
        "from streamlit.testing.v1 import AppTest\n"
        "pages = ['app/dashboard.py', 'app/pages/1_Route.py', 'app/pages/2_Defects.py',\n"
        "         'app/pages/3_Inspect.py', 'app/pages/4_Report.py', 'app/pages/6_Evidence.py']\n"
        "for p in pages:\n"
        "    at = AppTest.from_file(p, default_timeout=180)\n"
        "    at.run()\n"
        "    assert not at.exception, (p, at.exception[0].value)\n"
        "print(json.dumps(sorted(m for m in ('torch', 'ultralytics', 'onnxruntime')\n"
        "                        if m in sys.modules)))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert proc.returncode == 0, f"demo walk failed:\n{proc.stderr[-3000:]}"
    loaded = json.loads(proc.stdout.strip().splitlines()[-1])
    assert loaded == [], (
        f"browsing the demo loaded {loaded}; the committed road masks under "
        f"data/demo/demo_scan/road_masks/ are what keeps this path free of them"
    )
