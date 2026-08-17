"""Tests for the zoomable image viewer's encoding helper."""

import base64
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.viewer import encode_jpeg_b64


def test_encode_jpeg_b64_roundtrip():
    img = np.zeros((48, 64, 3), dtype=np.uint8)
    img[:, :, 2] = 255  # red in BGR
    b64 = encode_jpeg_b64(img)
    raw = base64.b64decode(b64)
    assert raw[:3] == b"\xff\xd8\xff"  # JPEG magic bytes


def test_encode_jpeg_b64_is_smaller_than_png_scale():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    b64 = encode_jpeg_b64(img)
    # base64 of the JPEG must stay well under the raw frame size
    assert len(b64) < img.nbytes
