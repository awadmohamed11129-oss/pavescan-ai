"""Tests for the before/after comparison component."""

import base64
import re
from unittest.mock import patch

import numpy as np

from app.components.compare import compare_slider


def _images():
    before = np.zeros((40, 60, 3), dtype=np.uint8)
    after = np.full((40, 60, 3), 255, dtype=np.uint8)
    return before, after


def test_compare_renders_two_jpegs_and_both_labels():
    with patch("streamlit.components.v1.html") as render:
        compare_slider(*_images(), labels=("Unmarked", "Detected"))

    html = render.call_args.args[0]
    payloads = re.findall(r"data:image/jpeg;base64,([A-Za-z0-9+/=]+)", html)
    assert len(payloads) == 2
    assert all(
        base64.b64decode(payload).startswith(b"\xff\xd8\xff") for payload in payloads
    )
    assert "Unmarked" in html
    assert "Detected" in html


def test_compare_supports_pointer_drag_and_arrow_keys():
    with patch("streamlit.components.v1.html") as render:
        compare_slider(*_images(), height=420)

    html = render.call_args.args[0]
    assert 'role="slider"' in html
    assert 'tabindex="0"' in html
    assert "pointermove" in html
    assert "touch-action: none" in html
    assert "ArrowLeft" in html
    assert "ArrowRight" in html
    assert render.call_args.kwargs == {"height": 420, "scrolling": False}
