"""Tests for the before/after comparison component."""

import base64
import json
import re
import subprocess
import textwrap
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
    assert render.call_args.kwargs == {"height": 560, "scrolling": False}


def test_compare_handlers_move_clip_handle_and_aria_together():
    with patch("streamlit.components.v1.html") as render:
        compare_slider(*_images())

    html = render.call_args.args[0]
    script = re.search(r"<script>(.*?)</script>", html, re.DOTALL).group(1)
    harness = textwrap.dedent(
        f"""
        function element() {{
          const listeners = {{}};
          return {{
            style: {{}}, attrs: {{}},
            addEventListener(type, callback) {{ listeners[type] = callback; }},
            dispatch(type, event) {{ listeners[type](event); }},
            setAttribute(name, value) {{ this.attrs[name] = String(value); }},
            getBoundingClientRect() {{ return {{ left: 0, width: 200 }}; }},
            setPointerCapture() {{}},
          }};
        }}
        const elements = {{ compare: element(), after: element(), handle: element() }};
        global.document = {{ getElementById(id) {{ return elements[id]; }} }};
        {script}
        let prevented = false;
        elements.compare.dispatch('keydown', {{
          key: 'ArrowRight', preventDefault() {{ prevented = true; }}
        }});
        const keyboard = {{
          clip: elements.after.style.clipPath,
          left: elements.handle.style.left,
          aria: elements.compare.attrs['aria-valuenow'],
          prevented,
        }};
        elements.compare.dispatch('pointerdown', {{ clientX: 40, pointerId: 1 }});
        elements.compare.dispatch('pointermove', {{ clientX: 150, pointerId: 1 }});
        elements.compare.dispatch('pointerup', {{}});
        const pointer = {{
          clip: elements.after.style.clipPath,
          left: elements.handle.style.left,
          aria: elements.compare.attrs['aria-valuenow'],
        }};
        console.log(JSON.stringify({{ keyboard, pointer }}));
        """
    )
    result = subprocess.run(
        ["node", "-e", harness], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stderr
    state = json.loads(result.stdout)
    assert state["keyboard"] == {
        "clip": "inset(0 0 0 52%)",
        "left": "52%",
        "aria": "52",
        "prevented": True,
    }
    assert state["pointer"] == {
        "clip": "inset(0 0 0 75%)",
        "left": "75%",
        "aria": "75",
    }
