"""Draggable before/after image comparison for Streamlit."""

from html import escape

import streamlit.components.v1 as components

from app.ui import ACCENT, GROUND, INK, PANEL, RULE
from app.viewer import encode_jpeg_b64


def compare_slider(
    before_bgr,
    after_bgr,
    height: int = 560,
    labels=("Before", "After"),
):
    """Render two BGR images behind an accessible clip-path slider."""
    before_label, after_label = (escape(str(label), quote=True) for label in labels)
    before_src = encode_jpeg_b64(before_bgr)
    after_src = encode_jpeg_b64(after_bgr)

    markup = f"""
<style>
  html, body {{ margin: 0; background: transparent; }}
  .compare {{
    position: relative; width: 100%; height: {height}px; overflow: hidden;
    box-sizing: border-box; border: 1px solid {RULE}; background: {GROUND};
    font-family: 'IBM Plex Sans', Arial, sans-serif; color: {INK};
    user-select: none; touch-action: none; cursor: ew-resize;
  }}
  .compare:focus-visible {{ outline: 2px solid {ACCENT}; outline-offset: -2px; }}
  /* `contain`, not `cover`. The frames are 16:9 and the hero box is nearer
     2.6:1, so `cover` cropped about a third of the height away -- and the
     detections this component exists to reveal are often near the top and
     bottom edges of the road, which is exactly what got cut. Both images are
     the same size (tests/test_demo_frames.py pins that), so they letterbox
     identically and the wipe still lines up. */
  .compare img {{
    position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain;
    pointer-events: none; -webkit-user-drag: none;
  }}
  .after {{ position: absolute; inset: 0; clip-path: inset(0 0 0 50%); }}
  .handle {{
    position: absolute; z-index: 3; top: 0; bottom: 0; left: 50%;
    width: 3px; background: {ACCENT}; transform: translateX(-50%);
    pointer-events: none;
  }}
  .grip {{
    position: absolute; top: 50%; left: 50%; width: 42px; height: 42px;
    transform: translate(-50%, -50%); border-radius: 50%;
    background: {ACCENT}; color: {GROUND}; border: 3px solid {GROUND};
    display: grid; place-items: center; font-size: 19px; font-weight: 700;
  }}
  .label {{
    position: absolute; z-index: 2; top: 12px; padding: 6px 9px;
    background: {PANEL}; border: 1px solid {RULE}; color: {INK};
    font-size: 13px; font-weight: 600;
  }}
  .label.before-label {{ left: 12px; }}
  .label.after-label {{ right: 12px; }}
</style>
<div class="compare" id="compare" role="slider" tabindex="0"
  aria-label="Compare {before_label} and {after_label}"
  aria-valuemin="0" aria-valuemax="100" aria-valuenow="50">
  <img src="data:image/jpeg;base64,{before_src}" alt="{before_label}">
  <div class="after" id="after">
    <img src="data:image/jpeg;base64,{after_src}" alt="{after_label}">
  </div>
  <span class="label before-label">{before_label}</span>
  <span class="label after-label">{after_label}</span>
  <div class="handle" id="handle"><span class="grip" aria-hidden="true">&#8596;</span></div>
</div>
<script>
  const compare = document.getElementById('compare');
  const after = document.getElementById('after');
  const handle = document.getElementById('handle');
  let value = 50;
  let dragging = false;

  function setValue(next) {{
    value = Math.max(0, Math.min(100, next));
    after.style.clipPath = `inset(0 0 0 ${{value}}%)`;
    handle.style.left = `${{value}}%`;
    compare.setAttribute('aria-valuenow', Math.round(value));
  }}

  function setFromPointer(event) {{
    const bounds = compare.getBoundingClientRect();
    setValue(((event.clientX - bounds.left) / bounds.width) * 100);
  }}

  compare.addEventListener('pointerdown', event => {{
    dragging = true;
    compare.setPointerCapture(event.pointerId);
    setFromPointer(event);
  }});
  compare.addEventListener('pointermove', event => {{
    if (dragging) setFromPointer(event);
  }});
  compare.addEventListener('pointerup', () => {{ dragging = false; }});
  compare.addEventListener('pointercancel', () => {{ dragging = false; }});
  compare.addEventListener('keydown', event => {{
    const steps = {{ ArrowLeft: -2, ArrowRight: 2, Home: -value, End: 100 - value }};
    if (!(event.key in steps)) return;
    event.preventDefault();
    setValue(value + steps[event.key]);
  }});
</script>
"""
    return components.html(markup, height=height, scrolling=False)
