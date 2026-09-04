"""Click-to-enlarge image viewers for detection results.

zoomable_image renders one image; zoomable_row renders several side by side
(the Original | V2 | V3 row). Inline they behave like normal photos — no
scroll hijacking. Clicking a photo opens it alone fullscreen. The row's
"compare side-by-side" button asks you to pick 2 photos, then opens them
fullscreen split evenly, with a sync toggle: synced = zoom/pan locks both
to the same spot, independent = each pane moves on its own. A clear X (or
Esc) always exits. Wheel = zoom toward cursor, drag = pan,
double-click = reset.
"""

import base64
from html import escape as html_escape

import cv2
import streamlit.components.v1 as components

# High-quality JPEG keeps the page responsive with many 1440p+ frames
# (PNG at this size is ~3.5 MB per image; this is ~0.4 MB, no visible loss).
_JPEG_QUALITY = 92

_TEMPLATE = """
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600&display=swap">
<style>
  html, body { margin: 0; background: transparent; font-family: "IBM Plex Sans", system-ui, sans-serif;
               color: #EDEAE4; }
  /* padding-top reserves a band for the compare button, which used to sit on
     top of the last pane's label and made it unreadable at four panes.
     border-box keeps the reserved band inside the height the caller asked for. */
  #root { position: relative; width: 100%; height: __HEIGHT__px; display: flex;
          flex-direction: column; padding-top: 26px; box-sizing: border-box; }
  #root:fullscreen { background: #1A1917; }
  #row { flex: 1; display: flex; gap: 10px; min-height: 0; }
  #root:fullscreen #row { padding: 10px; }
  .pane { flex: 1; display: flex; flex-direction: column; min-width: 0; min-height: 0; }
  .plabel { font-weight: 600; font-size: 15px; padding: 0 2px 6px 2px; white-space: nowrap;
            overflow: hidden; text-overflow: ellipsis; }
  .canvas { position: relative; flex: 1; min-height: 0; overflow: hidden; cursor: zoom-in;
            background: #0E0D0C; border: 1px solid #3A3730; border-radius: 2px; }
  #root.picking .canvas { cursor: pointer; outline: 2px dashed #F2C200; outline-offset: -2px; }
  #root.active .canvas { cursor: grab; }
  #root.active.grabbing .canvas { cursor: grabbing; }
  .canvas img { position: absolute; top: 0; left: 0; transform-origin: 0 0;
                user-select: none; -webkit-user-drag: none; }
  /* Wrapping, not ellipsis. These captions are the explanation of each
     pipeline stage; at four panes on a 1440 px screen every one of them was
     truncated mid-sentence, which is the one thing they exist not to be. */
  .pcap { color: #75705F; font-size: 13px; padding: 5px 2px 0 2px; line-height: 1.35; }
  .badge { display: none; position: absolute; top: 8px; left: 8px; z-index: 5; width: 30px;
           height: 30px; border-radius: 50%; background: #F2C200; color: #1A1917; font-weight: 700;
           font-size: 16px; text-align: center; line-height: 30px; }
  .chint { position: absolute; right: 8px; bottom: 6px; z-index: 5; color: #EDEAE4;
           font-size: 12px; background: rgba(14, 13, 12, 0.82); padding: 2px 8px;
           border-radius: 2px; pointer-events: none; }
  #root.active .chint, #root.picking .chint { display: none; }
  #cmpBtn { position: absolute; top: 0; right: 0; z-index: 6; border: 1px solid #3A3730;
            border-radius: 2px; cursor: pointer; background: #242220; color: #EDEAE4;
            font-size: 12.5px; padding: 4px 10px; }
  #cmpBtn:hover { background: #3A3730; }
  #root.active #cmpBtn, #root.picking #cmpBtn { display: none; }
  #syncBtn { display: none; position: absolute; top: 22px; right: 74px; z-index: 9;
             border: none; border-radius: 17px; cursor: pointer; height: 34px;
             background: rgba(36, 34, 32, 0.94); color: #EDEAE4; font-size: 13px;
             padding: 0 14px; box-shadow: 0 2px 10px rgba(0,0,0,0.5); }
  #syncBtn:hover { background: rgba(58, 55, 48, 0.97); }
  #root.active.compare #syncBtn { display: block; }
  #closeBtn { display: none; position: absolute; top: 14px; right: 14px; z-index: 9;
              width: 46px; height: 46px; border: none; border-radius: 50%; cursor: pointer;
              background: rgba(237, 234, 228, 0.94); color: #1A1917; font-size: 22px;
              font-weight: 700; line-height: 1; box-shadow: 0 2px 10px rgba(0,0,0,0.5); }
  #closeBtn:hover { background: #F2C200; }
  #root.active #closeBtn { display: block; }
  #hint { display: none; position: absolute; left: 50%; transform: translateX(-50%);
          bottom: 10px; z-index: 8; color: #C9C6BC; font-size: 13px;
          background: rgba(14, 13, 12, 0.85); padding: 4px 12px; border-radius: 2px;
          pointer-events: none; white-space: nowrap; }
  #root.active #hint, #root.picking #hint { display: block; }
</style>
<div id="root">
  __CMPBTN__
  <button id="syncBtn"></button>
  <button id="closeBtn" title="Exit (Esc)">&#10005;</button>
  <div id="row">__PANES__</div>
  <div id="hint"></div>
</div>
<script>
  const root = document.getElementById('root');
  const closeBtn = document.getElementById('closeBtn');
  const cmpBtn = document.getElementById('cmpBtn');
  const syncBtn = document.getElementById('syncBtn');
  const hint = document.getElementById('hint');
  const panes = Array.from(root.querySelectorAll('.pane'));
  const canvases = panes.map(p => p.querySelector('.canvas'));
  const imgs = panes.map(p => p.querySelector('img'));
  const badges = canvases.map(c => {
    const b = document.createElement('div'); b.className = 'badge'; c.appendChild(b);
    const h = document.createElement('div'); h.className = 'chint';
    h.innerHTML = '&#x26F6; click to enlarge'; c.appendChild(h);
    return b;
  });

  const ZOOM_HINT = 'scroll = zoom &nbsp;|&nbsp; drag = pan &nbsp;|&nbsp; double-click = reset &nbsp;|&nbsp; Esc or &#10005; = exit';
  const PICK_HINT = 'pick 2 images to compare &nbsp;|&nbsp; Esc = cancel';

  // mode: 'inline' | 'picking' | 'active'; per-pane transforms so panes can
  // move independently; when synced, every visible pane gets the same one.
  let mode = 'inline', synced = false, picked = [];
  const T = panes.map(() => ({ s: 1, min: 1, x: 0, y: 0 }));
  let dragging = false, moved = 0, lastX = 0, lastY = 0, lastPane = 0;

  function visibleIdx() {
    return panes.map((p, i) => i).filter(i => panes[i].style.display !== 'none');
  }
  function apply(i) {
    imgs[i].style.transform = `translate(${T[i].x}px, ${T[i].y}px) scale(${T[i].s})`;
  }
  function clampPan(i) {
    const w = imgs[i].naturalWidth * T[i].s, h = imgs[i].naturalHeight * T[i].s;
    const W = canvases[i].clientWidth, H = canvases[i].clientHeight;
    T[i].x = w <= W ? (W - w) / 2 : Math.min(0, Math.max(W - w, T[i].x));
    T[i].y = h <= H ? (H - h) / 2 : Math.min(0, Math.max(H - h, T[i].y));
  }
  function resetPane(i) {
    if (!imgs[i].naturalWidth || !canvases[i].clientWidth) return;
    T[i].min = Math.min(canvases[i].clientWidth / imgs[i].naturalWidth,
                        canvases[i].clientHeight / imgs[i].naturalHeight);
    T[i].s = T[i].min; T[i].x = 0; T[i].y = 0; clampPan(i); apply(i);
  }
  function resetAll() { visibleIdx().forEach(resetPane); }
  function zoomPane(i, cx, cy, factor) {
    const ns = Math.min(Math.max(T[i].s * factor, T[i].min), 12);
    T[i].x = cx - (cx - T[i].x) * (ns / T[i].s);
    T[i].y = cy - (cy - T[i].y) * (ns / T[i].s);
    T[i].s = ns; clampPan(i); apply(i);
  }
  function paneAt(x) {
    const vis = visibleIdx();
    for (const i of vis) {
      const r = canvases[i].getBoundingClientRect();
      if (x >= r.left && x <= r.right) return i;
    }
    return vis[0];
  }
  function copyTransform(from) {
    visibleIdx().forEach(i => { if (i !== from) { T[i] = { ...T[from] }; clampPan(i); apply(i); } });
  }
  function showOnly(keep) {
    panes.forEach((p, i) => p.style.display = (keep === null || keep.includes(i)) ? '' : 'none');
  }
  function setSynced(v) {
    synced = v;
    syncBtn.innerHTML = v ? '&#128279; synced &mdash; move together' : '&#128275; independent &mdash; move separately';
    if (v && visibleIdx().length > 1) copyTransform(lastPane);
  }
  function enterFs(keep) {
    showOnly(keep);
    root.classList.toggle('compare', keep === null || keep.length > 1);
    hint.innerHTML = ZOOM_HINT;
    const activate = () => { mode = 'active'; root.classList.add('active'); setTimeout(resetAll, 60); };
    if (document.fullscreenEnabled && !document.fullscreenElement) {
      root.requestFullscreen().then(() => { mode = 'active'; }).catch(activate);
    } else activate();
  }
  function backToInline() {
    mode = 'inline'; picked = [];
    root.classList.remove('active', 'picking', 'compare');
    badges.forEach(b => b.style.display = 'none');
    showOnly(null); setTimeout(resetAll, 60);
  }
  function exit() {
    if (document.fullscreenElement) document.exitFullscreen();
    else backToInline();
  }
  document.addEventListener('fullscreenchange', () => {
    if (document.fullscreenElement) {
      mode = 'active'; root.classList.add('active'); setTimeout(resetAll, 100);
    } else backToInline();
  });

  imgs[0].complete ? resetAll() : imgs[0].addEventListener('load', resetAll);
  window.addEventListener('resize', () => setTimeout(resetAll, 50));

  root.addEventListener('wheel', e => {
    if (mode !== 'active') return;  // never hijack page scrolling while inline
    e.preventDefault();
    const i = paneAt(e.clientX);
    lastPane = i;
    const r = canvases[i].getBoundingClientRect();
    const cx = e.clientX - r.left, cy = e.clientY - r.top;
    const f = e.deltaY < 0 ? 1.25 : 0.8;
    if (synced) visibleIdx().forEach(j => zoomPane(j, cx, cy, f));
    else zoomPane(i, cx, cy, f);
  }, { passive: false });

  root.addEventListener('pointerdown', e => {
    if (e.target === closeBtn || e.target === cmpBtn || e.target === syncBtn) return;
    dragging = true; moved = 0; lastX = e.clientX; lastY = e.clientY;
    lastPane = paneAt(e.clientX);
    if (mode === 'active') { root.classList.add('grabbing'); root.setPointerCapture(e.pointerId); }
  });
  root.addEventListener('pointermove', e => {
    if (!dragging) return;
    moved += Math.abs(e.clientX - lastX) + Math.abs(e.clientY - lastY);
    if (mode === 'active') {
      const dx = e.clientX - lastX, dy = e.clientY - lastY;
      const move = i => { T[i].x += dx; T[i].y += dy; clampPan(i); apply(i); };
      if (synced) visibleIdx().forEach(move); else move(lastPane);
    }
    lastX = e.clientX; lastY = e.clientY;
  });
  root.addEventListener('pointerup', () => { dragging = false; root.classList.remove('grabbing'); });

  canvases.forEach((c, i) => c.addEventListener('click', () => {
    if (moved >= 6) return;  // a drag is not a click
    if (mode === 'inline') enterFs([i]);
    else if (mode === 'picking' && !picked.includes(i)) {
      picked.push(i);
      badges[i].textContent = picked.length; badges[i].style.display = 'block';
      if (picked.length === 2) {
        const keep = [...picked];
        badges.forEach(b => b.style.display = 'none');
        root.classList.remove('picking');
        enterFs(keep);
      }
    }
  }));
  root.addEventListener('dblclick', () => {
    if (mode !== 'active') return;
    if (synced) resetAll(); else resetPane(lastPane);
  });
  closeBtn.addEventListener('click', exit);
  if (cmpBtn) cmpBtn.addEventListener('click', () => {
    if (panes.length === 2) { enterFs([0, 1]); return; }
    mode = 'picking'; picked = [];
    root.classList.add('picking'); hint.innerHTML = PICK_HINT;
  });
  document.addEventListener('keydown', e => {
    if (e.key !== 'Escape') return;
    if (mode === 'picking') backToInline();
    else if (mode === 'active' && !document.fullscreenElement) exit();
  });
  setSynced(false);
  syncBtn.addEventListener('click', () => setSynced(!synced));
</script>
"""


def encode_jpeg_b64(img_bgr) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return base64.b64encode(buf.tobytes()).decode()


def zoomable_image(
    img_bgr, caption: str = "", label: str = "", height: int = 560
) -> None:
    """Render one BGR image that enlarges to fullscreen when clicked."""
    zoomable_row([(img_bgr, label, caption)], height=height)


def zoomable_row(items, height: int = 360) -> None:
    """Render BGR images side by side with pick-2 fullscreen compare.

    items: list of (img_bgr, label, caption) tuples.
    """
    panes = []
    for img, label, caption in items:
        # The label and caption are already the honest description of the panel
        # ("The road surface" / "Pavement only - sky, verge and the car's own
        # bonnet out"), so the alt text is built from them rather than invented.
        # Without it these four panels are the only unlabelled images in the app,
        # and they are the ones carrying the argument.
        alt = html_escape(
            " - ".join(p for p in (label, caption) if p) or "Detector stage"
        )
        panes.append(
            '<div class="pane">'
            + (f'<div class="plabel">{label}</div>' if label else "")
            + f'<div class="canvas"><img draggable="false" alt="{alt}"'
            + f' src="data:image/jpeg;base64,{encode_jpeg_b64(img)}"></div>'
            + (f'<div class="pcap">{caption}</div>' if caption else "")
            + "</div>"
        )
    cmp_btn = (
        '<button id="cmpBtn" title="Pick 2 images to view fullscreen side-by-side">'
        "&#x26F6; compare side-by-side</button>"
        if len(items) >= 2
        else ""
    )
    html = (
        _TEMPLATE.replace("__HEIGHT__", str(height))
        .replace("__PANES__", "".join(panes))
        .replace("__CMPBTN__", cmp_btn)
    )
    components.html(html, height=height)
