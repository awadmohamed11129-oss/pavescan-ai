"""PaveScan AI — Main Streamlit Dashboard."""

import sys
from pathlib import Path

import streamlit as st

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

# set_page_config must be the first Streamlit call, and it is the only place the
# browser tab title and favicon get set for this page. It runs before the weight
# check below so a first-run download spinner can never precede it.
st.set_page_config(
    page_title="PaveScan AI",
    page_icon=":material/road:",
    layout="wide",
    # "auto", not "expanded": Streamlit keeps the sidebar open on a desktop but
    # collapses it under ~768 px. Forcing it expanded meant the app opened on a
    # phone with the nav covering the entire page.
    initial_sidebar_state="auto",
)

from app.nav import sidebar_nav
from app.ui import apply_theme, page_header
from scripts.fetch_weights import ensure_weights_present, list_missing_or_invalid
from src.demo.samples import demo_scan_available, load_demo_scan


@st.cache_resource(show_spinner=False)
def _weights_ready() -> bool:
    """Verify the model weights once per server process.

    list_missing_or_invalid() sha256s every weight file (232.5 MB across five
    files). At module scope that ran on every rerun; cache_resource makes it run
    once per process, which matters most on a cold cloud disk. The check itself
    stays in scripts/fetch_weights.py — one source of truth for first-run
    download detection.
    """
    if list_missing_or_invalid():
        with st.spinner(
            "First-time setup: downloading model weights (232.5 MB). "
            "This takes about a minute on a fast connection..."
        ):
            ensure_weights_present()
    return True


_weights_ready()
sidebar_nav()
apply_theme()

_MODELS_DIR = project_root / "models"
_AVAILABLE_VERSIONS = []
if (_MODELS_DIR / "pavescan_crack_seg.pt").exists():
    _AVAILABLE_VERSIONS.append("V1")
if (_MODELS_DIR / "pavescan_crack_seg_v2.pt").exists():
    _AVAILABLE_VERSIONS.append("V2")
_VERSIONS_LABEL = "+".join(_AVAILABLE_VERSIONS) if _AVAILABLE_VERSIONS else "none"

page_header(
    "PaveScan AI",
    "Automated pavement inspection from phone or dashcam footage",
)

st.markdown("---")

# The proof band. Every figure here is measured from the drive that ships with
# the app — see data/demo/demo_scan/results.json — not an illustrative number.
st.markdown("##### A real Toronto drive, already scored")

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Route scored", "3.6 km")
    # 6, not 7: manifest.json marks exactly one clip contiguous_with_prev,
    # so the seven clips join into six stretches. One of those six is a single
    # frame that measures no length, which is why the scored route is five.
    # No time-of-day claim goes here -- clip filename timestamps are the
    # camera's internal clock (src/video/gps.py:40), hours off local and not
    # recoverable.
    #
    # 3.6 km, not 3.5: 3,571 m is the length the sample units and the reporting
    # segments actually tile. The ingest manifest's odometer reads 3,489 m over
    # the same drive; B-Phase 5 measured why and picked this one. See
    # goals/active/2026-08-28-lane-b-LEDGER.md, B-Phase 5.
    st.caption("7 dashcam clips · 6 stretches · 3,571 m scored")
with col2:
    st.metric("Frames analysed", "693")
    st.caption("GPS-sampled every 5 m")
with col3:
    st.metric("Unique defects", "385")
    st.caption("613 raw sightings, deduplicated")
with col4:
    # Value and rating are split so the number survives a narrow column: at
    # 390 px "85 · Good" truncated to "85 · ...".
    #
    # The caption names the METHOD rather than a segment length. Under the old
    # scorer the same route read 89 / 68 / 37 at 25 / 100 / 300 m segments, so a
    # bare number was close to meaningless and the length had to travel with it.
    # The density scorer measures distress over a fixed sample-unit grid, so the
    # score no longer moves: 85 at 25, 50, 100, 150, 200, 300 and 500 m.
    # Reproduce: segment_pci(exclude_manhole_suspects(defects), coords, L) then
    # network_pci(...) over data/demo/demo_scan/results.json.
    #
    # 85 survived B-Phase 5 tiling the sample-unit grid per driven run (56 units
    # became 55, four of which had straddled a clip seam). It was not held
    # there: the length-weighted exact value moved 84.8510 -> 84.9234.
    st.metric("Network PCI", "85")
    st.caption("Good · distress density over a fixed sample-unit grid")

if demo_scan_available():
    if st.button("▶ Open the finished drive", type="primary", width="stretch"):
        # This button is the product's first impression. A truncated or
        # hand-edited results.json would otherwise render a raw traceback here.
        # Parsing happens before any session state is cleared, so a failed load
        # leaves whatever the visitor already had intact.
        try:
            load_demo_scan()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            st.error(f"The bundled demo could not be loaded: {exc}")
        else:
            st.switch_page("pages/3_Map.py")
    st.caption(
        "Already processed — the map, the per-segment PCI report and the defect "
        "gallery all load from bundled results. No upload, no detection run."
    )

st.markdown("---")

st.markdown("### Two ways in")

photo_col, video_col = st.columns(2)

with photo_col:
    st.markdown("**Photos** — a handful of images from a phone or any camera.")
    st.markdown(
        "Upload → the ensemble runs → review and correct the severity calls → "
        "export a PDF. Detection runs live here, so this one costs you a wait."
    )
    if st.button("Try a bundled sample photo", width="stretch"):
        st.switch_page("pages/1_Upload.py")
    st.caption("Four road photos ship with the app, including a clean one.")

with video_col:
    st.markdown("**Dashcam video** — a whole street, hands-off.")
    st.markdown(
        "Drop in `.TS` clips and a background worker pulls GPS from the "
        "dashcam's own telemetry, OCRs the burned-in on-screen display for "
        "longitude, samples a frame every 5 m, runs detection headless, and "
        "merges repeat sightings of one defect into a single record."
    )
    st.page_link(
        "pages/5_Scans.py",
        label="Dashcam scans",
        icon=":material/videocam:",
        width="stretch",
    )
    st.caption("Resumable and crash-safe — it survives a browser refresh.")

st.markdown("---")

st.markdown("""
### How it works

1. **Capture** — pavement photos, or dashcam clips of a whole route
2. **Detect** — an ensemble of segmentation and detection models finds cracks,
   potholes and surface defects, with road-surface gating so anything that is
   not pavement is ignored
3. **Judge** — trained filters flag likely shadows and utility covers so they do
   not inflate the score; on the bundled drive that excludes 8 covers, leaving
   377 of 385 defects scored
4. **Review** — you can override any severity call, and the report records which
   calls were AI-suggested and which a human reviewed
5. **Report** — a PDF with PCI scored as distress density over a fixed
   sample-unit grid, a defect inventory and a maintenance plan grouped by
   urgency
""")

st.markdown("---")
st.caption(
    f"PaveScan AI | YOLO11 ({_VERSIONS_LABEL}) + SegFormer road gating | "
    "Streamlit | Severity and PCI are ASTM D6433-informed"
)
