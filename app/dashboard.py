"""PaveScan AI — Main Streamlit Dashboard."""

import sys
from pathlib import Path

import streamlit as st

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from scripts.fetch_weights import ensure_weights_present, list_missing_or_invalid
from src.demo.samples import demo_scan_available, load_demo_scan

if list_missing_or_invalid():
    with st.spinner(
        "First-time setup: downloading model weights (~120 MB). "
        "This takes about a minute on a fast connection..."
    ):
        ensure_weights_present()

_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
_AVAILABLE_VERSIONS = []
if (_MODELS_DIR / "pavescan_crack_seg.pt").exists():
    _AVAILABLE_VERSIONS.append("V1")
if (_MODELS_DIR / "pavescan_crack_seg_v2.pt").exists():
    _AVAILABLE_VERSIONS.append("V2")
_VERSIONS_LABEL = "+".join(_AVAILABLE_VERSIONS) if _AVAILABLE_VERSIONS else "none"

st.set_page_config(
    page_title="PaveScan AI",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("PaveScan AI")
st.subheader("Automated pavement inspection from phone or dashcam footage")

st.markdown("---")

# Overview cards
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Pipeline", "Upload → Detect")
    st.caption("Drop in pavement photos")

with col2:
    st.metric("AI Model", f"YOLO11-seg ({_VERSIONS_LABEL})")
    st.caption("Crack detection & segmentation")

with col3:
    st.metric("Standard", "ASTM D6433")
    st.caption("Pavement Condition Index")

with col4:
    st.metric("Output", "PDF Report")
    st.caption("Professional inspection report")

st.markdown("---")

st.markdown("""
### How It Works

1. **Upload** — Drop in pavement photos from a phone, dashcam, or any camera
2. **Detect** — AI identifies cracks, potholes, and surface defects
3. **Map** — View detections on an interactive map with severity heatmap
4. **Report** — Generate a professional PDF inspection report with PCI scores

### Get Started

Use the **sidebar** to navigate between pages, or click below:
""")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.page_link("pages/1_Upload.py", label="Upload Images", icon="📤")
with col2:
    st.page_link("pages/2_Detection.py", label="Run Detection", icon="🔍")
with col3:
    st.page_link("pages/3_Map.py", label="View Map", icon="🗺️")
with col4:
    st.page_link("pages/4_Report.py", label="Generate Report", icon="📄")

# Two no-setup entry points. st.page_link above is pure navigation and can't run
# a callback, so these have to be buttons: the demo needs to load the bundled
# scan into session state before it switches page.
st.markdown("##### No photos of your own?")
demo_col, sample_col = st.columns(2)

with demo_col:
    if demo_scan_available():
        if st.button("▶ See it in action", type="primary", width="stretch"):
            # This button is the product's first impression. A truncated or
            # hand-edited results.json would otherwise render a raw traceback
            # here. Parsing happens before any session state is cleared, so a
            # failed load leaves whatever the visitor already had intact.
            try:
                load_demo_scan()
            except (OSError, ValueError, KeyError, TypeError) as exc:
                st.error(f"The bundled demo could not be loaded: {exc}")
            else:
                st.switch_page("pages/3_Map.py")
        st.caption(
            "A real 3.5 km Toronto dashcam drive, already processed — 385 defects "
            "on the map with a full PCI report. Nothing to wait for."
        )

with sample_col:
    if st.button("🖼 Try a sample photo", width="stretch"):
        st.switch_page("pages/1_Upload.py")
    st.caption(
        "Pick a bundled road photo and watch the AI run on it live. Or upload your own."
    )

st.markdown("---")
st.caption(
    "PaveScan AI | Built with YOLO11, Streamlit, and Python | ASTM D6433 Compliant"
)
