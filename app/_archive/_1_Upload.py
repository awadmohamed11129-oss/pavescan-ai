"""Upload page — drop in pavement photos for inspection."""

import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

# Add project root to path so we can import src modules
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from app.nav import sidebar_nav
from app.ui import apply_theme, page_header
from src.demo.samples import (
    list_samples,
    load_sample_as_upload,
    reset_for_new_images,
)

st.set_page_config(
    page_title="Upload | PaveScan AI", page_icon=":material/road:", layout="wide"
)
sidebar_nav()
apply_theme()
page_header(
    "Upload Images",
    "Pavement photos from a phone, a dashcam, or any camera.",
)

# File uploader
uploaded_files = st.file_uploader(
    "Drag and drop images here",
    type=["jpg", "jpeg", "png", "tif", "tiff"],
    accept_multiple_files=True,
    help="Upload pavement photos. Supported formats: JPG, PNG, TIFF.",
)

if uploaded_files:
    st.success(f"Uploaded {len(uploaded_files)} image(s)")

    # Store in session state for use in other pages
    prior = st.session_state.get("uploaded_files", [])
    prior_names = {f.name for f in prior}
    new_names = {f.name for f in uploaded_files}
    st.session_state["uploaded_files"] = uploaded_files

    # If the upload set changed, drop any stale detection results + overrides so
    # cluster_id-based override keys don't bleed across different image batches.
    if prior_names != new_names:
        # One definition of "stale per-batch state" (src/demo/samples.py
        # STALE_KEYS). The copy that used to live here had already drifted —
        # it was missing compare_labels.
        reset_for_new_images()

# Preview whatever is actually live in session state, not the uploader's return
# value. st.file_uploader returns [] on any rerun where the visitor did not
# re-drop files, and the built-in sample buttons write straight to session
# state — so reading the widget made this page announce "No images yet" while a
# sample was loaded and ready to run.
active_files = st.session_state.get("uploaded_files", [])

if active_files:
    cols = st.columns(min(len(active_files), 3))
    for i, file in enumerate(active_files):
        col = cols[i % 3]
        with col:
            # Read image bytes and decode
            file_bytes = np.frombuffer(file.read(), dtype=np.uint8)
            file.seek(0)  # Reset for later use
            image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            st.image(image_rgb, caption=file.name, width="stretch", output_format="PNG")
            st.caption(f"Size: {image.shape[1]}x{image.shape[0]} px")

    st.markdown("---")
    st.info("Head to the **Detection** page to run AI crack detection on your images.")
else:
    st.markdown("""
    ### No images yet

    Upload pavement photos to get started. For best results:
    - Shoot **perpendicular to the road surface** when possible (top-down framing reads cracks best)
    - **JPEG or PNG** format recommended
    - Higher resolution = better crack detection
    - Good light beats high resolution in bad light
    """)

# Built-in samples. Shown whether or not something is already uploaded — hunting
# for a road photo is friction every single time, and a first-time visitor has
# none at all.
samples = list_samples()
if samples:
    st.markdown("---")
    st.markdown("### Or start from a built-in sample")
    st.caption(
        "Real road photos bundled with the app. Pick one and detection runs "
        "live — three detection models plus a road-surface pass, about two "
        "seconds a photo on a laptop and noticeably slower on the hosted "
        "demo's shared CPU. Nothing to download."
    )
    cols = st.columns(len(samples))
    for col, sample in zip(cols, samples):
        with col, st.container(border=True):
            st.image(str(sample["path"]), width="stretch")
            st.markdown(f"**{sample['label']}**")
            st.caption(sample["hint"])
            if st.button(
                "Use this photo",
                key=f"use_sample_{sample['file']}",
                width="stretch",
            ):
                reset_for_new_images()
                st.session_state["uploaded_files"] = [
                    load_sample_as_upload(sample["path"])
                ]
                st.session_state["run_detection_now"] = True
                st.switch_page("pages/2_Detection.py")
