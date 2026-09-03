"""Try it yourself — the detector on a bundled photo, or on one you bring.

The old Upload page opened with a file picker, which asks a visitor for work
before showing them anything. The old Detection page then made them wait on a
CPU-only ensemble before the first result appeared.

So this page splits the two. The bundled samples are already detected on disk
(``scripts/build_sample_results.py``), so picking one reveals the answer with no
wait at all. Live inference still exists, but only for a photo someone actually
brought, and it says up front what it will cost them.
"""

import json
import sys
from pathlib import Path

import streamlit as st

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

st.set_page_config(
    page_title="Try it yourself | PaveScan AI",
    page_icon=":material/road:",
    layout="wide",
    initial_sidebar_state="auto",
)

import cv2
import numpy as np

from app.components.compare import compare_slider
from app.nav import sidebar_nav
from app.ui import apply_theme
from src.demo.samples import SAMPLES_DIR, list_samples
from src.deploy.memory_budget import live_inference_fits, why_not

sidebar_nav()
apply_theme()

DETECTED_DIR = SAMPLES_DIR / "detected"
_PANEL_HEIGHT = 430

st.markdown("#### Try it yourself")

sample_tab, own_tab = st.tabs(["A photo we ship", "A photo you bring"])


def _reveal(original, found, found_caption: str) -> None:
    """Same wipe as the Overview hero, same refusal to say "before / after"."""
    compare_slider(
        original,
        found,
        height=_PANEL_HEIGHT,
        labels=("The photo", "What the model found"),
    )
    st.caption(found_caption)


with sample_tab:
    samples = list_samples()
    if not samples:
        st.info("No sample photos are bundled with this checkout.")
    else:
        labels = [entry["label"] for entry in samples]
        chosen_label = st.pills(
            "Pick one",
            options=labels,
            default=labels[0],
            label_visibility="collapsed",
        )
        entry = next((e for e in samples if e["label"] == chosen_label), samples[0])

        stem = Path(entry["file"]).stem
        render_path = DETECTED_DIR / f"{stem}.jpg"
        result_path = DETECTED_DIR / f"{stem}.json"

        if not render_path.exists() or not result_path.exists():
            st.info(
                "This sample has not been pre-detected yet. Run "
                "`uv run python scripts/build_sample_results.py`."
            )
        else:
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            n = int(payload.get("n_detections", 0))

            # The one number on this page, and it only appears once there is a
            # result to attach it to. The clean-road control legitimately reads
            # zero, and saying so plainly is the point of shipping it.
            st.markdown(
                f"### {n} defects found" if n else "### Nothing found — sound pavement"
            )
            st.caption(entry["hint"])

            _reveal(
                cv2.imread(str(entry["path"])),
                cv2.imread(str(render_path)),
                f"{n} detection(s) · {payload.get('preset', '')}",
            )

            with st.expander("Details — what it was run with"):
                st.caption(
                    "These renders are produced ahead of time so this page "
                    "costs a visitor nothing. The settings below are the app's "
                    "own defaults, not a tuned-for-the-demo configuration."
                )
                st.json(payload.get("settings", {}), expanded=False)
                if payload.get("detections"):
                    st.dataframe(
                        [
                            {
                                "Type": d.get("class_name"),
                                "Confidence": f"{d.get('confidence', 0):.1%}",
                                "Severity": str(d.get("severity", "")).upper(),
                                "Priority": d.get("safety_priority"),
                            }
                            for d in payload["detections"]
                        ],
                        width="stretch",
                        hide_index=True,
                    )

with own_tab:
    st.caption(
        "Detection runs here and there is no GPU behind it, so a photo takes "
        "about a minute. Nothing is uploaded anywhere — it runs in this session "
        "and is gone when you close the tab."
    )

    # Off unless the deployment declares a budget, so local and Docker are
    # untouched. On a container sized near Streamlit Cloud's documented 690 MB
    # floor, one ensemble run (measured peak 1823 MB) does not fail politely —
    # it gets the process killed, and the demo goes with it for every visitor.
    if not live_inference_fits():
        st.info(why_not())
        uploaded = None
    else:
        uploaded = st.file_uploader(
            "A road photo",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=False,
        )

    if uploaded is not None:
        raw = cv2.imdecode(
            np.frombuffer(uploaded.getvalue(), np.uint8), cv2.IMREAD_COLOR
        )
        if raw is None:
            st.error("That file could not be read as an image.")
        else:
            st.image(raw[:, :, ::-1], width="stretch")
            if st.button("Run the detector", type="primary", width="stretch"):
                # Imported here, not at module scope: this is the only path in
                # the whole app that loads YOLO weights, and putting the import
                # at the top would drag torch into every rerun of a page that
                # never runs inference.
                from scripts.fetch_weights import (
                    ensure_weights_present,
                    list_missing_or_invalid,
                )
                from src.detection.model import (
                    classify_all_detections,
                    load_ensemble_models,
                    run_ensemble_inference,
                )
                from src.detection.presets import DEFAULT_PRESET, DETECTION_PRESETS

                if list_missing_or_invalid():
                    with st.spinner(
                        "First run: downloading the model weights (232.5 MB)."
                    ):
                        ensure_weights_present()

                values = DETECTION_PRESETS[DEFAULT_PRESET]["values"]
                with st.spinner("Running the ensemble — about a minute."):
                    models, model_paths = load_ensemble_models(
                        values["ensemble_version"]
                    )
                    result = run_ensemble_inference(
                        models,
                        raw,
                        confidence=values["confidence"],
                        imgsz=values["imgsz"],
                        augment=values["use_tta"],
                        use_sahi=values["use_sahi"],
                        sahi_slice_size=values["sahi_slice_size"],
                        model_paths=model_paths,
                        road_gating=True,
                        flag_shadows=values["flag_shadows"],
                        flag_manholes=values["flag_manholes"],
                        flag_potholes=values["flag_potholes"],
                    )
                    detections = classify_all_detections(
                        result["detections"], raw.shape
                    )

                st.markdown(
                    f"### {len(detections)} defects found"
                    if detections
                    else "### Nothing found on this photo"
                )
                _reveal(
                    raw,
                    result["annotated_image"],
                    f"{len(detections)} detection(s) · {DEFAULT_PRESET}",
                )
                st.caption(
                    "A single photo has no GPS and no length, so it is not "
                    "scored — PCI needs a route. Use the dashcam path for that."
                )
