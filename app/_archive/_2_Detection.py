"""Detection page — run YOLO crack detection on uploaded images."""

import sys
from pathlib import Path

import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from app.nav import sidebar_nav
from app.ui import (
    ACCENT,
    INK,
    LABEL,
    NOTE,
    PANEL,
    PRIORITY_INK,
    apply_theme,
    ink_on,
    page_header,
    priority_tiles,
)
from app.viewer import zoomable_image, zoomable_row
from src.detection.clustering import apply_priority_overrides
from src.detection.hood_calibration import hood_mask_for_batch
from src.detection.manhole_filter import judge_status as _manhole_judge_status
from src.detection.model import (
    MODEL_VERSIONS,
    MODELS_DIR,
    SAFETY_PRIORITIES,
    compute_iou,
    list_available_models,
    load_ensemble_models,
    load_model,
    run_ensemble_inference,
    run_inference,
    summarize_detections,
)
from src.detection.pothole_filter import judge_status as _pothole_judge_status
from src.detection.presets import CUSTOM_PRESET, DEFAULT_PRESET, DETECTION_PRESETS
from src.detection.road_gating import ROAD_MODEL_FILE
from src.detection.shadow_filter import judge_status as _shadow_judge_status
from src.reporting.counts import defect_counts
from src.reporting.pci import exclude_manhole_suspects

st.set_page_config(
    page_title="Detection | PaveScan AI", page_icon=":material/road:", layout="wide"
)
sidebar_nav()
apply_theme()


# src/ must stay streamlit-free (headless workers import it too), so the caching
# lives here at the call site. Without it, every rerun of this page — every
# slider nudge — reloaded all YOLO weights from disk.
@st.cache_resource(show_spinner=False)
def _cached_ensemble(version: str):
    return load_ensemble_models(version=version)


@st.cache_resource(show_spinner=False)
def _cached_model(path: str):
    return load_model(str(path))


def _judge_caption(state: str, label: str, filename: str) -> None:
    if state == "absent":
        st.caption(f"{label} flagging requires `{filename}` in `models/`.")
    elif state == "unloadable":
        st.caption(
            f":red[`{filename}` is present but could not be loaded, so {label.lower()} "
            "flagging is off. The file is likely corrupt — re-download the weights.]"
        )


page_header(
    "AI Crack Detection",
    "Ensemble inference with road-surface gating. Severity is D6433-informed.",
)

# Consumed here, at the top, not next to the Run button: several st.stop() paths
# below (model load failure — real on the RAM-tight cloud tier) would otherwise
# leave the flag set, and the NEXT visit to this page would auto-run a detection
# the visitor never asked for.
_auto_run = st.session_state.pop("run_detection_now", False)

# Seed inference-knob state so the preset callback and the widgets share one
# source of truth. setdefault re-seeds keys Streamlit cleaned up when a
# conditional widget (SAHI tile size) wasn't rendered on the previous run.
for _knob, _default in DETECTION_PRESETS[DEFAULT_PRESET]["values"].items():
    st.session_state.setdefault(_knob, _default)
st.session_state.setdefault("detection_preset", DEFAULT_PRESET)
# Road gating is not a preset knob — presets never touch it. Default ON since
# 2026-08-17: fail-open proved safe (G4: phone eval 113/113 zero loss via sky
# scene guard; dashcam A/B audit clean — see road-gating ledger).
st.session_state.setdefault("use_road_gating", True)


def _apply_preset():
    """Copy the chosen preset's values into the knob widgets' session state."""
    chosen = st.session_state["detection_preset"]
    if chosen == CUSTOM_PRESET:
        return
    for knob, value in DETECTION_PRESETS[chosen]["values"].items():
        st.session_state[knob] = value


def _knob_touched():
    """Any manual knob change means the settings no longer match a preset."""
    st.session_state["detection_preset"] = CUSTOM_PRESET


# Set inside the sidebar, raised in the main body — st.stop() called from
# within `with st.sidebar:` renders a blank main area with the only explanation
# hidden in the sidebar.
_startup_error: str | None = None

# Sidebar controls
with st.sidebar:
    st.header("Detection Settings")

    # This page had 16 controls, 13 of them visible by default, and it is the
    # second page a visitor sees. Everything an expert knob does is still
    # reachable — it just keeps its preset value instead of competing for
    # attention on first contact.
    expert = st.toggle(
        "Expert controls",
        value=False,
        key="expert_controls",
        help=(
            "Off: preset, confidence and the display filters. "
            "On: model selection, resolution, TTA, SAHI, WBF, road gating and "
            "the shadow/manhole judges. Hidden knobs keep their preset values."
        ),
    )

    v2_seg_present = (MODELS_DIR / MODEL_VERSIONS["v2"]["seg"]).exists()
    new_det_present = (MODELS_DIR / MODEL_VERSIONS["v3"]["det"]).exists()

    if expert:
        mode_options = ["Ensemble (Both Models)", "Compare Versions", "Single Model"]
        mode = st.radio(
            "Detection Mode",
            options=mode_options,
            index=0,
            key="detection_mode",
            help=(
                "Ensemble merges seg + det for best coverage. Compare runs two "
                "model versions side-by-side and loads 4-5 models at once "
                "(~1.5-2 GB peak — it can exhaust a free-tier container). "
                "Single uses one model."
            ),
        )
    else:
        mode = "Ensemble (Both Models)"

    _prev_detection_mode = st.session_state.get("_prev_detection_mode")
    if (
        _prev_detection_mode is not None
        and _prev_detection_mode != mode
        and mode != "Compare Versions"
    ):
        for _stale_key in (
            "compare_mode",
            "detection_results_v1",
            "detection_results_v2",
            "compare_timing",
            "compare_active_version",
            "compare_labels",
        ):
            st.session_state.pop(_stale_key, None)
    st.session_state["_prev_detection_mode"] = mode

    if mode == "Compare Versions" and not v2_seg_present:
        _startup_error = (
            f"V2 model not found. Drop `{MODEL_VERSIONS['v2']['seg']}` into "
            "`models/` and reload."
        )

    if mode == "Compare Versions" and v2_seg_present:
        pair_options = ["V1 vs V2"]
        if new_det_present:
            pair_options.append("V2 vs V3 (new detector)")
            pair_options.append("V2 vs V4 (best of both)")
            pair_options.append("V3 vs V4 (best of both)")
        compare_pair = st.selectbox(
            "Compare Pair",
            options=pair_options,
            key="compare_pair",
            help=(
                "V3 = V2 segmentation + the retrained RDD2022 road-damage detector. "
                "V4 = V2 segmentation + BOTH detectors merged (highest confidence wins)."
            ),
        )
        if compare_pair.startswith("V2 vs V4"):
            left_version, right_version = "v2", "v4"
        elif compare_pair.startswith("V3 vs V4"):
            left_version, right_version = "v3", "v4"
        elif compare_pair.startswith("V2 vs V3"):
            left_version, right_version = "v2", "v3"
        else:
            left_version, right_version = "v1", "v2"
        left_label, right_label = left_version.upper(), right_version.upper()
        if not new_det_present:
            st.caption(
                "V2 vs V3 unlocks once `pavescan_rdd2022_v2.pt` is dropped into `models/`."
            )
        st.caption(
            f"Runs {left_label} and {right_label} ensembles on the same image. "
            f"Map/Report use {right_label} results by default — switch below results."
        )
        st.caption("⚠️ Compare loads 4-5 models (~1.5-2 GB RAM peak).")

    if expert and mode == "Ensemble (Both Models)":
        version_labels = {
            "auto": "Auto (app default)",
            "v1": "V1 — original seg + detector",
            "v2": "V2 — fine-tuned seg + V1 detector",
            "v3": "V3 — V2 seg + new RDD2022 detector",
            "v4": "V4 — Best of Both (V2 seg + both detectors)",
        }
        st.selectbox(
            "Ensemble Version",
            options=list(version_labels),
            key="ensemble_version",
            format_func=lambda v: version_labels[v],
            on_change=_knob_touched,
            help="Which models the ensemble runs. Auto = Best of Both (V4) when the new detector is installed, otherwise V2.",
        )
        if not new_det_present:
            st.caption(
                "V3/V4 require `pavescan_rdd2022_v2.pt` in `models/` — not installed yet. Auto runs as V2 until then."
            )

    selected_model_path = None
    available_models = list_available_models() if expert else []
    model_names = [m["name"] for m in available_models]

    if mode == "Single Model" and model_names:
        selected_name = st.selectbox(
            "Select Model",
            options=model_names,
            index=0,
            help="Choose which model to run.",
        )
        selected_model_path = next(
            m["path"] for m in available_models if m["name"] == selected_name
        )
        info = next(m for m in available_models if m["name"] == selected_name)
        st.caption(
            f"**Type:** {info['task']}  \n"
            f"**Classes ({info['num_classes']}):** {', '.join(info['classes'])}"
        )

    st.markdown("---")
    preset = st.selectbox(
        "Detection Preset",
        options=list(DETECTION_PRESETS) + [CUSTOM_PRESET],
        key="detection_preset",
        on_change=_apply_preset,
        help="One-click bundles of the settings below, tuned on real survey photos. Changing any setting manually switches to Custom.",
    )
    if preset != CUSTOM_PRESET:
        st.caption(DETECTION_PRESETS[preset]["description"])

    confidence = st.slider(
        "Confidence Threshold",
        min_value=0.05,
        max_value=0.9,
        step=0.05,
        key="confidence",
        on_change=_knob_touched,
        help="Lower = more detections (possibly noisy). Higher = fewer but more certain.",
    )

    st.markdown("---")
    road_model_present = (MODELS_DIR / ROAD_MODEL_FILE).exists()
    shadow_state = _shadow_judge_status()
    manhole_state = _manhole_judge_status()
    pothole_state = _pothole_judge_status()

    if not expert:
        # Hidden, not disabled: every knob keeps whatever the active preset set.
        # The two judges additionally hard-off if their weights are unusable, so
        # Simple mode can never ask for a judge that is not there.
        imgsz = st.session_state["imgsz"]
        use_tta = st.session_state["use_tta"]
        use_sahi = st.session_state["use_sahi"]
        sahi_slice_size = st.session_state.get("sahi_slice_size", 640)
        use_wbf = st.session_state["use_wbf"]
        use_road_gating = st.session_state["use_road_gating"] and road_model_present
        flag_shadows = st.session_state["flag_shadows"] and shadow_state == "ready"
        flag_manholes = st.session_state["flag_manholes"] and manhole_state == "ready"
        flag_potholes = st.session_state["flag_potholes"] and pothole_state == "ready"
        st.caption(
            f"Running the **{st.session_state['detection_preset']}** preset at "
            f"{imgsz} px. Turn on Expert controls to change how it runs."
        )

if expert:
    with st.sidebar:
        st.header("Advanced Settings")

        imgsz = st.select_slider(
            "Inference Resolution",
            options=[640, 960, 1280, 1600],
            key="imgsz",
            on_change=_knob_touched,
            help="Higher resolution = more detail = better detection of small cracks. Uses more memory and is slower.",
        )

        use_tta = st.toggle(
            "Test-Time Augmentation (TTA)",
            key="use_tta",
            on_change=_knob_touched,
            help="Runs inference multiple times with flips/scales and averages results. ~3-4x slower but ~1-3% more accurate.",
        )

        use_sahi = st.toggle(
            "SAHI Tiled Inference",
            key="use_sahi",
            on_change=_knob_touched,
            help="Slices large images into overlapping tiles for detection. Critical for finding small cracks in high-resolution photos. Much slower.",
        )

        sahi_slice_size = st.session_state.get("sahi_slice_size", 640)
        if use_sahi:
            sahi_slice_size = st.select_slider(
                "SAHI Tile Size",
                options=[320, 480, 640, 800, 1024],
                key="sahi_slice_size",
                on_change=_knob_touched,
                help="Size of each tile. Smaller = more tiles = catches smaller cracks but slower.",
            )

        use_wbf = st.toggle(
            "Weighted Box Fusion (WBF)",
            key="use_wbf",
            on_change=_knob_touched,
            help="Ensemble-only. Averages overlapping boxes from both models weighted by confidence instead of dropping the loser. Typically +1-3 mAP at minimal extra cost.",
        )

        use_road_gating = st.toggle(
            "Road-Surface Gating",
            key="use_road_gating",
            on_change=_knob_touched,
            disabled=not road_model_present,
            help="Keeps only detections on the road surface — removes false positives on vehicles, sidewalks, curbs, and the car's own hood (dashcam footage). Fail-open: images without clear road context are left untouched.",
        )
        if not road_model_present:
            st.caption(f"Road gating requires `{ROAD_MODEL_FILE}` in `models/`.")

        flag_shadows = st.toggle(
            "Flag possible shadows",
            key="flag_shadows",
            on_change=_knob_touched,
            disabled=shadow_state != "ready",
            help="Tags detections that look like shadows cast on the road (poles, cars, wires) and downgrades their confidence. Never deletes them — flagged detections stay in results marked 'possible shadow — review'.",
        )
        _judge_caption(shadow_state, "Shadow", "shadow_judge.pt")

        flag_manholes = st.toggle(
            "Flag possible manholes",
            key="flag_manholes",
            on_change=_knob_touched,
            disabled=manhole_state != "ready",
            help="Tags detections that look like manhole/utility covers (round, regular outline) and downgrades their confidence. Never deletes them — flagged detections stay marked 'possible manhole' and are excluded from the Report's PCI.",
        )
        _judge_caption(manhole_state, "Manhole", "manhole_judge.pt")

        # Confirmation is the opposite polarity to the two judges above: it
        # PROMOTES a pothole to CRITICAL rather than suppressing a detection,
        # so its value is read straight from session_state and never bound to a
        # local here. Wired 2026-08-24: run_inference and
        # run_ensemble_inference now take flag_potholes and call
        # confirm_potholes after the manhole judge. With no weights shipped
        # the toggle stays disabled and the caption says why.
        flag_potholes = st.toggle(
            "Flag confirmed potholes",
            key="flag_potholes",
            on_change=_knob_touched,
            disabled=pothole_state != "ready",
            help=(
                "Marks Pothole detections the trained judge recognises as real "
                "potholes; only a confirmed pothole is reported as CRITICAL. "
                "Never deletes anything and never changes confidence -- "
                "unconfirmed potholes still report as 'suspected pothole, "
                "field-verify'. 'Confirmed' means appearance-verified against "
                "RDD2022 potholes; dashcam-domain recall is UNMEASURED, because "
                "no labelled dashcam pothole exists to measure it against."
            ),
        )
        _judge_caption(pothole_state, "Pothole", "pothole_judge.pt")

with st.sidebar:
    # Display filters stay visible in both modes — they change what you are
    # looking at, not how detection runs.
    st.markdown("---")
    st.header("Display Filters")
    display_style = st.radio(
        "Result Display",
        options=["Cluster cards", "Raw boxes", "Both"],
        index=1,
        key="display_style",
        help="Cluster cards group nearby detections into inspector-reviewable regions. Raw boxes shows every individual model detection.",
    )
    priority_filter = st.multiselect(
        "Show Priority Levels",
        options=["critical", "urgent", "monitor", "routine"],
        default=["critical", "urgent", "monitor", "routine"],
        format_func=lambda x: SAFETY_PRIORITIES[x]["label"],
        help="Filter which priority levels to display in results.",
    )

    # Show ensemble info
    if mode in ("Ensemble (Both Models)", "Compare Versions"):
        ensemble_models = [m for m in available_models if m["name"] != "yolov8n-seg"]
        if ensemble_models:
            st.markdown("---")
            st.markdown("**Ensemble models:**")
            for m in ensemble_models:
                st.caption(f"- {m['name']} ({m['task']}, {m['num_classes']} classes)")

# A sidebar-only failure would otherwise render a completely blank page.
if _startup_error:
    st.error(_startup_error)
    st.stop()

# Check for uploaded images
uploaded_files = st.session_state.get("uploaded_files", [])

# Inspector severity override store: {f"{filename}::{cluster_id}": priority_key}
if "priority_overrides" not in st.session_state:
    st.session_state["priority_overrides"] = {}

if not uploaded_files:
    # An open scan — the bundled demo, or a finished dashcam run — keeps its
    # results in scan_defects and deliberately clears uploaded_files, because a
    # scan and a photo batch must never coexist. Detection is a per-photo page,
    # so there is genuinely nothing to run here; but telling someone holding 385
    # finished defects that they have "no images uploaded" is simply wrong.
    _scan_defects = st.session_state.get("scan_defects") or []
    if _scan_defects:
        # Display only, and it has to be the same tally the other three pages
        # show: this caption and the Scans page's "Unique defects" tile are the
        # same number, seen from two places.
        _counts = defect_counts(_scan_defects)
        st.info(
            f"A finished scan is open — **{len(_scan_defects)} detections**, "
            f"**{_counts.total} scored as damage** "
            "once utility covers are excluded. Detection runs on individual "
            "photos, so there is nothing to run on this page. Your results are "
            "waiting on the other three."
        )
        _c1, _c2, _c3 = st.columns(3)
        with _c1:
            st.page_link(
                "pages/3_Map.py", label="See them on the map", icon=":material/map:"
            )
        with _c2:
            st.page_link(
                "pages/4_Report.py",
                label="Open the PCI report",
                icon=":material/description:",
            )
        with _c3:
            st.page_link(
                "pages/5_Scans.py",
                label="Browse the defect gallery",
                icon=":material/videocam:",
            )
        st.divider()
        st.caption("Want to watch detection actually run? Upload a photo instead.")
        st.page_link(
            "pages/1_Upload.py",
            label="Upload photos",
            icon=":material/add_photo_alternate:",
        )
        st.stop()

    st.warning("No images uploaded. Go to the **Upload** page first.")
    st.page_link("pages/1_Upload.py", label="Go to Upload", icon="\U0001f4e4")
    st.stop()

# Load model(s)
with st.spinner("Loading model(s)..."):
    if mode == "Ensemble (Both Models)":
        try:
            ensemble, ensemble_paths = _cached_ensemble(
                st.session_state["ensemble_version"]
            )
        except FileNotFoundError as e:
            st.error(str(e))
            st.stop()
        if not ensemble:
            st.error("No custom models found in models/ directory.")
            st.stop()
        st.success(f"Ensemble loaded: {', '.join(ensemble.keys())}")
    elif mode == "Compare Versions":
        try:
            ensemble_v1, paths_v1 = _cached_ensemble(left_version)
            ensemble_v2, paths_v2 = _cached_ensemble(right_version)
        except FileNotFoundError as e:
            st.error(str(e))
            st.stop()
        st.success(
            f"{left_label}: {', '.join(ensemble_v1.keys())}  |  "
            f"{right_label}: {', '.join(ensemble_v2.keys())}"
        )
    else:
        model = _cached_model(selected_model_path)
        st.success("Model loaded")

# Run detection button. Sample photos arrive with run_detection_now set so the
# visitor sees detection run instead of hunting for the button. Pop before the
# or-check: if the button is the true branch, the flag would otherwise survive
# and re-fire the run on the next rerun.
if st.button("Run Detection on All Images", type="primary") or _auto_run:
    progress = st.progress(0, text="Running detection...")

    # Hood auto-calibration: a batch of same-resolution images from one mounted
    # camera (dashcam frames) has a fixed hood region detectable from the batch
    # itself. Mixed uploads or small batches yield None — no hood mask.
    batch_hood_mask = None
    if use_road_gating and road_model_present:
        batch_images = []
        for file in uploaded_files:
            file_bytes = np.frombuffer(file.read(), dtype=np.uint8)
            file.seek(0)
            decoded = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if decoded is not None:
                batch_images.append(decoded)
        batch_hood_mask = hood_mask_for_batch(batch_images)
        del batch_images

    if mode == "Compare Versions":
        all_v1, all_v2 = [], []
        time_v1 = time_v2 = 0.0
        fusion = "wbf" if use_wbf else "iou_dedup"

        for i, file in enumerate(uploaded_files):
            file_bytes = np.frombuffer(file.read(), dtype=np.uint8)
            file.seek(0)
            image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            r1 = run_ensemble_inference(
                ensemble_v1,
                image,
                confidence=confidence,
                imgsz=imgsz,
                augment=use_tta,
                use_sahi=use_sahi,
                sahi_slice_size=sahi_slice_size,
                model_paths=paths_v1,
                fusion_method=fusion,
                road_gating=use_road_gating,
                hood_mask=batch_hood_mask,
                flag_shadows=flag_shadows,
                flag_manholes=flag_manholes,
                flag_potholes=flag_potholes,
            )
            r2 = run_ensemble_inference(
                ensemble_v2,
                image,
                confidence=confidence,
                imgsz=imgsz,
                augment=use_tta,
                use_sahi=use_sahi,
                sahi_slice_size=sahi_slice_size,
                model_paths=paths_v2,
                fusion_method=fusion,
                road_gating=use_road_gating,
                hood_mask=batch_hood_mask,
                flag_shadows=flag_shadows,
                flag_manholes=flag_manholes,
                flag_potholes=flag_potholes,
            )
            time_v1 += r1.get("inference_time_ms", 0)
            time_v2 += r2.get("inference_time_ms", 0)
            all_v1.append(
                {"filename": file.name, "result": r1, "original": image.copy()}
            )
            all_v2.append(
                {"filename": file.name, "result": r2, "original": image.copy()}
            )

            progress.progress(
                (i + 1) / len(uploaded_files),
                text=f"Comparing {file.name}... ({i + 1}/{len(uploaded_files)})",
            )

        # Canonical results for Map/Report = right-hand (newer) version by
        # default. The *_v1/*_v2 session keys are internal left/right slots —
        # compare_labels records which versions actually ran.
        st.session_state["detection_results"] = all_v2
        st.session_state["detection_results_v1"] = all_v1
        st.session_state["detection_results_v2"] = all_v2
        st.session_state["compare_mode"] = True
        st.session_state["compare_active_version"] = "v2"
        st.session_state["compare_timing"] = {"v1": time_v1, "v2": time_v2}
        st.session_state["compare_labels"] = (left_label, right_label)
        progress.empty()

        total_v1 = sum(len(r["result"]["detections"]) for r in all_v1)
        total_v2 = sum(len(r["result"]["detections"]) for r in all_v2)
        st.success(
            f"Comparison complete — {left_label}: **{total_v1}** dets in "
            f"{time_v1 / 1000:.1f}s  |  {right_label}: **{total_v2}** dets in {time_v2 / 1000:.1f}s"
        )

    else:
        all_results = []
        total_per_model = {}
        total_inference_ms = 0

        for i, file in enumerate(uploaded_files):
            file_bytes = np.frombuffer(file.read(), dtype=np.uint8)
            file.seek(0)
            image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            if mode == "Ensemble (Both Models)":
                result = run_ensemble_inference(
                    ensemble,
                    image,
                    confidence=confidence,
                    imgsz=imgsz,
                    augment=use_tta,
                    use_sahi=use_sahi,
                    sahi_slice_size=sahi_slice_size,
                    model_paths=ensemble_paths,
                    fusion_method="wbf" if use_wbf else "iou_dedup",
                    road_gating=use_road_gating,
                    hood_mask=batch_hood_mask,
                    flag_shadows=flag_shadows,
                    flag_manholes=flag_manholes,
                    flag_potholes=flag_potholes,
                )
                # Accumulate per-model counts
                for name, count in result.get("per_model_counts", {}).items():
                    total_per_model[name] = total_per_model.get(name, 0) + count
            else:
                result = run_inference(
                    model,
                    image,
                    confidence=confidence,
                    imgsz=imgsz,
                    augment=use_tta,
                    model_name=Path(selected_model_path).stem
                    if selected_model_path
                    else "single",
                    road_gating=use_road_gating,
                    hood_mask=batch_hood_mask,
                    flag_shadows=flag_shadows,
                    flag_manholes=flag_manholes,
                    flag_potholes=flag_potholes,
                )

            total_inference_ms += result.get("inference_time_ms", 0)

            all_results.append(
                {
                    "filename": file.name,
                    "result": result,
                }
            )

            progress.progress(
                (i + 1) / len(uploaded_files),
                text=f"Processing {file.name}... ({i + 1}/{len(uploaded_files)})",
            )

        st.session_state["detection_results"] = all_results
        st.session_state.pop("compare_mode", None)
        progress.empty()

        # Show results summary
        total_merged = sum(len(r["result"]["detections"]) for r in all_results)

        # Timing display
        time_str = (
            f"{total_inference_ms / 1000:.1f}s"
            if total_inference_ms >= 1000
            else f"{total_inference_ms:.0f}ms"
        )
        settings_parts = [f"{imgsz}px"]
        if use_tta:
            settings_parts.append("TTA")
        if use_sahi:
            settings_parts.append(f"SAHI {sahi_slice_size}px")
        if use_wbf and mode == "Ensemble (Both Models)":
            settings_parts.append("WBF")
        settings_str = " | ".join(settings_parts)

        if mode == "Ensemble (Both Models)" and total_per_model:
            raw_total = sum(total_per_model.values())
            model_breakdown = ", ".join(f"{n}: {c}" for n, c in total_per_model.items())
            st.success(
                f"Detection complete in **{time_str}** ({settings_str}) — {model_breakdown} | "
                f"After dedup: **{total_merged}** unique detections"
            )
        else:
            st.success(
                f"Detection complete in **{time_str}** ({settings_str}) — "
                f"{total_merged} detections across {len(uploaded_files)} image(s)"
            )

        if use_road_gating:
            gated_images = sum(
                1
                for r in all_results
                if (r["result"].get("road_gating") or {}).get("applied")
            )
            removed_total = sum(
                len((r["result"].get("road_gating") or {}).get("removed", []))
                for r in all_results
            )
            st.info(
                f"Road gating: {removed_total} off-road detection(s) removed on "
                f"{gated_images}/{len(all_results)} image(s); the rest kept their "
                f"detections (fail-open or all on-road)."
                + (
                    " Hood mask auto-calibrated from this batch."
                    if batch_hood_mask is not None
                    else ""
                )
            )

# ==========================================
# COMPARISON VIEW (V1 vs V2)
# ==========================================
# Belt-and-braces: clear a stale compare_mode flag if the result lists are gone
# (e.g. partial cleanup left the flag set without populated v1/v2 results).
if st.session_state.get("compare_mode") and not (
    st.session_state.get("detection_results_v1")
    and st.session_state.get("detection_results_v2")
):
    st.session_state.pop("compare_mode", None)

if st.session_state.get("compare_mode"):
    results_v1 = st.session_state.get("detection_results_v1", [])
    results_v2 = st.session_state.get("detection_results_v2", [])
    timing = st.session_state.get("compare_timing", {"v1": 0, "v2": 0})
    cmp_left, cmp_right = st.session_state.get("compare_labels", ("V1", "V2"))

    # Covers are excluded here too, so the comparison counts damage rather than
    # infrastructure. The IoU agreement loop below deliberately keeps the raw
    # detections: it is measuring detector output, not damage.
    all_v1 = exclude_manhole_suspects(
        [d for r in results_v1 for d in r["result"]["detections"]]
    )
    all_v2 = exclude_manhole_suspects(
        [d for r in results_v2 for d in r["result"]["detections"]]
    )
    sum_v1 = summarize_detections(all_v1)
    sum_v2 = summarize_detections(all_v2)

    # Spatial agreement: V1 detection counts as a match if any V2 detection on
    # the same image overlaps it at IoU >= 0.5.
    agree_count = 0
    for r1, r2 in zip(results_v1, results_v2):
        d1s = r1["result"]["detections"]
        d2s = r2["result"]["detections"]
        for d1 in d1s:
            for d2 in d2s:
                if compute_iou(d1["bbox"], d2["bbox"]) >= 0.5:
                    agree_count += 1
                    break

    st.subheader(f"{cmp_left} vs {cmp_right} Comparison")

    cmp_col1, cmp_col2 = st.columns(2)
    with cmp_col1:
        st.markdown(f"### {cmp_left}")
        st.metric("Total detections", sum_v1["total_detections"])
        st.metric("Inference time", f"{timing['v1'] / 1000:.1f}s")
        st.caption(
            f"Critical: {sum_v1['by_priority'].get('critical', 0)}  |  "
            f"Urgent: {sum_v1['by_priority'].get('urgent', 0)}  |  "
            f"Monitor: {sum_v1['by_priority'].get('monitor', 0)}  |  "
            f"Routine: {sum_v1['by_priority'].get('routine', 0)}"
        )
    with cmp_col2:
        st.markdown(f"### {cmp_right}")
        st.metric("Total detections", sum_v2["total_detections"])
        st.metric("Inference time", f"{timing['v2'] / 1000:.1f}s")
        st.caption(
            f"Critical: {sum_v2['by_priority'].get('critical', 0)}  |  "
            f"Urgent: {sum_v2['by_priority'].get('urgent', 0)}  |  "
            f"Monitor: {sum_v2['by_priority'].get('monitor', 0)}  |  "
            f"Routine: {sum_v2['by_priority'].get('routine', 0)}"
        )

    if sum_v1["total_detections"] > 0:
        st.caption(
            f"Spatial agreement (IoU≥0.5): **{agree_count} of {sum_v1['total_detections']}** "
            f"{cmp_left} detections match a {cmp_right} detection."
        )

    st.markdown("---")

    # Side-by-side per-image. Compare mode is intentionally raw-boxes —
    # clustering applies only to single-version views (Single + Ensemble).
    for r1, r2 in zip(results_v1, results_v2):
        with st.expander(
            f"\U0001f4f7 {r1['filename']} — {cmp_left}: {len(r1['result']['detections'])} dets  |  "
            f"{cmp_right}: {len(r2['result']['detections'])} dets"
        ):
            dets_v1 = r1["result"]["detections"]
            dets_v2 = r2["result"]["detections"]
            mask_count_v1 = sum(1 for d in dets_v1 if d.get("mask") is not None)
            mask_count_v2 = sum(1 for d in dets_v2 if d.get("mask") is not None)
            zoomable_row(
                [
                    (r1["original"], "Original", "Photo as uploaded"),
                    (
                        r1["result"]["annotated_image"],
                        f"{cmp_left} — {r1['result'].get('inference_time_ms', 0):.0f}ms",
                        f"Mask outlines: {mask_count_v1}/{len(dets_v1)}",
                    ),
                    (
                        r2["result"]["annotated_image"],
                        f"{cmp_right} — {r2['result'].get('inference_time_ms', 0):.0f}ms",
                        f"Mask outlines: {mask_count_v2}/{len(dets_v2)}",
                    ),
                ],
            )

    st.markdown("---")

    # Result-set toggle for downstream Map/Report pages. No fixed key — the
    # options change with the compared pair, and a stale persisted choice
    # (e.g. "V1" after a V2-vs-V3 run) would crash the widget.
    active = st.session_state.get("compare_active_version", "v2")
    choice = st.radio(
        "Use which results for Map/Report?",
        options=[cmp_right, cmp_left],
        index=0 if active == "v2" else 1,
        horizontal=True,
    )
    new_active = "v2" if choice == cmp_right else "v1"
    if new_active != active:
        st.session_state["compare_active_version"] = new_active
        st.session_state["detection_results"] = (
            st.session_state["detection_results_v2"]
            if new_active == "v2"
            else st.session_state["detection_results_v1"]
        )
        st.rerun()
    else:
        st.session_state["detection_results"] = (
            st.session_state["detection_results_v2"]
            if new_active == "v2"
            else st.session_state["detection_results_v1"]
        )

    st.caption(f"Map and Report will use **{choice}** results.")
    st.markdown("---")

# Display results
if "detection_results" in st.session_state:
    results = st.session_state["detection_results"]

    # Apply inspector overrides BEFORE summary so banners + metrics + filter
    # all reflect the human-classified severity. Streamlit reruns on every
    # button click, so this happens fresh each interaction.
    apply_priority_overrides(
        results,
        st.session_state.get("priority_overrides", {}),
        SAFETY_PRIORITIES,
    )

    # Summary metrics. Manhole suspects are utility covers, not damage, so they
    # are kept out of the counts and the safety banners below — otherwise a
    # flagged cover raises "CRITICAL SAFETY ALERT ... direct danger to road
    # users" for the very thing the judge just said is infrastructure, and the
    # Report (4_Report.py:100) already excludes it, so the two pages disagree.
    # They stay fully visible in the annotated image and the per-image tables,
    # which read from `results`, not from `all_dets`.
    all_dets = [d for r in results for d in r["result"]["detections"]]
    manholes_excluded = sum(1 for d in all_dets if d.get("manhole_suspect"))
    if manholes_excluded:
        all_dets = exclude_manhole_suspects(all_dets)
    summary = summarize_detections(all_dets)

    # ==========================================
    # SAFETY ALERT BANNERS
    # ==========================================
    by_priority = summary.get("by_priority", {})

    if by_priority.get("critical", 0) > 0:
        st.error(
            f"\u26a0\ufe0f **CRITICAL SAFETY ALERT** — "
            f"{by_priority['critical']} critical defect(s) detected requiring immediate attention. "
            f"These pose direct danger to road users."
        )

    if by_priority.get("urgent", 0) > 0:
        st.warning(
            f"\U0001f7e0 **URGENT** — "
            f"{by_priority['urgent']} defect(s) ranked ahead of the rest for "
            "inspection and repair."
        )

    if manholes_excluded:
        st.caption(
            f"{manholes_excluded} detection(s) flagged as possible manhole/utility "
            "covers — excluded from the counts above. They stay boxed and labelled "
            "below for review."
        )

    if summary.get("cluster_risk", False):
        st.error(
            "\u26a0\ufe0f **SYSTEMIC PAVEMENT FAILURE DETECTED** — "
            "High defect density indicates structural failure across this section. "
            "Recommend full section assessment and possible rehabilitation rather than spot repairs."
        )

    # ==========================================
    # SEVERITY METRICS ROW
    # ==========================================
    st.subheader("Severity Summary")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Detections", summary["total_detections"])
    col2.metric("High Severity", summary["by_severity"]["high"])
    col3.metric("Medium Severity", summary["by_severity"]["medium"])
    col4.metric("Low Severity", summary["by_severity"]["low"])

    # ==========================================
    # PRIORITY METRICS ROW
    # ==========================================
    st.subheader("Safety Priority")
    priority_tiles(by_priority)

    st.markdown("---")

    # ==========================================
    # CHARTS
    # ==========================================
    if summary["total_detections"] > 0:
        col_chart, col_class = st.columns(2)

        with col_chart:
            fig = go.Figure(
                data=[
                    go.Pie(
                        labels=["Critical", "Urgent", "Monitor", "Routine"],
                        values=[
                            by_priority.get("critical", 0),
                            by_priority.get("urgent", 0),
                            by_priority.get("monitor", 0),
                            by_priority.get("routine", 0),
                        ],
                        marker_colors=[
                            PRIORITY_INK["critical"],
                            PRIORITY_INK["urgent"],
                            PRIORITY_INK["monitor"],
                            PRIORITY_INK["routine"],
                        ],
                        hole=0.4,
                    )
                ]
            )
            fig.update_layout(title="Safety Priority Distribution")
            st.plotly_chart(fig, width="stretch")

        with col_class:
            if summary["by_class"]:
                fig2 = go.Figure(
                    data=[
                        go.Bar(
                            x=list(summary["by_class"].keys()),
                            y=list(summary["by_class"].values()),
                            marker_color=ACCENT,
                        )
                    ]
                )
                fig2.update_layout(title="Detections by Class")
                st.plotly_chart(fig2, width="stretch")

    st.markdown("---")

    # ==========================================
    # PER-IMAGE RESULTS — cluster cards (Phase 1)
    # ==========================================
    # AI surfaces candidate regions via spatial clustering with multi-model
    # agreement as the trust signal; the inspector classifies severity via
    # 4-button override per cluster. Per-detection auto-severity is shown
    # only inside the "Underlying detections" expander as raw model output.

    overrides = st.session_state["priority_overrides"]
    priority_levels = ["routine", "monitor", "urgent", "critical"]
    priority_rank = {"routine": 0, "monitor": 1, "urgent": 2, "critical": 3}

    for item in results:
        clusters = item["result"].get("clusters", [])
        dets = item["result"].get("detections", [])

        def _eff_priority(cluster, _filename=item["filename"]):
            key = f"{_filename}::{cluster['cluster_id']}"
            return overrides.get(key, cluster.get("suggested_priority", "routine"))

        filtered_clusters = [c for c in clusters if _eff_priority(c) in priority_filter]
        hidden_count = len(clusters) - len(filtered_clusters)

        if display_style == "Raw boxes":
            header = f"\U0001f4f7 {item['filename']} — {len(dets)} detections"
        elif display_style == "Both":
            header = (
                f"\U0001f4f7 {item['filename']} — {len(filtered_clusters)} regions | "
                f"{len(dets)} detections"
            )
            if hidden_count > 0:
                header += f" ({hidden_count} regions filtered out)"
        else:
            header = f"\U0001f4f7 {item['filename']} — {len(filtered_clusters)} regions"
            if hidden_count > 0:
                header += f" ({hidden_count} filtered out)"

        with st.expander(header):
            # Cluster outline image (raw boxes are kept for Compare mode).
            # `is not None` check, not `or` — numpy arrays raise on bool().
            clusters_img = item["result"].get("annotated_clusters")
            cluster_annotated = (
                clusters_img
                if clusters_img is not None
                else item["result"]["annotated_image"]
            )
            raw_annotated = item["result"]["annotated_image"]

            if display_style == "Raw boxes":
                zoomable_image(raw_annotated, height=560)
            elif display_style == "Both":
                zoomable_row(
                    [
                        (cluster_annotated, "Cluster regions", ""),
                        (raw_annotated, "Raw detections", ""),
                    ],
                    height=420,
                )
            else:
                zoomable_image(cluster_annotated, height=560)

            img_time = item["result"].get("inference_time_ms", 0)
            if img_time > 0:
                st.caption(f"Inference time: {img_time:.0f}ms")

            gating = item["result"].get("road_gating")
            if gating is not None:
                if gating.get("applied"):
                    st.caption(
                        f"Road gating: road coverage {gating['coverage']:.0%}, "
                        f"{len(gating.get('removed', []))} off-road detection(s) removed, "
                        f"{gating['kept']} kept."
                    )
                else:
                    st.caption(
                        "Road gating: skipped (close-up/no road-scene context, low "
                        "road coverage, or road model unavailable) — detections "
                        "untouched."
                    )

            if display_style == "Raw boxes":
                if dets:
                    raw_rows = [
                        {
                            "class": d.get("class_name", ""),
                            "confidence": f"{d.get('confidence', 0):.0%} (was {d['confidence_raw']:.0%})"
                            if "confidence_raw" in d
                            else f"{d.get('confidence', 0):.0%}",
                            "est. precision": f"{d['confidence_calibrated']:.0%}"
                            if "confidence_calibrated" in d
                            else "—",
                            "severity": d.get("severity", ""),
                            "priority": d.get(
                                "original_safety_priority", d.get("safety_priority", "")
                            ),
                            "shadow?": "⚠ possible shadow — review"
                            if d.get("shadow_suspect")
                            else "",
                            "manhole?": "⚠ possible manhole — review"
                            if d.get("manhole_suspect")
                            else "",
                            "width_px": f"{d.get('width_pixels', 0):.0f}",
                            "models": ", ".join(d.get("models_agreeing", [])),
                        }
                        for d in dets
                    ]
                    st.dataframe(raw_rows, width="stretch", hide_index=True)
                    st.caption(
                        "Unfiltered raw model output — priority filter applies to cluster cards only."
                    )
                else:
                    st.caption("No detections on this image.")
                continue

            if not filtered_clusters:
                if clusters:
                    st.caption("All regions filtered out by sidebar priority filter.")
                else:
                    st.caption("No detections on this image.")
                continue

            sorted_clusters = sorted(
                filtered_clusters,
                key=lambda c: (
                    -priority_rank.get(_eff_priority(c), 0),
                    -c.get("detection_count", 0),
                ),
            )

            for cluster in sorted_clusters:
                cid = cluster["cluster_id"]
                key = f"{item['filename']}::{cid}"
                suggested = cluster.get("suggested_priority", "routine")
                effective = overrides.get(key, suggested)
                eff_info = SAFETY_PRIORITIES.get(
                    effective, SAFETY_PRIORITIES["routine"]
                )
                is_overridden = key in overrides and overrides[key] != suggested

                n_signals = cluster.get("detection_count", 0)
                n_models = len(cluster.get("models_agreeing", []))
                models_str = ", ".join(cluster.get("models_agreeing", [])) or "—"
                mask_pct = cluster.get("mask_coverage_pct", 0.0)

                # The screen ramp, not eff_info["color_hex"]: that is the
                # traffic-light set the printed PDF uses.
                chip_color = PRIORITY_INK.get(effective, LABEL)
                chip_text_color = ink_on(chip_color)
                chip_label = eff_info["label"]
                if is_overridden:
                    chip_label += " (inspector)"

                st.markdown(
                    f"<div style='border-left:3px solid {chip_color};padding:10px 14px;"
                    # Asphalt's panel, so the card no longer has to fight the
                    # theme: it used to paint itself #fafafa and then re-declare
                    # its own text colour to stay legible on top of that.
                    f"margin:8px 0;background:{PANEL};color:{INK};'>"
                    f"<div style='display:flex;align-items:center;gap:10px;flex-wrap:wrap;'>"
                    f"<span style='font-size:1.05em;font-weight:600;'>"
                    f"Region {cid + 1} &middot; {n_signals} signals &middot; {n_models}-model agreement</span>"
                    f"<span style='background:{chip_color};color:{chip_text_color};"
                    f"padding:3px 10px;font-weight:700;font-size:0.78em;letter-spacing:0.04em;'>"
                    f"{chip_label}</span>"
                    f"</div>"
                    f"<div style='color:{NOTE};font-size:0.85em;margin-top:4px;'>"
                    f"AI suggests: <b>{suggested.upper()}</b> &middot; "
                    f"Models: {models_str} &middot; Mask coverage: {mask_pct:.0f}%"
                    f"</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

                bcols = st.columns(4)
                for i, level in enumerate(priority_levels):
                    info = SAFETY_PRIORITIES[level]
                    btn_label = info["label"].title()
                    if effective == level:
                        btn_label = f"✓ {btn_label}"
                    if bcols[i].button(
                        btn_label,
                        key=f"override_{item['filename']}_{cid}_{level}",
                        width="stretch",
                    ):
                        if level == suggested:
                            st.session_state["priority_overrides"].pop(key, None)
                        else:
                            st.session_state["priority_overrides"][key] = level
                        st.rerun()

                indices = cluster.get("detection_indices", [])
                with st.expander(
                    f"Underlying detections ({len(indices)})", expanded=False
                ):
                    rows = []
                    for idx in indices:
                        if idx >= len(dets):
                            continue
                        d = dets[idx]
                        rows.append(
                            {
                                "class": d.get("class_name", ""),
                                "confidence": f"{d.get('confidence', 0):.0%} (was {d['confidence_raw']:.0%})"
                                if "confidence_raw" in d
                                else f"{d.get('confidence', 0):.0%}",
                                "est. precision": f"{d['confidence_calibrated']:.0%}"
                                if "confidence_calibrated" in d
                                else "—",
                                "severity": d.get("severity", ""),
                                "raw_priority": d.get(
                                    "original_safety_priority",
                                    d.get("safety_priority", ""),
                                ),
                                "shadow?": "⚠ possible shadow — review"
                                if d.get("shadow_suspect")
                                else "",
                                "manhole?": "⚠ possible manhole — review"
                                if d.get("manhole_suspect")
                                else "",
                                "width_px": f"{d.get('width_pixels', 0):.0f}",
                                "models": ", ".join(d.get("models_agreeing", [])),
                            }
                        )
                    if rows:
                        st.dataframe(rows, width="stretch", hide_index=True)

    st.markdown("---")
    st.info("Head to the **Map** page to see detections on an interactive map.")
