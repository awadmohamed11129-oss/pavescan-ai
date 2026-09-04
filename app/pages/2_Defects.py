"""How it finds them — the four pipeline stages, on a frame you pick.

Replaces the detection console and the scan gallery. The console's model
pickers and confidence sliders were settings, and settings are not a page; the
gallery was a 3-column grid of exactly twenty thumbnails, which made the size
of the sample the most countable thing on screen.

What is left is the one thing that actually persuades: the same frame at four
points in the pipeline, rendered by the functions the detector really runs.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

st.set_page_config(
    page_title="How it finds them | PaveScan AI",
    page_icon=":material/road:",
    layout="wide",
    initial_sidebar_state="auto",
)

import cv2

from app.deeplinks import defect_to_frame, frame_to_defect
from app.demo_gate import ensure_scan_loaded
from app.nav import sidebar_nav
from app.stages import (
    STAGE_LABELS,
    annotated_dir_for,
    frames_dir_for,
    hood_mask_for,
    render_stages,
    shipped_frames,
)
from app.ui import apply_theme
from app.viewer import zoomable_row
from src.reporting.counts import defect_counts

sidebar_nav()
apply_theme()

if not ensure_scan_loaded():
    st.stop()

active_scan = st.session_state.get("active_scan")
scan_defects = st.session_state.get("scan_defects") or []

st.markdown("#### How it finds them")
st.caption(
    "One frame, four stages, left to right — the same functions the detector "
    "runs. Click any panel to open it full screen."
)

frames_dir = frames_dir_for(active_scan) if active_scan else None
annotated_dir = annotated_dir_for(active_scan) if active_scan else None

# The frames that can drive the strip are the ones shipped in full: an
# annotated render exists for the top-priority defects, and the raw frame for
# the same set. Anything else in results.json has data but no picture.
available = []
shipped = shipped_frames(active_scan)
if shipped and frames_dir and annotated_dir:
    frames_by_file = {
        f["file"]: f
        for f in (st.session_state.get("scan_frames") or [])
        if f.get("file") in shipped
    }
    if not frames_by_file and active_scan:
        results_path = Path(active_scan) / "results.json"
        if results_path.exists():
            payload = json.loads(results_path.read_text(encoding="utf-8"))
            st.session_state["scan_frames"] = payload.get("frames", [])
            frames_by_file = {
                f["file"]: f
                for f in st.session_state["scan_frames"]
                if f.get("file") in shipped
            }
    available = sorted(frames_by_file)

if not available:
    st.info(
        "The four-stage strip needs the raw frames alongside the annotated ones. "
        "They ship with the bundled drive; if you are running from a fresh "
        "checkout, regenerate them with `scripts/build_demo_assets.py`."
    )
    st.stop()

if st.session_state.get("stage_frame") not in available:
    st.session_state["stage_frame"] = available[0]

# --- ?defect=N ---------------------------------------------------------------
#
# A link to one find, so a defect can be sent to somebody rather than described.
# N is the defect's 1-based position in scan_defects, which is route order.
#
# This runs on every rerun, not just the first, and that is deliberate: the
# filmstrip's own callback rewrites the parameter as it changes the frame, so
# by the time the script re-runs the parameter already agrees with the frame
# and re-applying it is a no-op. A first-run-only guard would instead leave a
# stale N in the address bar of anyone who clicked a thumbnail.
_requested = st.query_params.get("defect")
_stale_link = False
if _requested is not None:
    resolved = defect_to_frame(scan_defects, _requested, shipped)
    if resolved:
        st.session_state["stage_frame"] = resolved
    else:
        _stale_link = True

chosen = st.session_state["stage_frame"]
frame_record = frames_by_file[chosen]
detections = frame_record.get("detections") or []

stages = render_stages(
    str(frames_dir / chosen),
    tuple(json.dumps(d, sort_keys=True) for d in detections),
    hood_mask_for(tuple(str(frames_dir / n) for n in available)),
)

zoomable_row(
    [
        (image, label, caption)
        for image, (label, caption) in zip(stages, STAGE_LABELS, strict=True)
    ],
    height=430,
)


# --- The filmstrip -----------------------------------------------------------
#
# A horizontal strip rather than a grid. A 3-column grid of exactly twenty
# thumbnails advertises how few there are; a strip you scroll reads as a drive
# you are moving along, which is what it actually is.
def _strip_label(record: dict) -> str:
    """What a frame is, not what it is called.

    The buttons used to read `f00172`, `f00352`, and so on. Twenty filenames is
    twenty numbers in the first viewport, which failed the redesign's own rule
    that a screen carries at most one -- and a zero-padded frame index tells a
    reader nothing anyway. The dominant defect class does.
    """
    detections = record.get("detections") or []
    if not detections:
        return "Clear frame"
    return str(detections[0].get("class_name", "Defect")).replace("_", " ")


def _pick(name: str) -> None:
    """Move the strip to `name` and make the address bar say so.

    Writing the parameter here rather than after the rerun is what keeps a
    reload on the same frame: the browser URL changes with the click, so
    refreshing re-enters through the `?defect=` branch above and lands where
    the reader was. A frame carrying no defect has no N, and its parameter is
    removed rather than left pointing at the previous frame.
    """
    st.session_state["stage_frame"] = name
    n = frame_to_defect(scan_defects, name)
    if n is None:
        st.query_params.pop("defect", None)
    else:
        st.query_params["defect"] = str(n)


if _stale_link:
    st.caption(
        "That link points at a defect with no frame in the shipped set, so "
        "the strip is showing the first one instead."
    )

st.caption("Pick another frame")
# 210, not 150: at 150 the label under each thumbnail was clipped in half.
with st.container(horizontal=True, height=210, gap="small"):
    for name in available:
        thumb = cv2.imread(str(annotated_dir / name))
        with st.container(width=170):
            if thumb is not None:
                st.image(thumb[:, :, ::-1], use_container_width=True)
            st.button(
                _strip_label(frames_by_file[name]),
                key=f"strip_{name}",
                help=name,
                use_container_width=True,
                type="primary" if name == chosen else "secondary",
                on_click=_pick,
                args=(name,),
            )

# --- Everything that used to be the page ------------------------------------

with st.expander("Details — what was found, and on which frame"):
    counts = defect_counts(scan_defects)
    st.caption(
        f"{counts.total} defects counted across the drive. "
        f"{counts.manholes_excluded} detection(s) were flagged as possible "
        "utility covers and excluded — they are infrastructure, not damage."
    )

    by_class: dict[str, int] = {}
    for defect in counts.counted:
        by_class[defect.get("class_name", "?")] = (
            by_class.get(defect.get("class_name", "?"), 0) + 1
        )
    if by_class:
        st.dataframe(
            pd.DataFrame(
                sorted(
                    ({"Defect type": k, "Count": v} for k, v in by_class.items()),
                    key=lambda r: -r["Count"],
                )
            ),
            width="stretch",
            hide_index=True,
        )

    st.markdown(f"**On this frame — `{chosen}`**")
    if detections:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Type": d.get("class_name"),
                        "Confidence": f"{d.get('confidence', 0):.1%}",
                        "Severity": str(d.get("severity", "")).upper(),
                        "On road": f"{d.get('road_overlap', 0):.0%}",
                        "Area (px)": d.get("area_pixels"),
                    }
                    for d in detections
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    else:
        st.caption("No detections on this frame.")
