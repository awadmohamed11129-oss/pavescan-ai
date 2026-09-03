"""Scans page — upload dashcam clips, run a scan in the background, browse results.

The worker is a detached subprocess (scripts/video_scan.py) writing progress.json
and job.log inside the scan dir; this page only reads disk state, so it survives
browser refreshes and Streamlit restarts.
"""

import json
import sys
from pathlib import Path

import streamlit as st

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from app.nav import sidebar_nav
from app.ui import NOTE, apply_theme, page_header, status_chip
from src.detection.taxonomy import defect_sort_key
from src.reporting.counts import defect_counts
from src.reporting.segments import build_chainage
from src.video import jobs, scan_store

st.set_page_config(
    page_title="Scans | PaveScan AI", page_icon=":material/road:", layout="wide"
)
sidebar_nav()
apply_theme()
page_header(
    "Dashcam Scans",
    "Drop in clips and a background worker scans the whole route.",
)
st.markdown(
    "Upload dashcam clips of one drive. PaveScan pulls a frame every few meters "
    "along the GPS track, runs damage detection on each, and merges repeat "
    "sightings of the same spot into unique defects."
)

# Orders the priority filter chips. The defect list itself sorts with
# defect_sort_key from taxonomy, which is stdlib-only and costs no ML stack.
PRIORITY_ORDER = {"critical": 0, "urgent": 1, "monitor": 2, "routine": 3}
CHIP = {
    "running": "Running",
    "done": "Done",
    "error": "Failed",
    "stalled": "Stalled",
    "new": "Empty",
}
CARDS_PER_PAGE = 12


@st.cache_data(show_spinner=False)
def _load_results(scan_path: str, mtime: float) -> dict:
    return json.loads((Path(scan_path) / "results.json").read_text(encoding="utf-8"))


def _results_mtime(scan_path: str) -> float | None:
    p = Path(scan_path) / "results.json"
    return p.stat().st_mtime if p.exists() else None


def _log_tail(scan_path: str, n: int = 30) -> str:
    p = Path(scan_path) / "job.log"
    if not p.exists():
        return ""
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-n:])


def _open_scan(scan_path: str) -> None:
    """Rehydrate a finished scan into the session shapes the app pages use."""
    results = _load_results(scan_path, _results_mtime(scan_path))
    detection_results, coords = jobs.rehydrate(results)
    # Same stale-state reset as a fresh photo upload (app/pages/1_Upload.py)
    for k in (
        "uploaded_files",
        "detection_results_v1",
        "detection_results_v2",
        "compare_mode",
        "compare_active_version",
        "compare_timing",
        "compare_labels",
        "report_html",
        "report_pdf",
        "gis_export",
    ):
        st.session_state.pop(k, None)
    st.session_state["priority_overrides"] = {}
    st.session_state["detection_results"] = detection_results
    st.session_state["scan_coords"] = coords
    st.session_state["scan_defects"] = results["defects"]
    st.session_state["active_scan"] = scan_path
    st.session_state["scan_page"] = 1


@st.fragment(run_every=2.0)
def _live_progress(scan_path: str) -> None:
    pr = scan_store.read_progress(Path(scan_path))
    if scan_store.derive_status(pr) != "running":
        st.rerun(scope="app")
    frac = (pr["done"] / pr["total"]) if pr["total"] else 0.0
    st.progress(
        min(frac, 1.0),
        text=f"{pr['status']} — {pr['done']}/{pr['total']} · {pr['message']}",
    )


rows = scan_store.list_scans()
for row in rows:
    row["derived"] = scan_store.derive_status(row["progress"])
running_row = next((r for r in rows if r["derived"] == "running"), None)

# --- New scan ---
st.subheader("New scan")
if running_row is not None:
    st.info(
        f"A scan is already running (`{running_row['scan_id']}`) — "
        "one at a time. Progress is below."
    )
else:
    clips = st.file_uploader(
        "Dashcam clips (.TS) — select every clip of the drive",
        type=["ts"],
        accept_multiple_files=True,
        help="DELLFY M95 60-second clips. Clips are ordered by their filename "
        "timestamps, so upload order doesn't matter.",
    )
    col1, col2 = st.columns(2)
    spacing = col1.number_input(
        "Frame spacing (m)",
        min_value=1.0,
        max_value=50.0,
        value=5.0,
        step=1.0,
        help="One analyzed frame every N meters of driving (industry samples "
        "at 3-5 m).",
    )
    merge_radius = col2.number_input(
        "Defect merge radius (m)",
        min_value=0.5,
        max_value=20.0,
        value=2.5,
        step=0.5,
        help="Detections of the same class within this distance are merged "
        "into one defect. Raise it if the same pothole shows up twice.",
    )
    if clips:
        st.caption(f"{len(clips)} clip(s), {sum(c.size for c in clips) / 1e6:.0f} MB")
        if st.button("Start scan", type="primary"):
            with st.spinner("Saving clips to the scan folder..."):
                scan_dir = jobs.save_uploads(clips)
            jobs.launch(scan_dir, spacing_m=spacing, merge_radius_m=merge_radius)
            st.rerun()

# --- Library ---
st.subheader("Scan library")
if not rows:
    # data/scans/ is gitignored, so a fresh clone or the cloud deploy has an
    # empty library even while the bundled demo scan is open in the viewer
    # below. A flat "No scans yet" above 385 rendered defects reads as a bug.
    _active = st.session_state.get("active_scan")
    if _active and Path(_active).name == "demo_scan":
        st.caption(
            "No scans of your own yet — this library lists scans you run here. "
            "The bundled Toronto drive open below ships pre-processed with the app."
        )
    else:
        st.caption("No scans yet — upload clips above to create the first one.")
for row in rows:
    derived = row["derived"]
    pr = row["progress"]
    with st.container(border=True):
        c_id, c_status, c_action = st.columns([4, 4, 2])
        c_id.markdown(f"**{row['scan_id']}**")
        c_status.markdown(
            status_chip(derived, CHIP.get(derived, derived))
            + (
                f"<span style='color:{NOTE}; font-size:0.8rem;'> — "
                f"{pr.get('message', '')}</span>"
                if derived == "done"
                else ""
            ),
            unsafe_allow_html=True,
        )
        if derived == "done":
            if c_action.button("Open", key=f"open_{row['scan_id']}"):
                _open_scan(row["path"])
                st.rerun()
        elif derived in ("error", "stalled") and c_action.button(
            "Retry",
            key=f"retry_{row['scan_id']}",
            disabled=running_row is not None,
            help="Resumes from the last processed frame."
            if (Path(row["path"]) / "manifest.json").exists()
            else "Re-runs the scan from its saved clips.",
        ):
            jobs.launch(Path(row["path"]))
            st.rerun()
        if derived == "running":
            _live_progress(row["path"])
        elif derived in ("error", "stalled"):
            with st.expander("What happened"):
                if pr.get("error"):
                    st.code(pr["error"], language="text")
                tail = _log_tail(row["path"])
                if tail:
                    st.code(tail, language="text")

# --- Scan viewer ---
active = st.session_state.get("active_scan")
if active and _results_mtime(active) is not None:
    results = _load_results(active, _results_mtime(active))
    manifest = scan_store.read_manifest(Path(active)) or {}
    defects = results["defects"]
    frames = results["frames"]

    st.markdown("---")
    head, close = st.columns([9, 1])
    head.subheader(f"Scan {Path(active).name}")
    if close.button("Close"):
        st.session_state.pop("active_scan", None)
        st.rerun()

    dist_m = manifest["frames"][-1]["cum_dist_m"] if manifest.get("frames") else 0.0
    # Utility covers are infrastructure, not damage. Keep them out of the metrics
    # so this page agrees with the Report, which excludes them before it counts
    # anything. `defects` stays raw below: the filters and the table are the
    # review surface and a flagged cover has to remain reviewable there.
    counts = defect_counts(defects)
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Unique defects", counts.total)
    m2.metric("Critical", counts.critical)
    m3.metric("Urgent", counts.urgent)
    m4.metric("Frames analyzed", len(frames))
    m5.metric("Distance", f"{dist_m / 1000:.1f} km")
    # "Critical" above means confirmed. Potholes the classifier has not
    # confirmed sit in Urgent as suspected, and this says how many.
    if counts.suspected_potholes:
        st.caption(
            f"{counts.critical} confirmed critical · "
            f"{counts.suspected_potholes} suspected pothole(s) "
            "— field-verify within 48 h; detector confidence is low for "
            "this class, so they are not promoted to critical."
        )
    if counts.manholes_excluded:
        st.caption(
            f"{counts.manholes_excluded} detection(s) flagged as possible manhole/utility "
            "covers — excluded from the counts above. They stay listed below for review."
        )
    # "Distance" above is the dashcam's own odometer, and it is the smaller of
    # the two lengths this scan has. Everything that gets scored -- segments,
    # sample units, street rows -- is positioned on the chainage polyline through
    # the GPS fixes, which is biased a few percent long and is the number the
    # Report headlines. Printing the odometer here with no caption let the two
    # read as one disagreeing measurement instead of two different things.
    _coords = {f["file"]: (f["lat"], f["lon"]) for f in frames}
    _chainage = build_chainage(_coords)
    if _chainage:
        st.caption(
            f"Distance is the dashcam odometer. Scored route length is "
            f"{max(_chainage.values()):,.0f} m -- the polyline through the GPS "
            "fixes, which is what the Report and PCI are measured on."
        )
    st.caption(
        "Defect positions come from the drive's GPS track. Open the Map for the "
        "route and the Report for per-segment PCI."
    )

    f1, f2 = st.columns(2)
    priorities = sorted(
        {d.get("safety_priority", "routine") for d in defects},
        key=lambda p: PRIORITY_ORDER.get(p, 9),
    )
    classes = sorted({d.get("class_name", "?") for d in defects})
    sel_priorities = f1.multiselect("Priority", priorities, default=priorities)
    sel_classes = f2.multiselect("Damage type", classes, default=classes)

    shown = [
        d
        for d in defects
        if d.get("safety_priority", "routine") in sel_priorities
        and d.get("class_name", "?") in sel_classes
    ]
    shown.sort(key=defect_sort_key)

    # The bundled demo ships annotated frames for the top-priority defects only,
    # to keep the repo small. Cards without one still render (text-only), which
    # degraded silently and read as missing data.
    if Path(active).name == "demo_scan":
        st.caption(
            "Annotated frames ship for the 20 highest-priority defects (19 images "
            "— two of them share a frame), so the repo stays small. Every other "
            "defect still lists its type, severity, confidence and GPS fix, just "
            "without a picture. Run your own scan and every defect gets one."
        )

    n_pages = max(1, -(-len(shown) // CARDS_PER_PAGE))
    if st.session_state.get("scan_page", 1) > n_pages:
        st.session_state["scan_page"] = n_pages
    page = st.number_input(
        f"Page (of {n_pages}, {len(shown)} defects)",
        min_value=1,
        max_value=n_pages,
        key="scan_page",
    )
    start = (page - 1) * CARDS_PER_PAGE
    for i, defect in enumerate(shown[start : start + CARDS_PER_PAGE]):
        if i % 3 == 0:
            cols = st.columns(3)
        with cols[i % 3], st.container(border=True):
            best = defect.get("best_frame", "")
            img = Path(active) / "annotated" / best
            if not img.exists():
                img = Path(active) / "frames" / best
            if img.exists():
                st.image(str(img), width="stretch")
            st.markdown(
                f"**{defect.get('class_name', '?')}** · "
                f"{defect.get('severity', '?')} severity · "
                f"{defect.get('safety_priority', 'routine')}"
            )
            st.caption(
                f"Seen in {defect.get('n_sightings', 1)} frame(s) · "
                f"best confidence {defect.get('confidence', 0.0):.0%} · "
                f"({defect.get('lat', 0.0):.5f}, {defect.get('lon', 0.0):.5f})"
            )
