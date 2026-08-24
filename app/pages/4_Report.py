"""Report page — generate professional PDF inspection reports."""

import sys
from datetime import datetime
from pathlib import Path

import streamlit as st

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from src.detection.clustering import apply_priority_overrides
from src.detection.model import SAFETY_PRIORITIES, summarize_detections
from src.mapping.geo import assign_coordinates_to_results
from src.reporting.generator import (
    compute_pci_score,
    exclude_manhole_suspects,
    generate_report_html,
    html_to_pdf,
)
from src.reporting.segments import (
    DEFAULT_SEGMENT_LEN_M,
    network_pci,
    segment_pci,
    unplaceable_defects,
)

st.set_page_config(page_title="Report | PaveScan AI", layout="wide")
st.title("Inspection Report")

# --- Sidebar: report settings ---
with st.sidebar:
    st.header("Report Settings")

    project_name = st.text_input(
        "Project Name",
        value="Pavement Inspection",
        help="Name for the inspection project (appears on the report header).",
    )

    inspector_name = st.text_input(
        "Inspector Name",
        value="",
        placeholder="Your name",
        help="Name of the person conducting the inspection.",
    )

    notes = st.text_area(
        "Inspector Notes",
        value="",
        placeholder="Any additional notes about the inspection...",
        help="Optional notes to include in the report.",
        height=120,
    )

    segment_len_m = DEFAULT_SEGMENT_LEN_M
    if st.session_state.get("scan_defects") and st.session_state.get("scan_coords"):
        segment_len_m = st.number_input(
            "Reporting segment length (m)",
            min_value=25,
            max_value=1000,
            value=int(DEFAULT_SEGMENT_LEN_M),
            step=25,
            help="How finely the route is cut up in the segment table below. "
            "This is a display control: the headline PCI is scored on a fixed "
            "sample-unit grid and does not change when you move this. It used "
            "to move the score by more than 50 points, which was a bug.",
        )

# --- Guard: need detection results ---
if (
    "detection_results" not in st.session_state
    or not st.session_state["detection_results"]
):
    st.warning("No detection results found. Run detection first.")
    st.page_link("pages/2_Detection.py", label="Go to Detection", icon="🔍")
    st.stop()

detection_results = st.session_state["detection_results"]
uploaded_files = st.session_state.get("uploaded_files", [])
scan_defects = st.session_state.get("scan_defects")

# Apply inspector overrides BEFORE summary/PCI so the report reflects the
# human-classified safety priority everywhere (priority counts, maintenance
# plan, executive summary). PCI itself is computed from raw `severity` and
# stays an automated metric.
inspector_has_overrides = apply_priority_overrides(
    detection_results,
    st.session_state.get("priority_overrides", {}),
    SAFETY_PRIORITIES,
)

# --- Compute summary stats ---
if scan_defects:
    # Video scans: count each unique deduped defect once, not per sighting
    all_detections = scan_defects
else:
    all_detections = [d for r in detection_results for d in r["result"]["detections"]]
# Manhole suspects are utility covers, not damage — keep them out of the whole
# report (summary, PCI, segments, PDF). They stay reviewable on the Detection
# page as dashed "possible manhole" boxes.
manholes_excluded = sum(1 for d in all_detections if d.get("manhole_suspect"))
if manholes_excluded:
    all_detections = exclude_manhole_suspects(all_detections)
    if scan_defects:
        scan_defects = all_detections
summary = summarize_detections(all_detections)
scan_coords = st.session_state.get("scan_coords")
segments = None
unplaceable = 0
if scan_defects and scan_coords:
    # Video scans: per-segment scoring — one network-wide deduct pass
    # saturates to 0 at a few hundred defects.
    segments = segment_pci(scan_defects, scan_coords, segment_len_m)
    unplaceable = unplaceable_defects(scan_defects, scan_coords)
    if segments:
        pci_score, pci_rating, pci_color = network_pci(segments)
    else:
        # No frame in the scan ever got a GPS fix, so there is no route to cut
        # into segments. network_pci([]) answers a confident 100 "Good" — a
        # perfect score for a scan we could not place is worse than no score.
        # Fall back to the network-wide number, which is also what the PDF
        # computes when pci_override is None, so the two surfaces agree.
        pci_score, pci_rating, pci_color = compute_pci_score(all_detections)
else:
    pci_score, pci_rating, pci_color = compute_pci_score(all_detections)

# --- PCI Score preview ---
st.markdown("---")

col_pci, col_stats = st.columns([1, 2])

with col_pci:
    st.markdown(
        f"""
        <div style="text-align:center; padding:20px; border-radius:10px; border:2px solid {
            pci_color
        };">
            <div style="font-size:48px; font-weight:bold; color:{pci_color};">{
            pci_score
        }</div>
            <div style="font-size:18px; font-weight:bold; color:{pci_color};">{
            pci_rating
        }</div>
            <div style="font-size:12px; color:#888; margin-top:5px;">{
            (
                "Network PCI &middot; distress density over a fixed "
                f"sample-unit grid &middot; shown across {len(segments)} "
                f"segments of {segment_len_m:.0f} m"
                if any(s.get("method") == "density" for s in segments)
                else f"Network PCI &middot; {len(segments)} segments of "
                f"{segment_len_m:.0f} m"
            )
            if segments
            else "Pavement Condition Index"
        }</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_stats:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Defects", summary["total_detections"])
    c2.metric("High Severity", summary["by_severity"]["high"])
    c3.metric("Medium Severity", summary["by_severity"]["medium"])
    c4.metric("Low Severity", summary["by_severity"]["low"])

    # Safety priority metrics
    by_priority = summary.get("by_priority", {})
    p1, p2, p3, p4 = st.columns(4)
    p1.markdown(
        f"<div style='text-align:center;padding:6px;background:#FF1744;color:white;border-radius:6px;'>"
        f"<b style='font-size:0.75em;'>CRITICAL</b><br><span style='font-size:1.5em;'>{by_priority.get('critical', 0)}</span></div>",
        unsafe_allow_html=True,
    )
    p2.markdown(
        f"<div style='text-align:center;padding:6px;background:#FF9100;color:white;border-radius:6px;'>"
        f"<b style='font-size:0.75em;'>URGENT</b><br><span style='font-size:1.5em;'>{by_priority.get('urgent', 0)}</span></div>",
        unsafe_allow_html=True,
    )
    p3.markdown(
        f"<div style='text-align:center;padding:6px;background:#FFC400;color:#333;border-radius:6px;'>"
        f"<b style='font-size:0.75em;'>MONITOR</b><br><span style='font-size:1.5em;'>{by_priority.get('monitor', 0)}</span></div>",
        unsafe_allow_html=True,
    )
    p4.markdown(
        f"<div style='text-align:center;padding:6px;background:#00C853;color:white;border-radius:6px;'>"
        f"<b style='font-size:0.75em;'>ROUTINE</b><br><span style='font-size:1.5em;'>{by_priority.get('routine', 0)}</span></div>",
        unsafe_allow_html=True,
    )

    if summary["total_detections"] > 0:
        st.markdown(f"**Average Confidence:** {summary['avg_confidence']:.1%}")

    st.markdown(f"**Images Analyzed:** {len(detection_results)}")

if manholes_excluded:
    st.caption(
        f"{manholes_excluded} detection(s) flagged as possible manhole/utility "
        "covers — excluded from PCI and this report."
    )

if unplaceable:
    st.warning(
        f"{unplaceable} of {len(scan_defects)} defects could not be placed on the "
        "route: their frames never got a GPS fix. "
        + (
            "The PCI above covers only the located route."
            if segments
            else "No frame in this scan had a fix, so no segment could be scored "
            "and the score above is network-wide, not per-segment."
        )
    )

if segments:
    worst = sorted(segments, key=lambda s: s["pci"])[:5]
    st.markdown("**Worst segments**")
    st.table(
        [
            {
                "Chainage": f"{s['start_m']:.0f}–{s['end_m']:.0f} m",
                "PCI": s["pci"],
                "Rating": s["rating"],
                "Defects": s["n_defects"],
            }
            for s in worst
        ]
    )

st.markdown("---")

# --- Generate report ---
if st.button("Generate PDF Report", type="primary"):
    with st.spinner("Generating report..."):
        # Get geo data
        geo_results, _ = assign_coordinates_to_results(
            detection_results,
            uploaded_files,
            coord_overrides=st.session_state.get("scan_coords"),
        )

        project_info = {
            "project_name": project_name,
            "inspector_name": inspector_name or "Not specified",
            "notes": notes,
            "inspector_has_overrides": inspector_has_overrides,
            # The page says this out loud (see the caption above); without it
            # here, inventory rows just vanish from the PDF with no explanation
            # for anyone comparing it against the Detection page.
            "manholes_excluded": manholes_excluded,
        }

        # Generate HTML and convert to PDF
        html = generate_report_html(
            detection_results,
            geo_results,
            project_info,
            detections_override=scan_defects or None,
            pci_override=(pci_score, pci_rating, pci_color) if segments else None,
            segments=segments,
        )
        pdf_bytes = html_to_pdf(html)

    st.success("Report generated!")

    # Store in session state for preview
    st.session_state["report_html"] = html
    st.session_state["report_pdf"] = pdf_bytes

# --- Download and preview ---
if "report_pdf" in st.session_state:
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    filename = f"pavescan_report_{timestamp}.pdf"

    st.download_button(
        label="Download PDF Report",
        data=st.session_state["report_pdf"],
        file_name=filename,
        mime="application/pdf",
        type="primary",
    )

    st.markdown("---")
    st.subheader("Report Preview")
    st.components.v1.html(
        st.session_state["report_html"],
        height=800,
        scrolling=True,
    )
