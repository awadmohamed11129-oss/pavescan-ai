"""Report page — generate professional PDF inspection reports."""

import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import streamlit as st

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from app.nav import sidebar_nav
from app.ui import apply_theme, page_header, pci_card, priority_tiles
from src.detection.clustering import apply_priority_overrides
from src.detection.model import SAFETY_PRIORITIES, summarize_detections
from src.detection.pothole_filter import judge_status as _pothole_judge_status
from src.mapping.geo import assign_coordinates_to_results
from src.mapping.street_cache import street_segments_for_session
from src.mapping.streets import label_for_span, street_by_frame
from src.reporting.counts import defect_counts
from src.reporting.generator import (
    compute_pci_score,
    generate_report_html,
    html_to_pdf,
)
from src.reporting.gis_export import (
    build_csv,
    build_geojson,
    build_geopackage,
    defect_features,
    segment_features,
)
from src.reporting.segments import (
    DEFAULT_SEGMENT_LEN_M,
    network_pci,
    segment_pci,
    unplaceable_defects,
)

st.set_page_config(
    page_title="Report | PaveScan AI", page_icon=":material/road:", layout="wide"
)
sidebar_nav()
apply_theme()
page_header(
    "Inspection Report",
    "Per-segment PCI, a defect inventory and a maintenance plan.",
)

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
counts = defect_counts(all_detections)
manholes_excluded = counts.manholes_excluded
if manholes_excluded:
    all_detections = counts.counted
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

# Segments restart at every recording break, so a run's last one is whatever
# remained of it. Saying "N segments of 100 m" would be wrong for those.
_segment_caption = (
    f"{len(segments)} segments, {segment_len_m:.0f} m or the remainder "
    "where a clip ends"
    if segments
    else ""
)

col_pci, col_stats = st.columns([1, 2])

with col_pci:
    pci_card(
        pci_score,
        pci_rating,
        (
            "Distress density over a fixed sample-unit grid &middot; shown "
            f"across {_segment_caption}"
            if any(s.get("method") == "density" for s in segments)
            else _segment_caption
        )
        if segments
        else "Pavement Condition Index",
    )

with col_stats:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Defects", counts.total)
    c2.metric("High Severity", summary["by_severity"]["high"])
    c3.metric("Medium Severity", summary["by_severity"]["medium"])
    c4.metric("Low Severity", summary["by_severity"]["low"])

    # Safety priority metrics
    priority_tiles(counts.by_priority)

    # Critical means confirmed. Say so, and say how many potholes are only
    # suspected, so the tiles cannot be read as certainty the detector lacks.
    if counts.suspected_potholes:
        st.caption(
            f"{counts.critical} confirmed critical · "
            f"{counts.suspected_potholes} suspected pothole(s) awaiting field "
            "verification — "
            "a pothole is promoted to critical only once a trained classifier "
            + (
                "confirms it."
                if _pothole_judge_status() == "ready"
                else "confirms it, and no such classifier is installed in this "
                "build, so every pothole here is a suspicion."
            )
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

# A chainage span is metres from wherever this particular drive started, which
# is not something a city can dispatch a crew to. Street segments come back []
# whenever OpenStreetMap is unreachable or nothing matched, and [] is the
# documented signal to keep the chainage labels exactly as they were.
street_segments = street_segments_for_session() if segments else []

# ONE route length, everywhere: the length the scored segments tile.
#
# The ingest manifest carries a second figure -- 3,489.2 m against 3,571.4 m on
# the demo drive -- and B-Phase 5 measured which is which rather than picking.
# The manifest's cum_dist_m is the dashcam's own odometer, the trapezoid of its
# speed readout over media time (mean |predicted - recorded| = 0.04 m over 686
# steps). build_chainage sums haversine between consecutive frame fixes. A
# polyline through noisy fixes is biased long, and the bias reproduces: +3.72%
# on this drive and +4.67% on an unrelated second scan.
#
# The odometer is the better estimate of metres driven. It is NOT the number
# this report can print, because every segment, sample unit, street row and map
# line below is positioned on the chainage axis, and a headline has to be the
# sum of the parts underneath it. So the scored length is what ships, the
# odometer disagreement is stated as a caveat, and it is worth 0.30 PCI points
# (84.92 -> 84.62, both reporting 85). Ledger: B-Phase 5.
active_scan = st.session_state.get("active_scan")
route_len_m = sum(float(s.get("length_m", 0.0)) for s in segments) or None

if segments:
    worst = sorted(segments, key=lambda s: s["pci"])[:5]
    st.markdown("**Worst segments**")
    st.table(
        [
            {
                "Location": (
                    f"{name} ({s['start_m']:.0f}–{s['end_m']:.0f} m)"
                    if (
                        name := label_for_span(
                            street_segments, s["start_m"], s["end_m"]
                        )
                    )
                    else f"{s['start_m']:.0f}–{s['end_m']:.0f} m"
                ),
                "PCI": s["pci"],
                "Rating": s["rating"],
                "Defects": s["n_defects"],
            }
            for s in worst
        ]
    )

if street_segments:
    st.markdown("**Street condition**")
    st.table(
        [
            {
                "Street": s.name,
                "Chainage": f"{s.start_m:.0f}–{s.end_m:.0f} m",
                "Length": f"{s.length_m:.0f} m",
                "PCI": s.pci,
                "Rating": s.rating,
                "Defects": s.n_defects,
            }
            for s in sorted(street_segments, key=lambda s: s.pci)
        ]
    )
    st.caption(
        "Rows are cut where the driven route changes street, and again at every "
        "recording break, so a row is one street in one place; a street driven in "
        "two clips gets one row per clip. They are scored on the same sample-unit "
        "grid as the segments above, so the network PCI is the same either way the "
        "route is cut. A stretch that matched no street is carried by the row "
        "next to it: the row before, or the row after where the stretch opens a "
        "clip. A clip where no street matched at all contributes no row."
    )

# --- GIS export -----------------------------------------------------------
#
# A PDF is what a city reads; a GIS layer is what it works with. Built only on
# demand: a GeoPackage means importing geopandas and writing a SQLite file, and
# nobody should pay for that on a render they did not ask for. Same shape as
# the PDF button right below.
if segments and scan_defects and scan_coords:
    st.markdown("---")
    st.subheader("Export for GIS")
    st.caption(
        f"{counts.total} scored defect(s)"
        + (
            f" · {manholes_excluded} flagged as covers and excluded"
            if manholes_excluded
            else ""
        )
        + " · EPSG:4326. The GeoPackage also carries the segment lines and "
        "a metadata row recording these counts, which GeoJSON and CSV have "
        "nowhere to put."
    )

    if st.button("Prepare GIS export"):
        with st.spinner("Building GIS layers..."):
            features = defect_features(all_detections, street_by_frame(street_segments))
            # Street segments where they exist, the fixed-length reporting
            # segments otherwise -- the same fallback the labels above take.
            segment_rows = [asdict(s) for s in street_segments] or segments
            st.session_state["gis_export"] = {
                "stamp": datetime.now().astimezone().strftime("%Y%m%d_%H%M%S"),
                "geojson": build_geojson(features),
                "csv": build_csv(features),
                "gpkg": build_geopackage(
                    features,
                    segment_features(segment_rows, scan_coords),
                    {
                        "source": "PaveScan AI",
                        "scan_id": Path(active_scan).name if active_scan else "",
                        "generated_at": datetime.now()
                        .astimezone()
                        .isoformat(timespec="seconds"),
                        "n_scored": counts.total,
                        "n_located": len(features),
                        "n_excluded": manholes_excluded,
                        "network_pci": int(pci_score),
                        "rating": pci_rating,
                        "route_len_m": route_len_m,
                        "n_segments": len(segments),
                        "n_streets": len(street_segments),
                        "segment_len_m": float(segment_len_m),
                        "method": "D6433-informed density scoring over a fixed "
                        "sample-unit grid",
                    },
                ),
            }

    if "gis_export" in st.session_state:
        blobs = st.session_state["gis_export"]
        stamp = blobs["stamp"]
        g1, g2, g3 = st.columns(3)
        g1.download_button(
            "GeoJSON (points)",
            data=blobs["geojson"],
            file_name=f"pavescan_defects_{stamp}.geojson",
            mime="application/geo+json",
            width="stretch",
        )
        g2.download_button(
            "CSV (table)",
            data=blobs["csv"],
            file_name=f"pavescan_defects_{stamp}.csv",
            mime="text/csv",
            width="stretch",
        )
        g3.download_button(
            "GeoPackage (all layers)",
            data=blobs["gpkg"],
            file_name=f"pavescan_{stamp}.gpkg",
            mime="application/geopackage+sqlite3",
            width="stretch",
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
            street_segments=[asdict(s) for s in street_segments],
            route_len_m=route_len_m,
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
