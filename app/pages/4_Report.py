"""Report — the document itself, on screen, before anything else.

The page used to end with its own output: settings in the sidebar, then stat
tiles, then tables, then a "Generate PDF Report" button, and only after pressing
it did the report appear. A visitor had to believe there was a report before
they were shown one.

Now the rendered report is the first thing on the page. Everything that used to
be above it — the score, the tiles, the segment tables, the project fields — is
below it, behind Details.

Generating on load originally cost about a second per rerun, all of it inside
xhtml2pdf (46 ms of HTML, 1,008 ms of PDF on the bundled drive), and it was paid
again every time any widget on the page moved. `app/report_cache.py` now builds
it once per distinct report; the second load is a dictionary lookup.

The preview is the report's own HTML in `st.components.v1.html`, which is what
this page has always done and what works. It is deliberately NOT a PDF in an
iframe: browsers disagree about rendering PDFs inside sandboxed frames, and the
round-8 council flagged that as the one hero likely to fail live.
"""

import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import streamlit as st

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

st.set_page_config(
    page_title="Report | PaveScan AI", page_icon=":material/road:", layout="wide"
)

from app.components.gauge import pci_gauge
from app.demo_gate import ensure_scan_loaded
from app.nav import DEFECTS_PAGE, sidebar_nav
from app.report_cache import render_report, report_cache_key, results_digest
from app.stages import annotated_dir_for, detection_frame_size
from app.ui import apply_theme, priority_tiles
from src.detection.clustering import apply_priority_overrides
from src.detection.model import SAFETY_PRIORITIES, summarize_detections
from src.detection.pothole_filter import judge_status as _pothole_judge_status
from src.mapping.street_cache import street_segments_for_session
from src.mapping.streets import label_for_span, street_by_frame
from src.reporting.counts import defect_counts
from src.reporting.evidence import evidence_rows
from src.reporting.generator import compute_pci_score
from src.reporting.gis_export import (
    build_csv,
    build_geojson,
    build_geopackage,
    build_work_order_csv,
    defect_features,
    segment_features,
)
from src.reporting.segments import (
    DEFAULT_SEGMENT_LEN_M,
    network_pci,
    segment_pci,
    undersized_spans,
    unplaceable_defects,
)

sidebar_nav()
apply_theme()

# Settings are READ here and their widgets are DEFINED at the bottom, inside
# Details. Streamlit runs top to bottom, so a widget declared below cannot be
# read above -- but its value survives in session state under its key. Seeding
# the defaults here rather than passing `value=` to the widgets is what keeps
# the two consistent: a widget with a key and no value would render empty and
# then overwrite the default that was read above it on the very first run.
for _key, _default in (
    ("report_project_name", "Pavement Inspection"),
    ("report_inspector_name", ""),
    ("report_notes", ""),
    ("report_segment_len_m", int(DEFAULT_SEGMENT_LEN_M)),
):
    st.session_state.setdefault(_key, _default)

project_name = st.session_state["report_project_name"]
inspector_name = st.session_state["report_inspector_name"]
notes = st.session_state["report_notes"]
segment_len_m = float(st.session_state["report_segment_len_m"])

if not ensure_scan_loaded():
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
# report (summary, PCI, segments, PDF). They stay reviewable on the "How it
# finds them" page as dashed "possible manhole" boxes.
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
route_len_m = None
if segments:
    route_len_m = sum(float(s.get("length_m", 0.0)) for s in segments) or None

# Road that was driven but is too short to hold an ASTM sample unit, so it
# carries no PCI and is not part of the scored length above. The bundled drive
# has none of it -- its shortest run is 286 m -- but a scan that ends on a
# 30 s offcut clip does, and the report has to say so rather than quietly
# reporting a route shorter than the one that was driven.
unscored = (
    undersized_spans(scan_defects, scan_coords) if scan_defects and scan_coords else []
)


# --- The report itself, first ------------------------------------------------


def _build_report() -> tuple[str, bytes]:
    """Cached: see app/report_cache.py for the key and why each part is in it."""
    return render_report(
        {
            "detection_results": detection_results,
            "uploaded_files": uploaded_files,
            "scan_coords": st.session_state.get("scan_coords"),
            "scan_defects": scan_defects,
            "segments": segments,
            "street_segments": [asdict(s) for s in street_segments],
            "route_len_m": route_len_m,
            "pci_override": (pci_score, pci_rating, pci_color) if segments else None,
            # Both of these are pure functions of `scan_defects`, `active_scan`
            # and `scan_coords`, all of which the key already covers through
            # `active_scan` + the results digest. They add inputs, not identity.
            "evidence": evidence_rows(
                scan_defects or [],
                scan_dir=active_scan,
                street_names=street_by_frame(street_segments),
                detection_frame_size=detection_frame_size(active_scan)
                if active_scan
                else None,
            )
            if scan_defects
            else None,
            "unscored_spans": unscored,
            "project_info": {
                "project_name": project_name,
                "inspector_name": inspector_name or "Not specified",
                "notes": notes,
                "inspector_has_overrides": inspector_has_overrides,
                # Without this, inventory rows just vanish from the PDF with no
                # explanation for anyone comparing it against the defect pages.
                "manholes_excluded": manholes_excluded,
            },
        },
        report_cache_key(
            active_scan=active_scan,
            digest=results_digest(active_scan),
            priority_overrides=st.session_state.get("priority_overrides"),
            project_name=project_name,
            inspector_name=inspector_name,
            notes=notes,
            segment_len_m=segment_len_m,
        ),
    )


st.markdown("#### The report")
st.caption(
    "Generated from this drive. Hand it to a council as a PDF, or take the "
    "route as GIS layers below."
)

with st.spinner("Rendering the report..."):
    report_html, report_pdf = _build_report()
st.session_state["report_html"] = report_html
st.session_state["report_pdf"] = report_pdf

# 760 px shows the report's first page whole at 1440x900 without the page
# itself scrolling; the frame scrolls for the rest.
st.components.v1.html(report_html, height=760, scrolling=True)

st.download_button(
    "Download the PDF",
    data=report_pdf,
    file_name=(
        f"pavescan_report_{datetime.now().astimezone().strftime('%Y%m%d_%H%M%S')}.pdf"
    ),
    mime="application/pdf",
    type="primary",
    width="stretch",
)

# --- GIS export -----------------------------------------------------------
#
# A PDF is what a city reads; a GIS layer is what it works with. Built only on
# demand: a GeoPackage means importing geopandas and writing a SQLite file, and
# nobody should pay for that on a render they did not ask for.
if segments and scan_defects and scan_coords:
    if st.button("Prepare GIS layers", width="stretch"):
        with st.spinner("Building GIS layers..."):
            features = defect_features(all_detections, street_by_frame(street_segments))
            # Street segments where they exist, the fixed-length reporting
            # segments otherwise -- the same fallback the labels below take.
            segment_rows = [asdict(s) for s in street_segments] or segments
            st.session_state["gis_export"] = {
                "stamp": datetime.now().astimezone().strftime("%Y%m%d_%H%M%S"),
                "geojson": build_geojson(features),
                "csv": build_csv(features),
                "work_orders": build_work_order_csv(features),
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
        g1, g2, g3, g4 = st.columns(4)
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
        # The one a road supervisor actually dispatches from: a line per street
        # per urgency, with the O. Reg. 239/02 clock that attaches to it. No
        # number of its own on the page -- it is a download, like its three
        # neighbours.
        g4.download_button(
            "Work orders (CSV)",
            data=blobs["work_orders"],
            file_name=f"pavescan_work_orders_{stamp}.csv",
            mime="text/csv",
            width="stretch",
        )

# --- Everything that used to sit above the report ----------------------------

with st.expander("Details — the score, the segments and the project fields"):
    if segments:
        st.html(pci_gauge(int(pci_score), pci_rating))
        # Segments restart at every recording break, so a run's last one is
        # whatever remained of it. Saying "N segments of 100 m" would be wrong
        # for those.
        st.caption(
            f"{len(segments)} segments, {segment_len_m:.0f} m or the remainder "
            "where a clip ends"
            + (
                " · distress density over a fixed sample-unit grid"
                if any(s.get("method") == "density" for s in segments)
                else ""
            )
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total defects", counts.total)
    c2.metric("High severity", summary["by_severity"]["high"])
    c3.metric("Medium severity", summary["by_severity"]["medium"])
    c4.metric("Low severity", summary["by_severity"]["low"])

    priority_tiles(counts.by_priority)

    # Critical means confirmed. Say so, and say how many potholes are only
    # suspected, so the tiles cannot be read as certainty the detector lacks.
    if counts.suspected_potholes:
        st.caption(
            f"{counts.critical} confirmed critical · "
            f"{counts.suspected_potholes} suspected pothole(s) awaiting field "
            "verification — a pothole is promoted to critical only once a "
            "trained classifier "
            + (
                "confirms it."
                if _pothole_judge_status() == "ready"
                else "confirms it, and no such classifier is installed in this "
                "build, so every pothole here is a suspicion."
            )
        )

    if summary["total_detections"] > 0:
        st.markdown(f"**Average confidence:** {summary['avg_confidence']:.1%}")
    st.markdown(f"**Images analysed:** {len(detection_results)}")

    if manholes_excluded:
        st.caption(
            f"{manholes_excluded} detection(s) flagged as possible manhole or "
            "utility covers — excluded from PCI and from this report."
        )

    if unplaceable:
        st.warning(
            f"{unplaceable} of {len(scan_defects)} defects could not be placed "
            "on the route: their frames never got a GPS fix. "
            + (
                "The PCI above covers only the located route."
                if segments
                else "No frame in this scan had a fix, so no segment could be "
                "scored and the score above is network-wide, not per-segment."
            )
        )

    if segments:
        # A table said where the worst road is and stopped there. Each row now
        # opens on the frame its worst defect was photographed on, because
        # "Sheppard Ave E, 1200-1300 m, PCI 61" is a claim and the frame is the
        # only thing on this screen that lets a reader check it. Rows without a
        # rendered frame keep the same shape and no button, rather than a dead
        # control. No new numbers: the same four columns the table had.
        st.markdown("**Worst segments**")
        annotated = annotated_dir_for(active_scan) if active_scan else None
        for s in sorted(segments, key=lambda s: s["pci"])[:5]:
            name = label_for_span(street_segments, s["start_m"], s["end_m"])
            where = f"{s['start_m']:.0f}–{s['end_m']:.0f} m"
            c1, c2, c3 = st.columns([5, 3, 2], vertical_alignment="center")
            c1.markdown(f"{name} · {where}" if name else where)
            c2.caption(f"PCI {s['pci']} {s['rating']} · {s['n_defects']} defect(s)")
            frame = s.get("top_frame")
            has_frame = (
                bool(frame)
                and annotated is not None
                and (annotated / str(frame)).is_file()
            )
            if has_frame and c3.button(
                "See the frame", key=f"see_frame_{s['index']}", width="stretch"
            ):
                st.session_state["stage_frame"] = frame
                st.switch_page(DEFECTS_PAGE)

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
            "Rows are cut where the driven route changes street, and again at "
            "every recording break, so a row is one street in one place; a "
            "street driven in two clips gets one row per clip. They are scored "
            "on the same sample-unit grid as the segments above, so the network "
            "PCI is the same either way the route is cut. A stretch that matched "
            "no street is carried by the row next to it: the row before, or the "
            "row after where the stretch opens a clip. A clip where no street "
            "matched at all contributes no row."
        )

    st.markdown("**Project fields** — these appear on the report header.")
    st.text_input("Project name", key="report_project_name")
    st.text_input(
        "Inspector name", key="report_inspector_name", placeholder="Your name"
    )
    st.text_area("Inspector notes", key="report_notes", height=100)
    if st.session_state.get("scan_defects") and st.session_state.get("scan_coords"):
        st.number_input(
            "Reporting segment length (m)",
            min_value=25,
            max_value=1000,
            step=25,
            key="report_segment_len_m",
            help="How finely the route is cut up in the segment table above. "
            "This is a display control: the headline PCI is scored on a fixed "
            "sample-unit grid and does not change when you move this. It used "
            "to move the score by more than 50 points, which was a bug.",
        )
