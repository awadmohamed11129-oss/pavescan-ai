"""Map page — interactive map with priority-colored markers and heatmap overlay."""

import sys
from html import escape as esc
from pathlib import Path

import folium
import pandas as pd
import streamlit as st
from folium.plugins import HeatMap
from streamlit_folium import st_folium

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from app.nav import sidebar_nav
from app.ui import (
    LABEL,
    PRIORITY_INK,
    RULE,
    SEVERITY_INK,
    apply_theme,
    ink_on,
    page_header,
)
from src.detection.model import SAFETY_PRIORITIES
from src.mapping.geo import (
    DEMO_CENTER,
    assign_coordinates_to_results,
    build_marker_data,
    compute_heatmap_data,
)
from src.mapping.street_cache import street_segments_for_session
from src.mapping.streets import street_by_frame
from src.reporting.counts import defect_counts

st.set_page_config(
    page_title="Map | PaveScan AI", page_icon=":material/road:", layout="wide"
)
sidebar_nav()
apply_theme()
page_header(
    "Inspection Map",
    "Every located defect, sized by safety priority.",
)

# --- Sidebar controls ---
with st.sidebar:
    st.header("Map Settings")

    show_heatmap = st.toggle("Show Heatmap Layer", value=False)

    per_frame_markers = False
    if st.session_state.get("scan_defects"):
        per_frame_markers = st.toggle(
            "Per-frame sightings",
            value=False,
            help="Show every raw sighting instead of one marker per unique defect.",
        )

    severity_filter = st.multiselect(
        "Filter by Severity",
        options=["low", "medium", "high"],
        default=["low", "medium", "high"],
    )

    priority_filter = st.multiselect(
        "Filter by Priority",
        options=["critical", "urgent", "monitor", "routine"],
        default=["critical", "urgent", "monitor", "routine"],
        format_func=lambda x: SAFETY_PRIORITIES[x]["label"],
    )

    tile_choice = st.selectbox(
        "Map Style",
        options=["Dark", "Street", "Satellite", "Topo"],
        index=0,
    )

    st.markdown("---")
    st.markdown("### Priority Legend")
    for key in ["critical", "urgent", "monitor", "routine"]:
        color = PRIORITY_INK[key]
        label = SAFETY_PRIORITIES[key]["label"]
        # B-Phase 7 removed the invented `timeline` key from SAFETY_PRIORITIES.
        # This page is archived, but a KeyError left in it is still a landmine.
        action = SAFETY_PRIORITIES[key]["action"]
        st.markdown(
            f'<span style="color:{color}; font-size:1.4em;">&#9679;</span> '
            f"**{label}** — {action}",
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("### Severity Legend")
    st.markdown(
        f'<span style="color:{SEVERITY_INK["high"]}">&#9679;</span> High Severity',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<span style="color:{SEVERITY_INK["medium"]}">&#9679;</span> Medium Severity',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<span style="color:{SEVERITY_INK["low"]}">&#9679;</span> Low Severity',
        unsafe_allow_html=True,
    )

# --- Map tile providers ---
#
# Dark was folium's "CartoDB dark_matter" until 2026-09-01. CARTO now requires
# an API key for that basemap and serves the unkeyed request as a normal 200
# with "API KEY REQUIRED · carto.com/basemaps/apikey" stamped diagonally across
# every tile -- so the default map, which is the first thing a visitor sees
# after opening the demo drive, came up watermarked. Verified by fetching one
# tile directly (z15/9168/11942 over the demo route) as well as on the rendered
# page.
#
# Esri's World_Dark_Gray_Base needs no key, renders clean at the same tile, and
# is the same service family the Satellite option already depends on, so this
# adds no new provider. Anything keyed does not belong in this dict: there is
# no error to catch, the tile just arrives with an advert on it.
TILE_OPTIONS = {
    "Dark": {
        "tiles": "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        "attr": "Esri",
    },
    "Street": {"tiles": "OpenStreetMap"},
    "Satellite": {
        "tiles": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        "attr": "Esri",
    },
    "Topo": {
        "tiles": "https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png",
        "attr": "OpenTopoMap",
    },
}

# --- Guard: need detection results first ---
if (
    "detection_results" not in st.session_state
    or not st.session_state["detection_results"]
):
    st.warning("No detection results found. Run detection first.")
    st.page_link("pages/2_Detection.py", label="Go to Detection", icon="\U0001f50d")
    st.stop()

detection_results = st.session_state["detection_results"]
uploaded_files = st.session_state.get("uploaded_files", [])

# --- Assign coordinates ---
geo_results, is_demo = assign_coordinates_to_results(
    detection_results,
    uploaded_files,
    coord_overrides=st.session_state.get("scan_coords"),
)

if is_demo:
    st.info(
        "**Demo Mode:** Your images don't contain GPS data. "
        "Showing simulated locations near the University of Toronto campus. "
        "When your photos contain GPS metadata (most phone cameras embed it by default), markers will appear at actual locations."
    )

# --- Build map data ---
scan_defects = st.session_state.get("scan_defects")
if scan_defects and not per_frame_markers:
    # Video scans: one marker per unique deduped defect
    all_markers = [{**d, "filename": d["best_frame"]} for d in scan_defects]
else:
    all_markers = build_marker_data(geo_results)

# Utility covers are infrastructure, not damage — off the map and out of the
# counts, exactly as the Report does it. A red CRITICAL pin dropped on a manhole
# cover is the precise false alarm the cover judge exists to prevent.
counts = defect_counts(all_markers)
all_markers = counts.counted

# Apply severity + priority filters
markers = [
    m
    for m in all_markers
    if m["severity"] in severity_filter
    and m.get("safety_priority", "routine") in priority_filter
]

# Defects whose frame never got a full GPS fix (lon=None on OSD-OCR gaps)
# have no place on a map. Hide them from the map and the coordinate table
# only — they still count in the summary metrics and in the Report.
unplaceable = sum(1 for m in markers if m.get("lat") is None or m.get("lon") is None)
markers = [m for m in markers if m.get("lat") is not None and m.get("lon") is not None]

# --- Summary metrics ---
st.subheader("Summary")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Defects", counts.total)
col2.metric("Critical", counts.critical)
col3.metric("Urgent", counts.urgent)
col4.metric("Monitor / Routine", counts.monitor_or_routine)
if counts.manholes_excluded:
    st.caption(
        f"{counts.manholes_excluded} detection(s) flagged as possible manhole/utility "
        "covers — excluded from the map and the counts above."
    )

st.markdown("---")

# --- Build Folium map ---
if unplaceable:
    st.caption(
        f"{unplaceable} defect(s) are not shown on the map: their frames had no "
        "GPS fix. They still count in the summary above and in the Report."
    )

if markers:
    center_lat = sum(m["lat"] for m in markers) / len(markers)
    center_lon = sum(m["lon"] for m in markers) / len(markers)
else:
    center_lat, center_lon = DEMO_CENTER

tile_config = TILE_OPTIONS[tile_choice]
m = folium.Map(
    location=[center_lat, center_lon],
    zoom_start=15,
    **tile_config,
)

m.get_root().header.add_child(
    folium.Element(
        "<style>.leaflet-popup-content-wrapper,.leaflet-popup-tip"
        "{background:#242220;color:#EDEAE4;border-radius:2px}</style>"
    )
)

# Marker sizing by priority: critical = largest and most visible
PRIORITY_RADIUS = {"critical": 14, "urgent": 10, "monitor": 6, "routine": 4}

# "f00447.jpg" is not an address. The same cached lookup the Report page uses,
# so the two pages cannot name the same frame differently -- and so opening the
# Map after the Report costs a cache hit rather than a second Overpass fetch.
# Empty for the photo path, for an unreachable OpenStreetMap, and for any frame
# on a stretch no street was matched to; each of those just means no line.
street_names = street_by_frame(street_segments_for_session())

# Add priority-colored circle markers with enriched popups
for marker in markers:
    priority_key = marker.get("safety_priority", "routine")
    color = PRIORITY_INK.get(priority_key, LABEL)
    radius = PRIORITY_RADIUS.get(priority_key, 6)
    priority_label = SAFETY_PRIORITIES.get(priority_key, {}).get("label", "ROUTINE")
    severity = marker.get("severity", "low")
    action = marker.get("recommended_action", "")
    deterioration = marker.get("deterioration_risk", {})
    deterioration_warning = deterioration.get("warning", "")

    popup_html = f"""
    <div style="font-family: 'IBM Plex Sans', system-ui, sans-serif; min-width: 200px; color:#EDEAE4;">
        <b style="font-size: 14px;">{esc(str(marker["class_name"]))}</b><br>
        <span style="background:{color};color:{ink_on(color)};padding:2px 7px;border-radius:2px;font-weight:700;font-size:0.8em;letter-spacing:0.04em;">
            {priority_label}
        </span><br><br>
        <b>Confidence:</b> {marker["confidence"]:.1%}<br>
        <b>Severity:</b> {severity.upper()} ({marker.get("severity_score", 0):.2f})<br>
        <b>File:</b> {esc(str(marker["filename"]))}<br>
    """
    street = street_names.get(marker["filename"])
    if street:
        popup_html += f"<b>Street:</b> {esc(street)}<br>"
    popup_html += f"""
        <b>Area:</b> {marker["area_pixels"]:,} px<br>
    """
    if marker.get("width_pixels", 0) > 0:
        popup_html += f"<b>Width:</b> {marker['width_pixels']:.0f} px<br>"
    if marker.get("n_sightings", 0) > 1:
        popup_html += f"<b>Sightings:</b> {marker['n_sightings']}<br>"
    if action:
        popup_html += f"<br><b>Action:</b> {esc(str(action))}<br>"
    if deterioration_warning:
        popup_html += f"<b>Risk:</b> {deterioration_warning}<br>"
    popup_html += "</div>"

    folium.CircleMarker(
        location=[marker["lat"], marker["lon"]],
        radius=radius,
        color=color,
        fill=True,
        fill_color=color,
        fill_opacity=0.7,
        popup=folium.Popup(popup_html, max_width=280),
        tooltip=f"{marker['class_name']} [{priority_label}]",
    ).add_to(m)

# Optional heatmap layer
if show_heatmap and markers:
    heat_data = compute_heatmap_data(markers)
    if heat_data:
        HeatMap(
            heat_data,
            radius=25,
            blur=15,
            min_opacity=0.4,
            gradient={
                0.2: RULE,
                0.4: LABEL,
                0.6: "#F2C200",
                0.8: "#E07B1E",
                1.0: "#CE3B2B",
            },
        ).add_to(m)

# Frame the actual data. zoom_start alone is a fixed ~3 km window, so a scan
# spanning several clips opens with its markers off-screen entirely (the bundled
# 3.6 km demo covers a ~12 x 7 km bounding box — 0 of 385 markers were visible).
# A single marker has no extent to fit, so it keeps the zoom_start view.
if len(markers) > 1:
    lats = [mk["lat"] for mk in markers]
    lons = [mk["lon"] for mk in markers]
    if min(lats) != max(lats) or min(lons) != max(lons):
        m.fit_bounds([[min(lats), min(lons)], [max(lats), max(lons)]], padding=(20, 20))

# Render the map
st_folium(m, height=600, use_container_width=True, returned_objects=[])

# --- Defect inventory table ---
st.markdown("---")
st.subheader("Defect Inventory")

if markers:
    df = pd.DataFrame(
        [
            {
                "File": mk["filename"],
                "Defect Type": mk["class_name"],
                "Priority": SAFETY_PRIORITIES.get(
                    mk.get("safety_priority", "routine"), {}
                ).get("label", "ROUTINE"),
                "Confidence": f"{mk['confidence']:.1%}",
                "Severity": mk["severity"].upper(),
                "Score": f"{mk.get('severity_score', 0):.2f}",
                "Width (px)": f"{mk.get('width_pixels', 0):.0f}"
                if mk.get("width_pixels", 0) > 0
                else "-",
                "Latitude": f"{mk['lat']:.6f}",
                "Longitude": f"{mk['lon']:.6f}",
                "Area (px)": mk["area_pixels"],
            }
            for mk in markers
        ]
    )
    st.dataframe(df, width="stretch", hide_index=True)
else:
    st.info("No defects match the current filters.")

# --- Navigation footer ---
st.markdown("---")
st.info("Next step: Generate an inspection **Report** with all findings.")
st.page_link("pages/4_Report.py", label="Go to Report", icon=":material/description:")
