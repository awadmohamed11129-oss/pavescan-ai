"""The route — the drive itself, drawn on the map, coloured by condition.

Replaces the old ``3_Map.py``. That page opened with four metric tiles and a
sidebar of six filter controls, and gave the map whatever height was left. This
one gives the map the viewport and puts every control and table behind
``Details``: the reader's question here is *where is the bad road*, and the
answer to that is a shape, not a number.

Nothing on this screen is a digit on purpose. Condition reads as colour, the
same ramp the report and the PDF use, and the legend names the bands in words.
"""

import sys
from html import escape as esc
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

st.set_page_config(
    page_title="The route | PaveScan AI",
    page_icon=":material/road:",
    layout="wide",
    initial_sidebar_state="auto",
)

from app.demo_gate import ensure_scan_loaded
from app.map_build import (
    MAP_HEIGHT_PX,
    TILE_OPTIONS,
    build_route_map,
    condition_legend_html,
    scored_segments,
    visible_markers,
)
from app.nav import sidebar_nav
from app.route_focus import bounds_of, longest_stretch
from app.stages import annotated_dir_for
from app.ui import CONDITION_INK, apply_theme
from src.detection.model import SAFETY_PRIORITIES
from src.mapping.street_cache import street_segments_for_session
from src.mapping.streets import street_by_frame
from src.reporting.gis_export import segment_features
from src.reporting.segments import condition_bands

sidebar_nav()
apply_theme()

# Every page has to survive being the first one a stranger opens. The old Map
# page stopped with "No detection results found. Run detection first." for
# anyone who arrived here from a shared link, which is the whole audience this
# redesign is for.
if not ensure_scan_loaded():
    st.stop()

scan_defects = st.session_state.get("scan_defects") or []
scan_coords = st.session_state.get("scan_coords") or {}

# --- The one line of orientation, then the map -------------------------------
#
# Kept to a single caption line so the map still starts inside the first
# viewport at 390x844, where the sidebar is a hamburger and there is no nav to
# read. Anything more here pushes the hero below the fold on a phone.
st.markdown("#### The route")
st.caption(
    "Toronto, August 2026 · filmed from a car windshield. "
    "Colour is condition, worst first — tap a marker for the frame it came from."
)

# Covers out before the road is scored -- see map_build.scored_segments. The
# pins already filtered them; the polyline used to not, so the same page
# coloured the road from 361 defects and pinned 353 of them.
segments = scored_segments(scan_defects, scan_coords)
features = segment_features(segments, scan_coords) if segments else []

markers = visible_markers()
street_names = street_by_frame(street_segments_for_session())

# --- Which stretch the map opens on ------------------------------------------
#
# The bundled drive is six stretches across a ~12 x 7 km box. Fitting all of it
# is honest and unreadable: the route renders as five short dashes and the
# condition colour, which is the entire point of this page, is too small to
# see. So the map opens on the longest stretch and says so, and the toggle
# below puts the whole drive back. Everything is drawn either way; only the
# opening viewport changes, so panning still reaches the other five.
stretch = longest_stretch(scan_coords)
show_all = st.session_state.get("route_show_all_stretches", False)
focus = bounds_of(stretch.frames, scan_coords) if stretch and not show_all else None

tile_choice = st.session_state.get("route_tile", "Dark")
active_scan = st.session_state.get("active_scan")
route_map = build_route_map(
    features=features,
    markers=markers,
    street_names=street_names,
    tile_config=TILE_OPTIONS[tile_choice],
    annotated_dir=annotated_dir_for(active_scan) if active_scan else None,
    fit_bounds_to=focus,
)

if route_map is None:
    # Nothing here has a position -- photos with no GPS, and no route to draw.
    # The map used to render anyway, centred on a hardcoded downtown Toronto
    # coordinate, which is a claim about where these defects are. Saying so is
    # the honest surface (B-Phase 7).
    st.info(
        "No location. These images carry no GPS, so there is nothing to place "
        "on a map. The defects are still found, scored and listed in the report."
    )
else:
    # returned_objects=[] is what stops st_folium round-tripping the whole map
    # state into Python on every pan and rerunning the script. Without it a map
    # at this height stalls visibly each time the reader drags it.
    st_folium(
        route_map,
        height=MAP_HEIGHT_PX,
        use_container_width=True,
        returned_objects=[],
    )

if stretch:
    st.toggle(
        "Show the whole drive",
        key="route_show_all_stretches",
        help=(
            "The drive is six separate stretches, kilometres apart. Fitting "
            "all six at once is accurate but reads as a few dashes."
        ),
    )
    if not show_all:
        st.caption(stretch.caption)

bands = condition_bands(segments)
if bands:
    st.html(condition_legend_html(bands))

# --- Everything that used to be above the map --------------------------------

with st.expander("Details — segments, filters and the map style"):
    st.caption(
        "The numbers live here and in the PDF. The map above is the answer; "
        "this is the working."
    )

    st.selectbox(
        "Map style",
        options=list(TILE_OPTIONS),
        key="route_tile",
        help=(
            "Every option is key-free. CARTO's dark basemap now stamps "
            "'API KEY REQUIRED' across unkeyed tiles, so it is not offered."
        ),
    )

    st.multiselect(
        "Severity",
        options=["low", "medium", "high"],
        default=["low", "medium", "high"],
        key="route_severity",
    )
    st.multiselect(
        "Priority",
        options=["critical", "urgent", "monitor", "routine"],
        default=["critical", "urgent", "monitor", "routine"],
        format_func=lambda x: SAFETY_PRIORITIES[x]["label"],
        key="route_priority",
    )

    if bands:
        st.markdown("**How much road sits in each condition band**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Condition": b["rating"],
                        "Length (m)": f"{b['length_m']:,.0f}",
                        "Share": f"{b['share_pct']:.1f}%",
                    }
                    for b in bands
                ]
            ),
            width="stretch",
            hide_index=True,
        )

    if features:
        st.markdown("**Every scored segment**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "#": f["properties"]["segment_id"],
                        "Street": f["properties"]["street"] or "—",
                        "From (m)": f["properties"]["start_m"],
                        "To (m)": f["properties"]["end_m"],
                        "PCI": f["properties"]["pci"],
                        "Condition": f["properties"]["rating"] or "not scored",
                        "Defects": f["properties"]["n_defects"],
                    }
                    for f in features
                ]
            ),
            width="stretch",
            hide_index=True,
        )

    unplaceable = sum(
        1 for m in markers if m.get("lat") is None or m.get("lon") is None
    )
    if unplaceable:
        st.caption(
            f"{unplaceable} defect(s) are missing from the map: their frames had "
            "no GPS fix. They still count in the report."
        )

    st.markdown("**Condition ramp**")
    for rating, colour in CONDITION_INK.items():
        st.markdown(
            f'<span style="color:{colour}; font-size:1.4em;">&#9679;</span> '
            f"{esc(rating)}",
            unsafe_allow_html=True,
        )
