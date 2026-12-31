"""The Route page's map, built away from the page so the page reads as layout.

Three things live here that the old ``3_Map.py`` did inline: the key-free tile
providers, the marker set after filtering, and the map itself — a condition
polyline with the defect markers on top.

The polyline is the change. The old map drew 385 dots on a grey basemap, which
answers "where are the defects" but not "which road is bad"; the coloured line
answers the second question at a glance and is the same ramp the PDF prints.
"""

from __future__ import annotations

import base64
from html import escape as esc
from pathlib import Path

import cv2
import folium
import streamlit as st

from app.deeplinks import defect_href
from app.stages import shipped_frames
from app.ui import CONDITION_INK, GROUND, LABEL, PRIORITY_INK, RULE, ink_on
from src.detection.model import SAFETY_PRIORITIES
from src.detection.taxonomy import defect_sort_key
from src.mapping.geo import (
    assign_coordinates_to_results,
    build_marker_data,
)
from src.reporting.counts import defect_counts
from src.reporting.segments import segment_pci

# 620 px is the map's share of a 900 px-tall desktop viewport once the page's
# one caption line is spent -- close to the ~70% the redesign asks for, and
# still inside 844 px on a phone, where the sidebar is a hamburger and the map
# has to be the first thing rendered. st_folium takes a fixed pixel height; the
# browser viewport is not readable from Python, so this cannot be a percentage.
MAP_HEIGHT_PX = 620

# Popup thumbnails are inlined as base64, so every one of them is carried in
# the map's HTML whether or not anybody opens the popup. Two bounds, and both
# are load-bearing:
#
# * SIZE. 200 px is about what a 300 px popup shows anyway, and the picture is
#   an "is this really a pothole" glance, not evidence -- the evidence appendix
#   in the PDF is where a crop gets looked at properly.
# * COUNT. This is the one that was missing. The demo bundles twenty annotated
#   frames, so the map happened to carry twenty thumbnails; a real scan keeps
#   an annotated render for every frame that found something -- 332 of them on
#   the drive this demo was cut from -- and every one would have been inlined
#   into a single component payload. Twenty, worst first, is a bounded map.
_THUMB_WIDTH_PX = 200
_THUMB_QUALITY = 78
THUMBNAIL_LIMIT = 20

# --- Tile providers ---
#
# Dark was folium's "CartoDB dark_matter" until 2026-09-01. CARTO now requires
# an API key for that basemap and serves the unkeyed request as a normal 200
# with "API KEY REQUIRED - carto.com/basemaps/apikey" stamped diagonally across
# every tile, so the default map came up watermarked. Esri's World_Dark_Gray_Base
# needs no key and is the same service family Satellite already uses. Anything
# keyed does not belong in this dict: there is no error to catch, the tile just
# arrives with an advert on it.
#
# `max_native_zoom` is the same class of problem caught a second time. A tile
# service that has run out of data does not 404; it returns a normal 200
# carrying a picture that says so. Esri's Dark Gray Canvas paints "Map data not
# yet available" past z16, and OpenTopoMap repeats its last level past z17.
# Measured over the demo drive on 2026-09-03 by fetching four tiles per level
# and comparing them: four distinct tiles means real data, four byte-identical
# ones mean a placeholder.
#
#     Dark       z15 4/4   z16 4/4   z17 1/4   z18 1/4   -> 16
#     Topo       z16 4/4   z17 4/4   z18 1/4             -> 17
#     Satellite  z16 4/4   z17 4/4   z18 4/4             -> no cap
#     Street     z16 4/4   z17 4/4   z18 4/4             -> no cap
#
# `max_native_zoom` caps which tiles are REQUESTED, not how far the reader may
# zoom: past the cap Leaflet upscales the last real level, so a defect can still
# be zoomed into and the road stays visible, just softer. Capping `max_zoom`
# instead would have taken the zoom away to fix the label, which is a worse
# trade on a page whose job is showing where the bad road is.
#
# The service's own metadata is NOT the source for these numbers -- it advertises
# LODs to level 23, because the tiling scheme goes that far even where the
# cartography does not.
TILE_OPTIONS = {
    "Dark": {
        "tiles": "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        "attr": "Esri",
        "max_native_zoom": 16,
    },
    "Street": {"tiles": "OpenStreetMap"},
    "Satellite": {
        "tiles": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        "attr": "Esri",
    },
    "Topo": {
        "tiles": "https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png",
        "attr": "OpenTopoMap",
        "max_native_zoom": 17,
    },
}

# Critical is the largest because it is the one a reader must not miss.
_PRIORITY_RADIUS = {"critical": 14, "urgent": 10, "monitor": 6, "routine": 4}


def visible_markers() -> list[dict]:
    """Placed, counted, filtered defects — the set the map actually draws.

    Utility covers are infrastructure, not damage, so they come out here exactly
    as they do in the Report: a red CRITICAL pin dropped on a manhole cover is
    the precise false alarm the cover judge exists to prevent.
    """
    detection_results = st.session_state.get("detection_results") or []
    scan_defects = st.session_state.get("scan_defects")

    if scan_defects:
        # `_defect_n` is the marker's 1-based position in the unfiltered defect
        # list, carried here because that is the only place it is still known.
        # The popup's share link needs the position in the whole drive, not in
        # whatever subset the severity and priority filters left standing.
        all_markers = [
            {**d, "filename": d["best_frame"], "_defect_n": i + 1}
            for i, d in enumerate(scan_defects)
        ]
    else:
        geo_results, _ = assign_coordinates_to_results(
            detection_results,
            st.session_state.get("uploaded_files", []),
            coord_overrides=st.session_state.get("scan_coords"),
        )
        all_markers = build_marker_data(geo_results)

    counted = defect_counts(all_markers).counted

    severity = st.session_state.get("route_severity") or ["low", "medium", "high"]
    priority = st.session_state.get("route_priority") or [
        "critical",
        "urgent",
        "monitor",
        "routine",
    ]
    return [
        m
        for m in counted
        if m.get("severity") in severity
        and m.get("safety_priority", "routine") in priority
    ]


def scored_segments(scan_defects: list[dict], scan_coords: dict) -> list[dict]:
    """The condition segments the polyline is coloured by.

    Same rule as ``visible_markers`` above and as the Report: the flagged
    utility covers come out BEFORE the road is scored. Leaving them in is not
    cosmetic — on the bundled drive it scores 84 Satisfactory against the 85
    Good every other surface reports, moves 6 of the 38 segments, and flips one
    of them from Good to Satisfactory, which is a different colour on a map
    whose entire message is colour.
    """
    if not scan_defects or not scan_coords:
        return []
    return segment_pci(defect_counts(scan_defects).counted, scan_coords)


def thumbnail_markers(
    markers: list[dict],
    annotated_dir: Path | None,
    limit: int = THUMBNAIL_LIMIT,
) -> set[int]:
    """Indices of the ``limit`` markers whose popups earn a picture.

    Worst-first by ``defect_sort_key``, which is the same order the PDF's
    evidence appendix and the bundled filmstrip use, so the three surfaces
    cannot disagree about which findings matter. Ties are broken inside that
    key, so the set is deterministic for a given scan.

    Indices, not frame names: several defects can share one frame, and picking
    by frame would inline the same JPEG once per defect on it -- 24 copies for
    20 frames on the bundled drive. The cap has to bound bytes, not filenames.

    A marker whose frame was never rendered cannot use its slot, so it does not
    take one. Otherwise the map would show nineteen pictures and hold a place
    for a twentieth that does not exist -- which is what the bundled drive did,
    because the frame of one top-twenty defect belongs to a flagged utility
    cover and is not among the markers at all.
    """
    chosen: set[int] = set()
    for index in sorted(range(len(markers)), key=lambda i: defect_sort_key(markers[i])):
        frame = str(markers[index].get("filename") or "")
        if annotated_dir is None or not (annotated_dir / frame).exists():
            continue
        chosen.add(index)
        if len(chosen) >= limit:
            break
    return chosen


def _thumbnail_data_uri(annotated_dir: Path | None, frame_file: str) -> str | None:
    """A small JPEG of the annotated frame, or None if it was never rendered.

    A frame the detector found nothing on has no annotated render, so its
    popup simply has no picture.
    """
    if annotated_dir is None or not frame_file:
        return None
    path = annotated_dir / frame_file
    if not path.exists():
        return None

    img = cv2.imread(str(path))
    if img is None:
        return None
    height, width = img.shape[:2]
    if width > _THUMB_WIDTH_PX:
        scale = _THUMB_WIDTH_PX / width
        img = cv2.resize(
            img, (_THUMB_WIDTH_PX, max(1, int(height * scale))), cv2.INTER_AREA
        )
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, _THUMB_QUALITY])
    if not ok:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def _popup_html(
    marker: dict,
    street: str | None,
    annotated_dir: Path | None,
    linkable: set[str],
) -> str:
    priority_key = marker.get("safety_priority", "routine")
    colour = PRIORITY_INK.get(priority_key, LABEL)
    label = SAFETY_PRIORITIES.get(priority_key, {}).get("label", "ROUTINE")

    thumb = _thumbnail_data_uri(annotated_dir, str(marker.get("filename", "")))
    thumb_html = (
        f'<img src="{thumb}" style="width:100%;border-radius:2px;margin-bottom:8px;">'
        if thumb
        else ""
    )

    where = esc(street) if street else esc(str(marker.get("filename", "")))

    # target="_top" is what makes the link work at all: the map is an iframe,
    # and without it the whole Streamlit app would load *inside* the popup.
    #
    # The link appears only when the defect's frame actually shipped a picture.
    # 361 defects sit on 693 frames and 20 of those frames ship rendered, so
    # offering "Open this defect" on every marker would be a promise the
    # four-stage page cannot keep on most of them -- the reader would click
    # through to a caption explaining that there is nothing to show. Photo
    # uploads have no defect list at all, so they have no N and no link.
    n = marker.get("_defect_n")
    href = (
        defect_href(int(n), st.get_option("server.baseUrlPath") or "")
        if isinstance(n, int) and str(marker.get("filename", "")) in linkable
        else ""
    )
    link_html = (
        f'<div style="margin-top:8px;"><a href="{esc(href)}" '
        'target="_top" style="color:#C9A227;font-size:12px;">'
        "Open this defect</a></div>"
        if href
        else ""
    )

    return (
        "<div style=\"font-family:'IBM Plex Sans',system-ui,sans-serif;"
        'width:300px;color:#EDEAE4;">'
        f"{thumb_html}"
        f'<b style="font-size:14px;">{esc(str(marker.get("class_name", "Defect")))}</b>'
        f'<br><span style="background:{colour};color:{ink_on(colour)};padding:2px 7px;'
        'border-radius:2px;font-weight:700;font-size:0.8em;letter-spacing:0.04em;">'
        f"{label}</span>"
        f'<div style="color:#9A958A;font-size:12px;margin-top:8px;">{where}</div>'
        f"{link_html}"
        "</div>"
    )


def build_route_map(
    *,
    features: list[dict],
    markers: list[dict],
    street_names: dict[str, str],
    tile_config: dict,
    annotated_dir: Path | None = None,
    fit_bounds_to: list[list[float]] | None = None,
) -> folium.Map | None:
    """The condition polyline with the defect markers on top.

    ``annotated_dir`` is where the rendered frames live. Passed in rather than
    read from session state so the map can be built, and measured, outside a
    Streamlit run -- the page size gate depends on being able to do that.

    `fit_bounds_to` is `[[min_lat, min_lon], [max_lat, max_lon]]` to open on,
    which the Route page uses to start on the longest stretch instead of the
    whole drive. The map still *draws* everything either way -- the reader can
    pan to the other stretches -- so this only chooses the opening view.

    None when there is nothing with a position to draw. It used to fall back to
    `DEMO_CENTER`, a hardcoded University of Toronto coordinate, so a set of
    photos with no GPS produced a confident empty map of downtown Toronto for a
    reader who may never have been there. A map centred on nothing says less
    than a sentence saying there is no location.
    """
    placed = [
        m for m in markers if m.get("lat") is not None and m.get("lon") is not None
    ]
    if not placed and not features:
        return None

    with_thumbnails = thumbnail_markers(placed, annotated_dir)

    if placed:
        centre = (
            sum(m["lat"] for m in placed) / len(placed),
            sum(m["lon"] for m in placed) / len(placed),
        )
    else:
        lons_lats = [
            point
            for f in features
            for part in (
                [f["geometry"]["coordinates"]]
                if f["geometry"]["type"] == "LineString"
                else f["geometry"]["coordinates"]
            )
            for point in part
        ]
        centre = (
            sum(lat for _lon, lat in lons_lats) / len(lons_lats),
            sum(lon for lon, _lat in lons_lats) / len(lons_lats),
        )

    route_map = folium.Map(location=list(centre), zoom_start=15, **tile_config)
    route_map.get_root().header.add_child(
        folium.Element(
            "<style>.leaflet-popup-content-wrapper,.leaflet-popup-tip"
            "{background:#242220;color:#EDEAE4;border-radius:2px}"
            ".leaflet-popup-content{margin:10px}</style>"
        )
    )

    # The road first, so the markers sit on top of it rather than under it.
    for feature in features:
        rating = feature["properties"].get("rating")
        colour = CONDITION_INK.get(rating, RULE)
        geometry = feature["geometry"]
        parts = (
            [geometry["coordinates"]]
            if geometry["type"] == "LineString"
            else geometry["coordinates"]
        )
        for part in parts:
            # GeoJSON is lon/lat; Leaflet wants lat/lon.
            locations = [[lat, lon] for lon, lat in part]

            # A casing under the line, which is the standard cartographic fix
            # and here it is not optional: the Asphalt condition ramp is
            # deliberately low-chroma at the good end (#C9C6BC and #A8A697), and
            # 34 of the demo drive's 38 segments land in those two bands. Drawn
            # bare on Esri's dark-grey basemap they were indistinguishable from
            # the basemap's own road casings -- the route was measurably on the
            # map and invisible on the screen. The dark stroke underneath gives
            # every band something to sit against whatever its chroma.
            folium.PolyLine(
                locations=locations,
                color=GROUND,
                weight=11,
                opacity=0.9,
            ).add_to(route_map)
            folium.PolyLine(
                locations=locations,
                color=colour,
                weight=6,
                opacity=1.0,
                tooltip=(
                    f"{feature['properties'].get('street') or 'Segment'} — "
                    f"{rating or 'not scored'}"
                ),
            ).add_to(route_map)

    # One directory listing for the whole map rather than one per marker.
    linkable = shipped_frames(st.session_state.get("active_scan"))

    for index, marker in enumerate(placed):
        priority_key = marker.get("safety_priority", "routine")
        colour = PRIORITY_INK.get(priority_key, LABEL)
        folium.CircleMarker(
            location=[marker["lat"], marker["lon"]],
            radius=_PRIORITY_RADIUS.get(priority_key, 6),
            color=colour,
            fill=True,
            fill_color=colour,
            fill_opacity=0.7,
            popup=folium.Popup(
                _popup_html(
                    marker,
                    street_names.get(marker.get("filename", "")),
                    annotated_dir if index in with_thumbnails else None,
                    linkable,
                ),
                max_width=320,
            ),
        ).add_to(route_map)

    # zoom_start alone is a fixed ~3 km window, and the bundled drive covers a
    # ~12 x 7 km bounding box -- it opened with 0 of 385 markers on screen. A
    # single marker has no extent to fit, so it keeps the zoom_start view.
    if fit_bounds_to:
        route_map.fit_bounds(fit_bounds_to, padding=(20, 20))
    elif len(placed) > 1:
        lats = [m["lat"] for m in placed]
        lons = [m["lon"] for m in placed]
        if min(lats) != max(lats) or min(lons) != max(lons):
            route_map.fit_bounds(
                [[min(lats), min(lons)], [max(lats), max(lons)]], padding=(20, 20)
            )

    return route_map


def condition_legend_html(bands: list[dict]) -> str:
    """A proportional bar of the condition ramp, worst band first.

    This is the legend and the summary in one object: the width of each block
    is the share of surveyed road in that band, so the reader gets the
    distribution without a table and without reading a percentage.
    """
    blocks = "".join(
        f'<div title="{esc(b["rating"])} — {b["share_pct"]:.0f}%" '
        f'style="flex:{max(b["share_pct"], 0.5):.3f};'
        f'background:{CONDITION_INK.get(b["rating"], RULE)};"></div>'
        for b in bands
    )
    names = "".join(
        f'<span style="display:inline-flex;align-items:center;gap:6px;'
        'margin-right:18px;font-size:12.5px;color:#9A958A;">'
        f'<span style="width:10px;height:10px;border-radius:2px;'
        f'background:{CONDITION_INK.get(b["rating"], RULE)};"></span>'
        f"{esc(b['rating'])}</span>"
        for b in bands
    )
    return (
        "<div style=\"font-family:'IBM Plex Sans',system-ui,sans-serif;"
        'margin-top:10px;">'
        f'<div style="display:flex;height:8px;gap:2px;border-radius:2px;'
        f'overflow:hidden;">{blocks}</div>'
        f'<div style="margin-top:8px;">{names}</div>'
        "</div>"
    )
